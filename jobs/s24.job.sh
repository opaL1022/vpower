#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:29:00
# vPower S24: fair UNIDIRECTIONAL comparison (protect A only). A = SGLang Qwen3-4B prefill-heavy (in 3072 / out 8);
# B = GEMM 8192^3 (vp_tenant6). Both under shim14, same GPU-side actuator (vf_milli, VP_SENS_DEFAULT=1), same floor.
#   tgs  : TGS-style -- throttle B while A's TTFT p90 > SLO (1.3 x A alone median at its load); vp_balloon9
#   prio : power priority -- throttle B while the GPU loses > 3 % clock; vp_power13 --policy priority
# floors 880 (= real cap clock drop) and 250. Scenario 1 (as S20): A at 6 and 12 req/s, B heavy GEMM.
# Scenario 2 (A self-overloaded): A at 11 req/s, B light GEMM (gap 8 ms/iteration).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) $(date -Is)"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE, abort"; exit 3; fi
OUT="$VP_DIR/s24_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
M=$HOME/models/Qwen3-4B
T="$VP_DIR/vp_tenant6"
PORT=$((31000 + RANDOM % 2000))
SH="LD_PRELOAD=$VP_DIR/vp_shim14.so VP_GGATE=1 VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_GRAPH_CLS=1 VP_PROBE_MS=1000000000"
P50="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"
C1="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.45 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
rm -f /dev/shm/vp_A /dev/shm/vp_B
env $P50 $SH VP_TENANT=A timeout 2400 $PY -m sglang.launch_server $C1 > $OUT/srvA.log 2>&1 & S1=$!
for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && break; sleep 3; done
echo "== server up $(date +%T)"
timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
  --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 --tokenizer $M --disable-tqdm > /dev/null 2>&1
nvlog() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 200 > "$1" 2>&1 & echo $!; }
bench() {  # bench <name> <rate>
  timeout 200 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
    --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts $(( $2 * 40 )) --request-rate $2 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$1.json > $OUT/$1.bench.log 2>&1
}
ttft() { awk '/Median TTFT/{printf "%.0f", $NF}' $OUT/$1.bench.log; }
run() {  # run <name> <rateA> <B: none|heavy|light> <policy: none|tgs|prio> <floor>
  local name=$1 ra=$2 bk=$3 pol=$4 fl=${5:-880} bp="" cp=""
  local nv=$(nvlog $OUT/$name.nvml.csv)
  if [ $bk != none ]; then
    rm -f /dev/shm/vp_B
    local gap=0; [ $bk = light ] && gap=8000
    env $P50 $SH VP_TENANT=B timeout 120 "$T" --groups=native --kind=gemm --gap_us=$gap --secs=60 --tag=B > $OUT/$name.B.out 2>&1 & bp=$!
    sleep 2
  fi
  case $pol in
    tgs)  timeout 100 $PY $VP_DIR/vp_balloon9.py --url http://127.0.0.1:$PORT/metrics --tenant B --metric ttft --slo_ms $SLO \
            --mode aimd --period 1.0 --min_n 3 --floor $fl --log $OUT/$name.ctl.csv --secs 62 > $OUT/$name.ctl.log 2>&1 & cp=$! ;;
    prio) timeout 100 $PY $VP_DIR/vp_power13.py --tenants A,B --policy priority --low B --floor $fl --log $OUT/$name.ctl.csv \
            --secs 62 > $OUT/$name.ctl.log 2>&1 & cp=$! ;;
  esac
  sleep 1
  if [ $ra != 0 ]; then bench ${name}_A $ra; else sleep 55; fi
  [ -n "$bp" ] && wait $bp
  [ -n "$cp" ] && { kill $cp 2>/dev/null; wait $cp 2>/dev/null; }
  kill $nv 2>/dev/null
  echo "-- $name (A@$ra, B=$bk, $pol, floor $fl)"
  [ $ra != 0 ] && echo "   A: $(grep -E 'Median E2E|Median TTFT|P99 TTFT' $OUT/${name}_A.bench.log | awk '{printf "%s=%s  ", $1" "$2, $NF}')"
  [ -n "$bp" ] && grep -h "^TENANT" $OUT/$name.B.out | awk -F, '{printf "   B: %.1f it/s  p99 %.2f ms\n", $9, $8}'
  awk -F', ' '{gsub(/ W/,"",$2); gsub(/ MHz/,"",$3); p+=$2; c+=$3; k++} END{if(k) printf "   GPU %.0f W, %.0f MHz\n", p/k, c/k}' $OUT/$name.nvml.csv
  sleep 3
}
echo "#### scenario 1: A protected, B heavy GEMM (as S20)"
for L in 6 12; do
  run A${L}_alone $L none none
  SLO=$(awk -v t=$(ttft A${L}_alone_A) 'BEGIN{printf "%.0f", 1.3*t}'); echo "   SLO=$SLO ms"
  run A${L}_none     $L heavy none
  run A${L}_tgs880   $L heavy tgs  880
  run A${L}_prio880  $L heavy prio 880
  run A${L}_tgs250   $L heavy tgs  250
  run A${L}_prio250  $L heavy prio 250
done
echo "#### scenario 2: A self-overloaded (11/s), B light GEMM"
run A6_ref 6 none none
SLO=$(awk -v t=$(ttft A6_ref_A) 'BEGIN{printf "%.0f", 1.3*t}'); echo "   SLO=$SLO ms (1.3 x A alone @6, A's nominal load)"
run A11_alone   11 none  none
run A11_none    11 light none
run A11_tgs880  11 light tgs  880
run A11_prio880 11 light prio 880
run B_light_alone 0 light none
kill $S1 2>/dev/null; sleep 5; kill -9 $S1 2>/dev/null
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
