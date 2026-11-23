#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:29:00
# vPower S25: unified controller (vp_unified.py): same period, AIMD, floor, actuator and attribution in every mode; only
# the decision signal differs: none / perf (bidirectional TGS-like) / power (shares) / hybrid (SLO violation AND clock
# loss, throttle the non-victim above its power share). FLOOR below is set per copy of this script (880 or 250).
# Scenarios: s1 A self-overloaded (A 11/s, B 3/s, two SGLang); s2 symmetric (8/s each); s3 A hurt by heavy GEMM
# tenant G without an SLO (A 6/s; B server idle). Tenants as S23d / S24.
FLOOR=880
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s25_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
J=$SLURM_JOB_ID  # shm names are per node, not per job: tenant names must be unique across jobs sharing a node
M=$HOME/models/Qwen3-4B
T="$VP_DIR/vp_tenant6"
PORT=$((31000 + RANDOM % 1000)); PORT2=$((PORT + 1000))
echo "== node $(hostname) $(date -Is) port $PORT floor $FLOOR"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE (HW slowdown / power brake at idle), abort"; exit 3; fi
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
nvlog() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 200 > "$1" 2>&1 & echo $!; }
SH="LD_PRELOAD=$VP_DIR/vp_shim14.so VP_GGATE=1 VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_GRAPH_CLS=1 VP_PROBE_MS=1000000000"
P50="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"
C1="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
C2="--model-path $M --host 127.0.0.1 --port $PORT2 --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
rm -f /dev/shm/vp_A$J /dev/shm/vp_B$J /dev/shm/vp_G$J
env $P50 $SH VP_TENANT=A$J timeout 2400 $PY -m sglang.launch_server $C1 > $OUT/srvA.log 2>&1 & S1=$!
sleep 30
env $P50 $SH VP_TENANT=B$J timeout 2400 $PY -m sglang.launch_server $C2 > $OUT/srvB.log 2>&1 & S2=$!
for p in $PORT $PORT2; do for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$p/health > /dev/null 2>&1 && break; sleep 3; done; done
echo "== servers up $(date +%T)"
for p in $PORT $PORT2; do timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $p --dataset-name random-ids \
  --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 --tokenizer $M --disable-tqdm > /dev/null 2>&1; done
bench() {  # bench <port> <name> <rate>
  timeout 150 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $1 --dataset-name random-ids \
    --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts $(( $3 * 40 )) --request-rate $3 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$2.json > $OUT/$2.bench.log 2>&1
}
ttft() { awk '/Median TTFT/{printf "%.0f", $NF}' $OUT/$1.bench.log; }
run() {  # run <name> <rateA> <rateB> <G: none|heavy> <mode>
  local name=$1 ra=$2 rb=$3 g=$4 mode=$5 cp="" gp="" b1="" ten=""
  local nv=$(nvlog $OUT/$name.nvml.csv)
  if [ $g = heavy ]; then
    rm -f /dev/shm/vp_G$J
    env $P50 $SH VP_TENANT=G$J timeout 120 "$T" --groups=native --kind=gemm --gap_us=0 --secs=60 --tag=G > $OUT/$name.G.out 2>&1 & gp=$!
    sleep 2
    ten="--tenant A$J=http://127.0.0.1:$PORT/metrics:$SLO_A --tenant G$J"
  else
    ten="--tenant A$J=http://127.0.0.1:$PORT/metrics:$SLO_A --tenant B$J=http://127.0.0.1:$PORT2/metrics:$SLO_B"
  fi
  timeout 170 $PY $VP_DIR/vp_unified.py --mode $mode $ten --floor $FLOOR --log $OUT/$name.ctl.csv --secs 160 > $OUT/$name.ctl.log 2>&1 & cp=$!
  sleep 2
  [ $ra != 0 ] && { bench $PORT ${name}_A $ra & b1=$!; }
  [ $rb != 0 ] && bench $PORT2 ${name}_B $rb
  [ -n "$b1" ] && wait $b1
  [ -n "$gp" ] && { kill $gp 2>/dev/null; wait $gp 2>/dev/null; }
  kill $cp 2>/dev/null; wait $cp 2>/dev/null; kill $nv 2>/dev/null
  echo "-- $name (A@$ra B@$rb G=$g, $mode, floor $FLOOR)"
  for t in A B; do [ -f $OUT/${name}_$t.bench.log ] && echo "   $t: $(grep -E 'Median E2E|Median TTFT|P99 TTFT|Output token' $OUT/${name}_$t.bench.log | awk '{printf "%s=%s  ", $1" "$2, $NF}')"; done
  [ -n "$gp" ] && grep -h "^TENANT" $OUT/$name.G.out | awk -F, '{printf "   G: %.1f it/s  p99 %.2f ms\n", $9, $8}'
  awk -F', ' '{gsub(/ W/,"",$2); gsub(/ MHz/,"",$3); p+=$2; c+=$3; k++} END{if(k) printf "   GPU %.0f W, %.0f MHz\n", p/k, c/k}' $OUT/$name.nvml.csv
  $PY - $OUT/$name.ctl.csv <<'PY' 2>/dev/null
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
if r:
    cols = [k for k in r[0] if k.startswith(("dyn_", "vf_", "contended"))]
    print("   n=%d  " % len(r) + "  ".join("%s=%.2f" % (k, sum(float(x[k]) for x in r) / len(r)) for k in cols))
PY
  sleep 3
}
SLO_A=1000; SLO_B=1000
run aloneA6  6 0 none none
run aloneB3  0 3 none none
run aloneB8  0 8 none none
run aloneA11 11 0 none none
A6=$(ttft aloneA6_A); B3=$(ttft aloneB3_B); B8=$(ttft aloneB8_B)
echo "   alone TTFT: A@6=$A6 B@3=$B3 B@8=$B8"
SLO_A=$(awk -v t=$A6 'BEGIN{printf "%.0f", 1.3*t}'); SLO_B=$(awk -v t=$B3 'BEGIN{printf "%.0f", 1.3*t}')
echo "#### s1 A self-overloaded SLO_A=$SLO_A SLO_B=$SLO_B"
for m in none perf power hybrid; do run s1_$m 11 3 none $m; done
SLO_A=$(awk -v t=$B8 'BEGIN{printf "%.0f", 1.3*t}'); SLO_B=$SLO_A
echo "#### s2 symmetric SLO=$SLO_A"
for m in none perf power hybrid; do run s2_$m 8 8 none $m; done
SLO_A=$(awk -v t=$A6 'BEGIN{printf "%.0f", 1.3*t}')
echo "#### s3 A hurt by GEMM SLO_A=$SLO_A"
for m in none perf power hybrid; do run s3_$m 6 0 heavy $m; done
kill $S1 $S2 2>/dev/null; sleep 5; kill -9 $S1 $S2 2>/dev/null
rm -f /dev/shm/vp_A$J /dev/shm/vp_B$J /dev/shm/vp_G$J
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
