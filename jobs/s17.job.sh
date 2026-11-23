#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=25a-hgpn010,25a-hgpn007
#SBATCH --time=00:28:00
# vPower S17: fully black-box runtime control. A (SGLang) runs under shim8 (VP_GTIME=1: GPU time of every cuGraphLaunch
# into /dev/shm/vp_A); B under shim8 too (gate). vp_balloon5 never reads an application metric: it pauses B for 300 ms
# every 5 s to learn A's per-graph baseline, and paces B (AIMD) when A's graphs run >15% slower than baseline.
# (based on s14b: rerun with --disable-radix-cache; earlier arms' prompts hit the prefix cache). Original: hypervisor-side bandwidth/power balloon on top of SM partitioning (MPS 50/50).
# Batch tenant B runs under the vPower shim (VP_TENANT=B); vp_balloon.py reads tenant A's ITL histogram
# (SGLang /metrics) and paces B's launches (AIMD on A's ITL p90 vs SLO 10 ms). Neither tenant is modified.
# (setup as S13:)
#   tenant A: latency-sensitive LLM service (SGLang, Qwen3-4B bf16, CUDA graphs), random in 1024 / out 256, 8 req/s
#   tenant B: batch job (vp_tenant5): gemm (compute + power heavy) or triad (bandwidth heavy), runs through A's bench
# Isolation mechanisms (A server restarted per mechanism):
#   none : both clients unrestricted
#   part : SM partition by MPS active-thread percentage (A 50%, B 50%)
#   prio : no partition, B at MPS client priority 1 (below normal)
# References: A alone; B alone (full GPU and 50%).
# NVML sampled every 200 ms during each bench (power, SM clock, temperature, clock event reasons).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s17_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
M=$HOME/models/Qwen3-4B
T="$VP_DIR/vp_tenant5"
PORT=$((31000 + RANDOM % 2000))
echo "== node $(hostname) $(date -Is) port $PORT"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
COMMON="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.45 --context-length 4096 --max-running-requests 128 --enable-metrics --disable-radix-cache"

nvlog() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 200 > "$1" 2>&1 & echo $!; }

start_server() {  # start_server <name> <env>
  local name=$1 envp=$2
  env $envp LD_PRELOAD=$VP_DIR/vp_shim8.so VP_TENANT=A VP_GTIME=1 VP_PROBE_MS=1000000000 timeout 1200 $PY -m sglang.launch_server $COMMON > $OUT/$name.server.log 2>&1 &
  SP=$!; local ok=0
  for i in $(seq 1 150); do
    curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $SP 2>/dev/null || break; sleep 3
  done
  echo "== server $name healthy=$ok after ~$((i*3)) s ($envp)"
  # warm-up
  timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
    --random-input-len 1024 --random-output-len 64 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 \
    --tokenizer $M --disable-tqdm > /dev/null 2>&1
}
stop_server() { kill $SP 2>/dev/null; sleep 5; kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3; }

bench() {  # bench <name> <B kind or none> <B env>
  local name=$1 bk=$2 benv=$3 bp=""
  local nv=$(nvlog $OUT/$name.nvml.csv)
  local cp=""
  if [ "$bk" != none ]; then
    rm -f /dev/shm/vp_B
    env $benv LD_PRELOAD=$VP_DIR/vp_shim3.so VP_TENANT=B timeout 120 "$T" --groups=native --kind=$bk --secs=60 --tag=B > $OUT/$name.B.out 2>&1 &
    bp=$!
    if [ "${BMODE:-fixed}" = bb ]; then
      timeout 100 $PY $VP_DIR/vp_balloon5.py --victim A --batch B --log $OUT/$name.balloon.csv --secs 90 > $OUT/$name.balloon.log 2>&1 &
    else
      timeout 100 $PY $VP_DIR/vp_balloon5.py --victim A --batch B --mode fixed --log $OUT/$name.balloon.csv --secs 90 > $OUT/$name.balloon.log 2>&1 &
    fi
    cp=$!; sleep 3
  fi
  timeout 200 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
    --random-input-len 1024 --random-output-len 256 --random-range-ratio 1.0 --num-prompts 320 --request-rate 8 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$name.json --output-details > $OUT/$name.bench.log 2>&1
  [ -n "$bp" ] && wait $bp
  [ -n "$cp" ] && kill $cp 2>/dev/null
  kill $nv 2>/dev/null
  echo "-- $name (B=$bk $benv)  rejected_in_log=$(grep -c 'longer than the model' $OUT/*.server.log 2>/dev/null | awk -F: '{s+=$NF} END{print s+0}')"
  grep -E "Output token throughput|Median TTFT|P99 TTFT|Median ITL|P99 ITL" $OUT/$name.bench.log | sed 's/^/   /'
  [ -n "$bp" ] && grep -hE "^TENANT|vp_shim\] tenant" $OUT/$name.B.out | sed 's/^/   /'
  [ -f $OUT/$name.balloon.csv ] && awk -F, 'NR>1 && $2=="ctl"{n++; s+=$5; if($3>0){m++; d+=$3}} END{if(n) printf "   balloon rows=%d mean pace_us=%.0f mean slowdown=%.3f\n", n, s/n, (m?d/m:0)}' $OUT/$name.balloon.csv
}

P50="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"
start_server part "$P50"
bench part_solo none ""
python3 -c "import os;print('   vp_A shm bytes', os.path.getsize('/dev/shm/vp_A'))" 2>/dev/null
BMODE=fixed bench triad_none triad "$P50"
BMODE=bb    bench triad_bb   triad "$P50"
BMODE=fixed bench gemm_none  gemm  "$P50"
BMODE=bb    bench gemm_bb    gemm  "$P50"
BMODE=bb    bench triad_bb2  triad "$P50"
stop_server
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
