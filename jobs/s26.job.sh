#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:25:00
# vPower S26: where do B's +33 % come from when A is overloaded (S25 s1: B@3 E2E 123 alone, 165 with A@11; throttling A
# did not help)? B fixed at 3 req/s, no controller, two rounds. Arms:
#   alone   : reference
#   a11     : A@11 (reproduce)
#   a11pin  : A@11, A and B servers + benches on disjoint CPU sets -> host CPU contention removed
#   hog     : no A, 12 CPU spinners, no GPU use -> host CPU contention only
#   triad   : no A, bandwidth tenant (vp_tenant6 triad) -> GPU memory bandwidth only
#   gemm    : no A, light GEMM tenant (gap 8 ms) -> GPU compute / power only
# B's GPU busy time per request (shim14 busy_us) separates GPU-side from host-side delay.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s26_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
J=$SLURM_JOB_ID
M=$HOME/models/Qwen3-4B
T="$VP_DIR/vp_tenant6"
PORT=$((31000 + RANDOM % 1000)); PORT2=$((PORT + 1000))
echo "== node $(hostname) $(date -Is) port $PORT"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE, abort"; exit 3; fi
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
nvlog() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 200 > "$1" 2>&1 & echo $!; }
SH="LD_PRELOAD=$VP_DIR/vp_shim14.so VP_GGATE=1 VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_GRAPH_CLS=1 VP_PROBE_MS=1000000000"
P50="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"
C1="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
C2="--model-path $M --host 127.0.0.1 --port $PORT2 --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
rm -f /dev/shm/vp_A$J /dev/shm/vp_B$J /dev/shm/vp_G$J
env $P50 $SH VP_TENANT=A$J timeout 1500 $PY -m sglang.launch_server $C1 > $OUT/srvA.log 2>&1 & S1=$!
sleep 30
env $P50 $SH VP_TENANT=B$J timeout 1500 $PY -m sglang.launch_server $C2 > $OUT/srvB.log 2>&1 & S2=$!
for p in $PORT $PORT2; do for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$p/health > /dev/null 2>&1 && break; sleep 3; done; done
echo "== servers up $(date +%T)"
for p in $PORT $PORT2; do timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $p --dataset-name random-ids \
  --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 --tokenizer $M --disable-tqdm > /dev/null 2>&1; done
# CPU sets: split what Slurm gave us in two
CPUS=$($PY -c 'import os; print(" ".join(map(str, sorted(os.sched_getaffinity(0)))))')
set -- $CPUS; ALL=$(echo $CPUS | tr ' ' ,); N=$#; HALF=$(( N / 2 ))
SET_A=$(echo $CPUS | cut -d' ' -f1-$HALF | tr ' ' ,); SET_B=$(echo $CPUS | cut -d' ' -f$(( HALF + 1 ))-$N | tr ' ' ,)
echo "== cpus all=$ALL A=$SET_A B=$SET_B"
tree() { echo $1; for c in $(pgrep -P $1); do tree $c; done; }
pin() { for p in $(tree $1); do taskset -a -cp $2 $p > /dev/null 2>&1; done; }
busy() { $PY -c 'import struct,sys; d=open("/dev/shm/vp_B'$J'","rb").read(); print(struct.unpack_from("<Q",d,19064)[0])'; }
bench() {  # bench <cpus> <port> <name> <rate>
  taskset -c $1 timeout 150 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $2 --dataset-name random-ids \
    --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts $(( $4 * 40 )) --request-rate $4 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$3.json > $OUT/$3.bench.log 2>&1
}
run() {  # run <name> <arm>
  local name=$1 arm=$2 ap="" gp="" hp="" ca=$ALL cb=$ALL
  local nv=$(nvlog $OUT/$name.nvml.csv)
  [ $arm = a11pin ] && { ca=$SET_A; cb=$SET_B; }
  pin $S1 $ca; pin $S2 $cb
  case $arm in
    triad) rm -f /dev/shm/vp_G$J; env $P50 $SH VP_TENANT=G$J timeout 90 "$T" --groups=native --kind=triad --gap_us=0 --secs=55 --tag=G > $OUT/$name.G.out 2>&1 & gp=$!; sleep 2 ;;
    gemm)  rm -f /dev/shm/vp_G$J; env $P50 $SH VP_TENANT=G$J timeout 90 "$T" --groups=native --kind=gemm --gap_us=8000 --secs=55 --tag=G > $OUT/$name.G.out 2>&1 & gp=$!; sleep 2 ;;
    hog)   for i in $(seq 1 12); do timeout 50 $PY -c 'while True: pass' & done; sleep 1 ;;
  esac
  local b0=$(busy)
  case $arm in a11|a11pin) bench $ca $PORT ${name}_A 11 & ap=$! ;; esac
  bench $cb $PORT2 ${name}_B 3
  [ -n "$ap" ] && wait $ap
  local b1=$(busy)
  [ -n "$gp" ] && { kill $gp 2>/dev/null; wait $gp 2>/dev/null; }
  [ $arm = hog ] && sleep 8
  kill $nv 2>/dev/null
  echo "-- $name ($arm) B busy/req $(( (b1 - b0) / 120 )) us"
  for t in A B; do [ -f $OUT/${name}_$t.bench.log ] && echo "   $t: $(grep -E 'Median E2E|Median TTFT|P99 TTFT|Median ITL' $OUT/${name}_$t.bench.log | awk '{printf "%s=%s  ", $1" "$2, $NF}')"; done
  [ -n "$gp" ] && grep -h "^TENANT" $OUT/$name.G.out | awk -F, '{printf "   G: %.1f it/s\n", $9}'
  awk -F', ' '{gsub(/ W/,"",$2); gsub(/ MHz/,"",$3); p+=$2; c+=$3; k++} END{if(k) printf "   GPU %.0f W, %.0f MHz\n", p/k, c/k}' $OUT/$name.nvml.csv
  sleep 3
}
for r in 1 2; do
  echo "#### round $r"
  for arm in alone a11 a11pin hog triad gemm; do run ${arm}_r$r $arm; done
done
kill $S1 $S2 2>/dev/null; sleep 5; kill -9 $S1 $S2 2>/dev/null
rm -f /dev/shm/vp_A$J /dev/shm/vp_B$J /dev/shm/vp_G$J
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
