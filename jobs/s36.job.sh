#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039],25a-hgpn064
#SBATCH --no-requeue
#SBATCH --time=00:29:00
# vPower S36: externality matrix under the real 700 W cap. Fixed vf on one tenant, what does the neighbour gain, what does it lose
# itself, how many watts are freed. A6H does not hit the cap: negative control for the power channel.
TAG=s36
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/${TAG}_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
J=$SLURM_JOB_ID
M=$HOME/models/Qwen3-4B
T="$VP_DIR/vp_tenant6"
PORT=$((31000 + RANDOM % 1000))
echo "== node $(hostname) $(date -Is) port $PORT"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE, abort"; exit 3; fi
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
SH="LD_PRELOAD=$VP_DIR/vp_shim16.so VP_SENS_MIN=1.0 VP_GGATE=1 VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_GRAPH_CLS=1 VP_PROBE_MS=1000000000"
P50="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"
C1="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
rm -f /dev/shm/vp_A$J /dev/shm/vp_G$J /dev/shm/vp_H$J
SECS=30
waitA() { $PY - /dev/shm/vp_A$J <<'PY'
import struct, sys, time
f = lambda: struct.unpack("Q", open(sys.argv[1], "rb").read(16)[8:16])[0]
b, t = f(), time.time()
while f() < b + 100 and time.time() - t < 40: time.sleep(0.1)
PY
}
bench() {  # bench <name> <rate>
  exec timeout 70 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
    --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts $(( $2 * 40 )) --request-rate $2 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$1.json > $OUT/$1.bench.log 2>&1
}
tenant() { rm -f /dev/shm/vp_$1$J; exec env $P50 $SH VP_TENANT=$1$J timeout 90 "$T" --groups=native --kind=$2 --gap_us=$3 --secs=$4 --tag=$1 > $OUT/$5.$1.out 2>&1; }
A_up() { env $P50 $SH VP_TENANT=A$J timeout 1700 $PY -m sglang.launch_server $C1 > $OUT/srvA.log 2>&1 & S1=$!
  for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && break; sleep 3; done
  timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 --tokenizer $M --disable-tqdm > /dev/null 2>&1
  echo "== A up $(date +%T)"; }
end() { kill $S1 2>/dev/null; sleep 5; kill -9 $S1 2>/dev/null; rm -f /dev/shm/vp_A$J /dev/shm/vp_G$J /dev/shm/vp_H$J; echo quit | timeout 20 nvidia-cuda-mps-control; echo "== done $(date -Is)"; }
trace() { local name=$1; shift; timeout 60 $PY $VP_DIR/vp_trace.py --out $OUT/$name.csv "$@" 2> $OUT/$name.trace.err; }
sum() { $PY - $OUT/$1.csv $1 <<'PY' 2>/dev/null
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))[8:]
dt = float(r[-1]["t"]) - float(r[0]["t"])
s = "-- %s  %.0f W  %.0f MHz" % (sys.argv[2], (float(r[-1]["mJ"]) - float(r[0]["mJ"])) / 1000 / dt, sum(float(x["mhz"]) for x in r) / len(r))
for k in r[0]:
    if k.startswith("launch_"):
        n = k[7:]
        s += "  %s %.0f/s busy %s" % (n, (float(r[-1][k]) - float(r[0][k])) / dt, "/".join("%.2f" % ((float(r[-1]["b%d_%s" % (c, n)]) - float(r[0]["b%d_%s" % (c, n)])) / 1e6 / dt) for c in range(3)))
print(s)
PY
}
# arm <name> <rate or 0> <vf spec or -> <"T kind gap">...
arm() {
  local name=$1 rate=$2 vf=$3; shift 3
  local tn="" pids="" bp="" va="" secs=30
  for g in "$@"; do ( set -- $g; tenant $1 $2 $3 80 $name ) & pids="$pids $!"; tn="$tn --tenant ${g%% *}=${g%% *}$J"; done
  [ -n "$pids" ] && sleep 3
  [ "$vf" != - ] && va="--fixed_vf $vf"
  if [ $rate != 0 ]; then tn="--tenant A=A$J $tn"; bench $name $rate & bp=$!; waitA; secs=36; fi
  trace $name $tn --secs $secs $va
  [ -n "$bp" ] && { wait $bp 2>/dev/null; sleep 3; }
  [ -n "$pids" ] && { kill $pids 2>/dev/null; wait $pids 2>/dev/null; }
  sum $name; [ -n "$bp" ] && grep -E "Median E2E|Median TTFT" $OUT/$name.bench.log; sleep 2
}
trace idle0 --secs 8; sum idle0
A_up
trace idleA --tenant A=A$J --secs 8; sum idleA
arm soloG 0 - "G gemm 0"; arm soloH 0 - "H triad 0"; arm soloL 0 - "H gemm 3000"; arm soloA 6 -
GH() { arm GH_n_$1 0 - "G gemm 0" "H triad 0"; arm GH_g_$1 0 G:500 "G gemm 0" "H triad 0"; arm GH_h_$1 0 H:500 "G gemm 0" "H triad 0"; }
GL() { arm GL_n_$1 0 - "G gemm 0" "H gemm 3000"; arm GL_g_$1 0 G:500 "G gemm 0" "H gemm 3000"; arm GL_h_$1 0 H:500 "G gemm 0" "H gemm 3000"; }
AG() { arm AG_n_$1 6 - "G gemm 0"; arm AG_a_$1 6 A:800 "G gemm 0"; arm AG_g_$1 6 G:500 "G gemm 0"; }
AH() { arm AH_n_$1 6 - "H triad 0"; arm AH_a_$1 6 A:800 "H triad 0"; arm AH_h_$1 6 H:500 "H triad 0"; }
echo "#### round 1 $SECONDS"; GH 1; GL 1; AG 1; AH 1
echo "#### round 2 $SECONDS"; AH 2; AG 2; GL 2; GH 2
end
