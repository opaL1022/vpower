#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039],25a-hgpn064,25a-hgpn014
#SBATCH --no-requeue
#SBATCH --time=00:25:00
# vPower S37: VRAM trace of an LLM server and a GEMM tenant (shim17): allocations, buffers per launch, lookahead, with idle phases.
TAG=s37c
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
SH="LD_PRELOAD=$VP_DIR/vp_shim17.so VP_MLOG=$OUT/mlog VP_GGATE=1 VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_GRAPH_CLS=1 VP_PROBE_MS=1000000000"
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
env $P50 $SH VP_TENANT=G0$J VP_MLOG=$OUT/mlogS timeout 30 "$T" --groups=native --kind=gemm --gap_us=0 --secs=3 --tag=G > $OUT/gs.out 2>&1
NL=$(cat $OUT/mlogS* | grep -c "^L"); NP=$(cat $OUT/mlogS* | awk -F, '$1=="L" && $7!=""' | wc -l); echo "== pointer gate: $NP of $NL launches"
if [ "$NL" -lt 100 ] || [ $(( NP * 2 )) -lt "$NL" ]; then echo "== POINTER GATE FAILED, abort"; end; exit 4; fi
mark() { echo "P,$(date +%s.%N),$1" >> $OUT/phases.csv; nvidia-smi --query-gpu=memory.used --format=csv,noheader >> $OUT/phases.csv; }
A_up
mark idle1; sleep 20
mark bench6; ( bench b6 6 )
mark idle2; sleep 20
mark bench2; timeout 60 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 60 --request-rate 2 --tokenizer $M --disable-tqdm --output-file $OUT/b2.json > $OUT/b2.bench.log 2>&1
mark idle3; sleep 10
mark done
grep -hE "Median E2E|Median TTFT" $OUT/b6.bench.log $OUT/b2.bench.log
kill -TERM $S1; sleep 8
env $P50 $SH VP_TENANT=G$J VP_MLOG=$OUT/mlogG timeout 30 "$T" --groups=native --kind=gemm --gap_us=0 --secs=6 --tag=G > $OUT/g.out 2>&1
grep -c . $OUT/mlog* ; grep -h "^S," $OUT/mlog* | sort -u | head -40
for f in $OUT/mlog*; do echo "$f $(cut -c1 $f | sort | uniq -c | tr "\n" " ")"; done
end
