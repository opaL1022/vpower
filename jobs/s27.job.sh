#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:29:00
# vPower S27: running at the same time vs taking turns. Two SGLang tenants, shim15, no power controller.
#   conc  : run concurrently
#   inter : vp_inter.py arbiter, one tenant on the GPU at a time (work conserving, quantum 10 ms, queue bound 1.5 ms)
# both with SM share 50/50 and 100/100 (MPS active thread percentage; servers restarted). Rates 8/8 (2 rounds) and 5/5.
# alone / alone_inter: reference and arbiter overhead with the other tenant idle.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s27_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
J=$SLURM_JOB_ID
M=$HOME/models/Qwen3-4B
PORT=$((31000 + RANDOM % 1000)); PORT2=$((PORT + 1000))
echo "== node $(hostname) $(date -Is) port $PORT"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE, abort"; exit 3; fi
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
nvlog() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 200 > "$1" 2>&1 & echo $!; }
SH="LD_PRELOAD=$VP_DIR/vp_shim15.so VP_GGATE=1 VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_GRAPH_CLS=1 VP_PROBE_MS=1000000000"
C1="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
C2="--model-path $M --host 127.0.0.1 --port $PORT2 --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
S1=""; S2=""
start() {  # start <sm percent>
  rm -f /dev/shm/vp_A$J /dev/shm/vp_B$J
  env CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$1 $SH VP_TENANT=A$J timeout 1700 $PY -m sglang.launch_server $C1 > $OUT/srvA$1.log 2>&1 & S1=$!
  sleep 30
  env CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$1 $SH VP_TENANT=B$J timeout 1700 $PY -m sglang.launch_server $C2 > $OUT/srvB$1.log 2>&1 & S2=$!
  for p in $PORT $PORT2; do for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$p/health > /dev/null 2>&1 && break; sleep 3; done; done
  echo "== servers up (SM $1%) $(date +%T)"
  for p in $PORT $PORT2; do timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $p --dataset-name random-ids \
    --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 --tokenizer $M --disable-tqdm > /dev/null 2>&1; done
}
stopsrv() { kill $S1 $S2 2>/dev/null; sleep 6; kill -9 $S1 $S2 2>/dev/null; pkill -9 -u $USER -P $S1 2>/dev/null; sleep 8; }
bench() {  # bench <port> <name> <rate>
  timeout 150 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $1 --dataset-name random-ids \
    --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts $(( $3 * 40 )) --request-rate $3 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$2.json > $OUT/$2.bench.log 2>&1
}
run() {  # run <name> <rateA> <rateB> <conc|inter>
  local name=$1 ra=$2 rb=$3 how=$4 ap="" bp="" cp=""
  local nv=$(nvlog $OUT/$name.nvml.csv)
  [ $how = inter ] && { timeout 170 $PY $VP_DIR/vp_inter.py --tenants A$J,B$J --secs 160 > $OUT/$name.inter.log 2>&1 & cp=$!; sleep 1; }
  [ $ra != 0 ] && { bench $PORT ${name}_A $ra & ap=$!; }
  [ $rb != 0 ] && { bench $PORT2 ${name}_B $rb & bp=$!; }
  [ -n "$ap" ] && wait $ap; [ -n "$bp" ] && wait $bp
  [ -n "$cp" ] && { kill $cp 2>/dev/null; wait $cp 2>/dev/null; }
  kill $nv 2>/dev/null
  echo "-- $name (A@$ra B@$rb $how)"
  for t in A B; do [ -f $OUT/${name}_$t.bench.log ] && echo "   $t: $(grep -E 'Median E2E|Median TTFT|P99 TTFT|Median ITL|Output token' $OUT/${name}_$t.bench.log | awk '{printf "%s=%s  ", $1" "$2, $NF}')"; done
  [ -n "$cp" ] && echo "   $(tail -1 $OUT/$name.inter.log)"
  $PY - $OUT/$name.nvml.csv <<'PY' 2>/dev/null
import csv, sys
P=[];F=[];R=0
for r in csv.reader(open(sys.argv[1])):
    try: p=float(r[1].replace("W","")); f=float(r[2].replace("MHz","")); x=int(r[4],16)
    except Exception: continue
    if p<150: continue
    P.append(p);F.append(f);R+=bool(x&4)
if P: print("   active %.0f s, %.0f W, %.0f MHz (min %.0f), power-capped %.0f%%, energy %.0f kJ"%(len(P)*.2,sum(P)/len(P),sum(F)/len(F),min(F),100*R/len(P),sum(P)*.2/1e3))
PY
  sleep 3
}
for pct in 50 100; do
  start $pct
  echo "#### SM $pct%"
  run p${pct}_alone 8 0 conc
  run p${pct}_alone_inter 8 0 inter
  for r in 1 2; do
    run p${pct}_r8_conc_$r 8 8 conc
    run p${pct}_r8_inter_$r 8 8 inter
  done
  run p${pct}_r5_conc 5 5 conc
  run p${pct}_r5_inter 5 5 inter
  stopsrv
done
rm -f /dev/shm/vp_A$J /dev/shm/vp_B$J
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
