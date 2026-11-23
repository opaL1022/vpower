#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:29:00
# vPower S29: (a) two batch tenants with no SLO (perf has no signal at all): G (gemm), H (gemm / triad / light gemm),
# none vs power shares (floor 250). (b) attribution accuracy: per-tenant dynamic energy attributed in a co-run vs the same
# tenant's fixed-rate load run alone (uncapped pairs and one capped pair).
TAG=s29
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
PORT=$((31000 + RANDOM % 1000)); PORT2=$((PORT + 1000))
echo "== node $(hostname) $(date -Is) port $PORT"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE, abort"; exit 3; fi
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
SH="LD_PRELOAD=$VP_DIR/vp_shim14.so VP_GGATE=1 VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_GRAPH_CLS=1 VP_PROBE_MS=1000000000"
P50="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"
C1="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
C2="--model-path $M --host 127.0.0.1 --port $PORT2 --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
rm -f /dev/shm/vp_A$J /dev/shm/vp_B$J /dev/shm/vp_G$J /dev/shm/vp_H$J
bench() {  # bench <port> <name> <rate>
  timeout 150 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $1 --dataset-name random-ids \
    --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts $(( $3 * 40 )) --request-rate $3 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$2.json > $OUT/$2.bench.log 2>&1
}
ttft() { awk "/Median TTFT/{printf \"%.0f\", \$NF}" $OUT/$1.bench.log; }
show() { for t in A B; do [ -f $OUT/${1}_$t.bench.log ] && echo "   $t: $(grep -E "Median E2E|Median TTFT|P99 TTFT" $OUT/${1}_$t.bench.log | awk "{printf \"%s=%s  \", \$1\" \"\$2, \$NF}")"; done; }
tenant() { exec env $P50 $SH VP_TENANT=$1$J timeout 130 "$T" --groups=native --kind=$2 --gap_us=$3 --secs=$4 --tag=$1 > $OUT/$5.$1.out 2>&1; }
tout() { grep -h "^TENANT" $OUT/$1.$2.out | awk -F, -v t=$2 "{printf \"   %s: %.1f it/s  p99 %.2f ms
\", t, \$9, \$8}"; }
A_up() { env $P50 $SH VP_TENANT=A$J timeout 1700 $PY -m sglang.launch_server $C1 > $OUT/srvA.log 2>&1 & S1=$!
  for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && break; sleep 3; done
  timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 --tokenizer $M --disable-tqdm > /dev/null 2>&1
  echo "== A up $(date +%T)"; }
B_up() { env $P50 $SH VP_TENANT=B$J timeout 1700 $PY -m sglang.launch_server $C2 > $OUT/srvB.log 2>&1 & S2=$!
  for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$PORT2/health > /dev/null 2>&1 && break; sleep 3; done
  timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT2 --dataset-name random-ids --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 --tokenizer $M --disable-tqdm > /dev/null 2>&1
  echo "== B up $(date +%T)"; }
end() { kill $S1 $S2 2>/dev/null; sleep 5; kill -9 $S1 $S2 2>/dev/null; rm -f /dev/shm/vp_A$J /dev/shm/vp_B$J /dev/shm/vp_G$J /dev/shm/vp_H$J; echo quit | timeout 20 nvidia-cuda-mps-control; echo "== done $(date -Is)"; }
batch() {  # batch <name> <kindH> <gapH> <mode>
  local name=$1
  rm -f /dev/shm/vp_G$J /dev/shm/vp_H$J
  tenant G gemm 0 42 $name & local g=$!
  tenant H $2 $3 42 $name & local h=$!
  sleep 2
  timeout 60 $PY $VP_DIR/vp_unified.py --mode $4 --tenant G$J --tenant H$J --floor 250 --log $OUT/$name.ctl.csv --secs 38 > $OUT/$name.ctl.log 2>&1 & local c=$!
  wait $g $h; kill $c 2>/dev/null; wait $c 2>/dev/null
  echo "-- $name"; tout $name G; tout $name H
  $PY - $OUT/$name.ctl.csv <<'PY' 2>/dev/null
import csv, sys
r = [x for x in csv.DictReader(open(sys.argv[1])) if float(x["t"]) > 3]
ks = [k for k in r[0] if k.startswith(("dyn_", "vf_"))]
print("   %.0f W %.0f MHz  " % (sum(float(x["P"]) for x in r)/len(r), sum(float(x["mhz"]) for x in r)/len(r)) + "  ".join("%s=%.0f" % (k[:5], sum(float(x[k]) for x in r)/len(r)) for k in ks))
PY
  sleep 2
}
echo "#### (a) batch"
for k in "gemm 0" "triad 0" "gemm 3000"; do set -- $k; for m in none power; do batch b_$1$2_$m $1 $2 $m; done; done
A_up; B_up
echo "#### (b) attribution"
# measure <name> <rateA> <rateB> <kind H or none> <gap>; none mode only logs. Energy over the run comes from the csv.
measure() {
  local name=$1 ra=$2 rb=$3 k=$4 gap=$5 h="" a="" c=""
  if [ $k != none ]; then rm -f /dev/shm/vp_H$J; tenant H $k $gap 46 $name & h=$!; sleep 2; fi
  [ -f /dev/shm/vp_H$J ] || $PY -c "open('/dev/shm/vp_H$J','wb').write(b'\0'*19096)"
  timeout 70 $PY $VP_DIR/vp_unified.py --mode none --tenant A$J --tenant B$J --tenant H$J --floor 250 --log $OUT/$name.ctl.csv --secs 60 > $OUT/$name.ctl.log 2>&1 & c=$!
  sleep 2
  [ $ra != 0 ] && { bench $PORT ${name}_A $ra & a=$!; }
  [ $rb != 0 ] && bench $PORT2 ${name}_B $rb
  [ -n "$a" ] && wait $a
  [ -z "$a$h" ] || true
  [ $ra = 0 ] && [ $rb = 0 ] && sleep 40
  [ -n "$h" ] && { kill $h 2>/dev/null; wait $h 2>/dev/null; }
  kill $c 2>/dev/null; wait $c 2>/dev/null
  $PY - $OUT/$name.ctl.csv $name <<'PY' 2>/dev/null
import csv, sys
r = [x for x in csv.DictReader(open(sys.argv[1])) if 2 < float(x["t"]) < 42]
dt = (float(r[-1]["t"]) - float(r[0]["t"])) / max(len(r) - 1, 1)
out = {k[4:5]: sum(float(x[k]) for x in r) * dt / 1000 for k in r[0] if k.startswith("dyn_")}
print("-- %s  %.0f W %.0f MHz  attributed kJ: %s  total %.2f" % (sys.argv[2], sum(float(x["P"]) for x in r)/len(r), sum(float(x["mhz"]) for x in r)/len(r), " ".join("%s=%.2f" % kv for kv in out.items()), sum(out.values())))
PY
  sleep 3
}
for r in 1 2; do
  measure A4_$r 4 0 none 0
  measure B4_$r 0 4 none 0
  measure B8_$r 0 8 none 0
  measure A8_$r 8 0 none 0
  measure Hg_$r 0 0 gemm 8000
  measure Ht_$r 0 0 triad 0
  measure A4Hg_$r 4 0 gemm 8000
  measure A4Ht_$r 4 0 triad 0
  measure A4B4_$r 4 4 none 0
  measure A8B8_$r 8 8 none 0
done
end
