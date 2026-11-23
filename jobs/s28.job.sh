#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:29:00
# vPower S28: what performance feedback cannot do. (a) Virtual power budget 500 W with A@6 + heavy GEMM G: none / perf /
# budget / budget + burst credit (floor 250). Metric: share of 1 s windows above budget, A E2E, G it/s. (b) Reaction lag:
# G heavy starts as a step 15 s into A's load, modes perf / power / hybrid, A at 6 and 2 req/s: time to G's first throttle.
TAG=s28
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
SLO_A=1000
A_up
run_b() {  # run_b <name> <mode args...>
  local name=$1; shift
  tenant G gemm 0 58 $name & local gp=$!
  sleep 2
  timeout 150 $PY $VP_DIR/vp_unified.py --tenant A$J=http://127.0.0.1:$PORT/metrics:$SLO_A --tenant G$J --floor 250 --log $OUT/$name.ctl.csv --secs 120 "$@" > $OUT/$name.ctl.log 2>&1 & local cp=$!
  sleep 2
  bench $PORT ${name}_A 6
  wait $gp; kill $cp 2>/dev/null; wait $cp 2>/dev/null
  echo "-- $name"; show $name; tout $name G
  $PY - $OUT/$name.ctl.csv 500 <<'PY' 2>/dev/null
import csv, sys
r = list(csv.DictReader(open(sys.argv[1]))); B = float(sys.argv[2])
r = [x for x in r if 3 < float(x["t"]) < 44]
w = [sum(float(x["P"]) for x in r[i:i+2])/2 for i in range(0, len(r)-1, 2)]
d = [k for k in r[0] if k.startswith("dyn_")]; f = [k for k in r[0] if k.startswith("vf_")]
print("   1s windows over budget %.0f%%  over by >5%% %.0f%%  mean %.0f W  " % (100*sum(p > B for p in w)/len(w), 100*sum(p > 1.05*B for p in w)/len(w), sum(w)/len(w))
      + "  ".join("%s=%.0f" % (k.split("6")[0], sum(float(x[k]) for x in r)/len(r)) for k in d+f))
PY
  sleep 3
}
bench $PORT aloneA6_A 6; echo "-- aloneA6"; show aloneA6; SLO_A=$(awk -v t=$(ttft aloneA6_A) 'BEGIN{printf "%.0f", 1.3*t}'); echo "   SLO_A=$SLO_A"; sleep 3
echo "#### (a) budget 500 W"
for r in 1 2; do
  run_b none_$r --mode none
  run_b perf_$r --mode perf
  run_b bud_$r --mode budget --budget 500
  run_b cred_$r --mode budget --budget 500 --credit_s 10
done
echo "#### (b) reaction lag (G starts 15 s into A's load)"
lag() {  # lag <name> <mode> <rate>
  local name=$1 mode=$2 rate=$3
  tenant G gemm 0 42 $name & local gp=$!
  sleep 1
  timeout 60 $PY $VP_DIR/vp_unified.py --mode $mode --tenant A$J=http://127.0.0.1:$PORT/metrics:$SLO_A --tenant G$J --floor 250 --log $OUT/$name.ctl.csv --secs 40 > $OUT/$name.ctl.log 2>&1 & local cp=$!
  $PY $VP_DIR/vp_onset.py G$J --hold_after 1 --delay 15 > $OUT/$name.onset 2>&1 &
  local op=$!
  sleep 2
  timeout 60 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts $(( rate * 35 )) --request-rate $rate --tokenizer $M --disable-tqdm > $OUT/$name.bench.log 2>&1
  wait $op; wait $gp; kill $cp 2>/dev/null; wait $cp 2>/dev/null
  $PY - $OUT/$name.ctl.csv $OUT/$name.onset $name <<'PY' 2>/dev/null
import csv, sys
r = list(csv.DictReader(open(sys.argv[1]))); on = float(open(sys.argv[2]).read().split()[1])
f = [k for k in r[0] if k.startswith("vf_G")][0]; c = "contended"
post = [x for x in r if float(x["epoch"]) >= on]
pre = [x for x in r if float(x["epoch"]) < on]
th = next((float(x["epoch"]) - on for x in post if float(x[f]) < 1000), None)
th3 = next((float(x["epoch"]) - on for x in post if float(x[f]) < 800), None)
cl = next((float(x["epoch"]) - on for x in post if int(x[c])), None)
print("-- %s  first throttle %s s, vf<800 %s s, clock loss seen %s s, pre-onset throttled rows %d/%d" % (sys.argv[3], th if th is None else round(th,2), th3 if th3 is None else round(th3,2), cl if cl is None else round(cl,2), sum(float(x[f])<1000 for x in pre), len(pre)))
PY
  sleep 2
}
for r in 1 2; do for rate in 6 2; do for m in perf power hybrid; do lag lag_${m}_${rate}_$r $m $rate; done; done; done
end
