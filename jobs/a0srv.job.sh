#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=25a-hgpn010
#SBATCH --time=00:29:00
#SBATCH --no-requeue
# A0 serving baseline (SCOREBOARD v1). One job = list of arms x one workload, run sequentially on the same GPU.
# env: ARMS="chunk2048 chunk4096 ..."  WL=a|b  RATES="4 8 12"  NREQ=1000  NSOLO=64  MODEL=30b|8b  TAG=...
#   arms: chunk<N> | mixed<N> | mixfix<N> (mixed + FA3 num_splits=1 patch for mixed batches) | pdprio
# Radix cache disabled for every arm (random-ids prompts would otherwise hit across rate points); each rate point uses
# its own seed (1000+i, identical across arms), solo uses seed 7, warmup seed 3.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
TAG="${TAG:-a0}"
OUT="$VP_DIR/${TAG}_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export DG_JIT_CACHE_DIR="$VP_DIR/dgcache"
case "${MODEL:-30b}" in
  8b) M=/work/$USER/models/Qwen3-8B-FP8 ;;
  *)  M=/work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8 ;;
esac
case "${WL:-a}" in
  a) IN=2048; OL=256 ;;
  b) IN=512; OL=512 ;;
esac
PORT=$((31000 + RANDOM % 2000))
echo "== node $(hostname) $(date -Is) port $PORT model $M wl=$WL in=$IN out=$OL arms=$ARMS rates=$RATES nreq=${NREQ:-1000}"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HW power brake / slowdown on idle GPU -> exit 3"; exit 3; fi
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > $OUT/pdmux.yaml
BASE="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.80 --context-length 4096 --max-running-requests 128 --disable-radix-cache"
bench() {  # bench <name> <seed> <nprompts> <rate|inf> [max-concurrency]
  local mc=""; [ -n "$5" ] && mc="--max-concurrency $5"
  timeout ${BTO:-900} $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
    --random-input-len $IN --random-output-len $OL --random-range-ratio 1.0 --num-prompts $3 --request-rate $4 $mc --seed $2 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$1.json --output-details > $OUT/$1.bench.log 2>&1
  echo "   $1 rc=$? $(date +%T) $(grep -E "Output token throughput|Median TTFT|Median TPOT|P99 ITL" $OUT/$1.bench.log | awk -F: '{gsub(/ /,"",$2); printf "%s=%s ", $1, $2}')"
}
for arm in $ARMS; do
  envp="X=1"; extra=""
  case $arm in
    chunk*)  extra="--chunked-prefill-size ${arm#chunk}" ;;
    mixed*)  extra="--chunked-prefill-size ${arm#mixed} --enable-mixed-chunk" ;;
    mixfix*) extra="--chunked-prefill-size ${arm#mixfix} --enable-mixed-chunk"; envp="PYTHONPATH=$VP_DIR/pd/fa3fix VP_FA3_MIXED_SPLITS=1" ;;
    pdprio)  extra="--chunked-prefill-size -1 --disable-overlap-schedule --enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
             envp="PYTHONPATH=$VP_DIR/pyhook7 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
  esac
  echo "== arm $arm $(date +%T) $(nvidia-smi --query-gpu=temperature.gpu,clocks_event_reasons.active --format=csv,noheader)"
  echo "   env: $envp  args: $BASE $extra" | sed "s#$HOME#~#g"
  env $envp timeout 1700 $PY -m sglang.launch_server $BASE $extra > $OUT/$arm.server.log 2>&1 &
  sp=$! ok=0
  for i in $(seq 1 200); do
    curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $sp 2>/dev/null || break; sleep 3
  done
  echo "   healthy=$ok after ~$((i*3)) s"
  if [ $ok = 1 ]; then
    curl -s -m 10 http://127.0.0.1:$PORT/get_server_info > $OUT/$arm.server_info.json
    bench $arm.warm 3 64 inf
    [ "${NSOLO:-64}" -gt 0 ] && bench $arm.solo 7 ${NSOLO:-64} inf 1
    j=0
    for r in $RATES; do
      bench $arm.r$r $((1000 + j)) ${NREQ:-1000} $r; j=$((j + 1))
    done
    curl -s -m 30 http://127.0.0.1:$PORT/generate -H "Content-Type: application/json" \
      -d '{"text":"List the first five prime numbers:","sampling_params":{"temperature":0,"max_new_tokens":24}}' | head -c 200 | sed 's/^/   gen: /'; echo
  fi
  kill $sp 2>/dev/null; sleep 5; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
  grep -hE "vp_pdmux|vp_fa3|Traceback|Error" $OUT/$arm.server.log | grep -v "error_" | cut -c1-250 | head -6 | sed 's/^/   log: /'
  # keep outputs small: generated texts are not needed for scoring
  $PY - "$OUT" "$arm" <<'EOF'
import json, glob, sys, os
for f in glob.glob(os.path.join(sys.argv[1], sys.argv[2] + ".*.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if "generated_texts" in d:
        d["generated_texts"] = [t[:64] for t in d["generated_texts"]]
        json.dump(d, open(f, "w"))
EOF
  sleep 3
done
kill $SMI 2>/dev/null
du -sh $OUT
echo "== done $(date -Is)"
