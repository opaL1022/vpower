#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=25a-hgpn010
#SBATCH --time=00:28:00
# vPower S8: decoupled pdmux loop (pyhook7 VP_PDMUX_ASYNC=1: whole prefill launched from a worker thread) vs
# SGLang's lockstep loop, Qwen3-30B-A3B FP8, same workload as S7 (in 512 / out 512, 320 req @10/s). ABBA.
# py-spy samples the scheduler process for 15 s in the r0 arms (where does the 68 ms prefill call go?).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s12_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
M=/work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8
PORT=$((31000 + RANDOM % 2000))
printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > $OUT/pdmux.yaml
echo "== node $(hostname) $(date -Is) port $PORT"
nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv,noheader
COMMON="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.80 --context-length 4096 --max-running-requests 128 --chunked-prefill-size -1 --disable-overlap-schedule"
arm() {  # arm <name> <env> <extra args>
  local name=$1 envp=$2 extra=$3
  echo "== arm $name $(date +%T) $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)C"
  env $envp VP_PDMUX_LOG=$OUT/$name.ctl.csv VP_PDMUX_STEPLOG=$OUT/$name.steps.csv timeout 900 $PY -m sglang.launch_server ${CM:-$COMMON} $extra > $OUT/$name.server.log 2>&1 &
  local sp=$! ok=0
  for i in $(seq 1 200); do
    curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $sp 2>/dev/null || break; sleep 3
  done
  echo "   healthy=$ok after ~$((i*3)) s"
  if [ $ok = 1 ]; then
    if [ "${SPY:-0}" = 1 ]; then
      ( sleep 25; sp2=$(pgrep -u $USER -f "sglang::scheduler" | head -1); echo "   py-spy pid=$sp2"
        timeout 40 $R/venv/sglang/bin/py-spy record -d 15 -r 100 -p $sp2 -f raw -o $OUT/$name.pyspy.txt --nonblocking > $OUT/$name.pyspy.log 2>&1 ) &
    fi
    timeout 300 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
      --random-input-len 2048 --random-output-len 256 --random-range-ratio 1.0 --num-prompts 320 --request-rate ${RATE:-10} \
      --tokenizer $M --disable-tqdm --output-file $OUT/$name.json --output-details > $OUT/$name.bench.log 2>&1
    curl -s -m 30 http://127.0.0.1:$PORT/generate -H "Content-Type: application/json" \
      -d '{"text":"List the first five prime numbers:","sampling_params":{"temperature":0,"max_new_tokens":24}}' | head -c 300 | sed 's/^/   gen: /'; echo
    grep -E "Successful requests|Output token throughput|Median TTFT|P99 TTFT|Median ITL|P99 ITL" $OUT/$name.bench.log | sed 's/^/   /'
  fi
  kill $sp 2>/dev/null; sleep 5; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
  grep -hE "vp_pdmux|vp_ctl|Traceback|Error" $OUT/$name.server.log | grep -v "error_" | cut -c1-300 | head -6 | sed 's/^/   log: /'
  sleep 5
}
PD="--enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
H="PYTHONPATH=$VP_DIR/pyhook7 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_SMIDS=1"
CB="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.80 --context-length 4096 --max-running-requests 128"
A="$H VP_PDMUX_ASYNC=1"
RATE=20 CM="$CB --chunked-prefill-size 4096" arm chunk4k "PYTHONPATH=$VP_DIR/pyhook7" ""
RATE=20 arm pd_spread "$A VP_PDMUX_LAYOUT=spread" "$PD"
RATE=20 arm pd_prio   "$A VP_PDMUX_PRIO=1" "$PD"
RATE=20 CM="$CB --chunked-prefill-size 8192" arm chunk8k "PYTHONPATH=$VP_DIR/pyhook7" ""
echo "== done $(date -Is)"
