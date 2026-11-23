#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=25a-hgpn010
#SBATCH --time=00:30:00
# vPower S7: GPC placement of the decode partition in real serving with a decode-heavy MoE model
# (Qwen3-30B-A3B-Instruct-2507-FP8, 128 experts top-8: decode reads most expert weights every step).
# pdmux default / spread (decode = half of every GPC) / conc (decode = 4 whole GPCs), 2 shuffled rounds.
# Workload: random-ids in 512 / out 512, 320 prompts at 10 req/s (decode-dominated). NVML + decode-step log (fixed budget)
# + decode-step breakdown (pyhook3: decode GPU span via CUDA events, CPU time in run_batch, prefill CPU launch time).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s7_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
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
  env $envp VP_PDMUX_LOG=$OUT/$name.ctl.csv timeout 900 $PY -m sglang.launch_server $COMMON $extra > $OUT/$name.server.log 2>&1 &
  local sp=$! ok=0
  for i in $(seq 1 200); do
    curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $sp 2>/dev/null || break; sleep 3
  done
  echo "   healthy=$ok after ~$((i*3)) s"
  if [ $ok = 1 ]; then
    timeout 300 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
      --random-input-len 512 --random-output-len 512 --random-range-ratio 1.0 --num-prompts 320 --request-rate 10 \
      --tokenizer $M --disable-tqdm --output-file $OUT/$name.json --output-details > $OUT/$name.bench.log 2>&1
    grep -E "Successful requests|Output token throughput|Median TTFT|P99 TTFT|Median ITL|P99 ITL" $OUT/$name.bench.log | sed 's/^/   /'
  fi
  kill $sp 2>/dev/null; sleep 5; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
  grep -hE "vp_pdmux|vp_ctl|Traceback|Error" $OUT/$name.server.log | grep -v "error_" | cut -c1-300 | head -6 | sed 's/^/   log: /'
  sleep 5
}
PD="--enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
H="PYTHONPATH=$VP_DIR/pyhook3 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_SMIDS=1"
arm base "" ""
for p in conc_r0 default_r0 spread_r0; do
  case ${p%_r*} in
    default) arm $p "$H" "$PD" ;;
    spread)  arm $p "$H VP_PDMUX_LAYOUT=spread" "$PD" ;;
    conc)    arm $p "$H VP_PDMUX_LAYOUT=conc" "$PD" ;;
  esac
done
echo "== done $(date -Is)"
