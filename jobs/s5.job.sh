#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:28:00
# vPower S5 (P0 + first controller): same-GPU PD in SGLang pdmux (Qwen3-4B bf16, default layout), prefill admission
# control through split_forward_token_budget (layers of prefill launched per decode iteration), pyhook2 controller.
#   base      : no pdmux (reference for "scaled native")
#   f65536    : pdmux default budget (P0: NVML power/clock/temp/reasons + decode-step log)
#   f8192/f2048: fixed smaller budgets (trade-off curve)
#   itl       : AIMD on decode-step p90 vs SLO
#   therm     : itl + cut on thermal / power-cap clock events
# Workload as S3: random-ids in 2048 / out 512, 320 prompts at 12 req/s; per-request ITLs saved (--output-details).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s5_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
M=$HOME/models/Qwen3-4B
PORT=$((31000 + RANDOM % 2000))
printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > $OUT/pdmux.yaml
echo "== node $(hostname) $(date -Is) port $PORT"
nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv,noheader
COMMON="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.60 --context-length 4096 --max-running-requests 128 --chunked-prefill-size -1 --disable-overlap-schedule"
arm() {  # arm <name> <env> <extra args>
  local name=$1 envp=$2 extra=$3
  echo "== arm $name $(date +%T) $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)C"
  env $envp VP_PDMUX_LOG=$OUT/$name.ctl.csv timeout 600 $PY -m sglang.launch_server $COMMON $extra > $OUT/$name.server.log 2>&1 &
  local sp=$! ok=0
  for i in $(seq 1 150); do
    curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $sp 2>/dev/null || break; sleep 3
  done
  echo "   healthy=$ok after ~$((i*3)) s"
  if [ $ok = 1 ]; then
    timeout 300 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
      --random-input-len 2048 --random-output-len 512 --random-range-ratio 1.0 --num-prompts 320 --request-rate 12 \
      --tokenizer $M --disable-tqdm --output-file $OUT/$name.json --output-details > $OUT/$name.bench.log 2>&1
    grep -E "Successful requests|Output token throughput|Median TTFT|P99 TTFT|Median ITL|P99 ITL" $OUT/$name.bench.log | sed 's/^/   /'
  fi
  kill $sp 2>/dev/null; sleep 5; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
  grep -hE "vp_pdmux|vp_ctl|Traceback|Error" $OUT/$name.server.log | grep -v "error_" | cut -c1-300 | head -6 | sed 's/^/   log: /'
  sleep 5
}
PD="--enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
H="PYTHONPATH=$VP_DIR/pyhook2 VP_PDMUX_FIX=1"
arm base      ""                                                   ""
arm f65536    "$H VP_PDMUX_CTL=fixed VP_PDMUX_BUDGET=65536"        "$PD"
arm f8192     "$H VP_PDMUX_CTL=fixed VP_PDMUX_BUDGET=8192"         "$PD"
arm f2048     "$H VP_PDMUX_CTL=fixed VP_PDMUX_BUDGET=2048"         "$PD"
arm itl       "$H VP_PDMUX_CTL=itl VP_PDMUX_SLO_MS=20"             "$PD"
arm therm     "$H VP_PDMUX_CTL=therm VP_PDMUX_SLO_MS=20"           "$PD"
echo "== done $(date -Is)"
