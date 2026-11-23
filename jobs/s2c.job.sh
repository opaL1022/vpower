#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:28:00
# vPower S2c (pdmux fix: mixin attrs fall back to self.ps): same-GPU PD inside SGLang (PD-multiplexing, green contexts), Qwen3-4B bf16. When prefill and decode
# overlap, pdmux uses one division (prefill 68 / decode 64 SMs). Arms differ only in WHICH SMs:
#   base   : no pdmux (same flags: no chunked prefill, no overlap schedule)
#   default: pdmux, sgl_kernel spatial streams by SM count
#   spread : pdmux, decode = half of every GPC (sitecustomize hook -> vp_gc.so)
#   conc   : pdmux, decode = 4 whole GPCs
# Workload: random-ids, in 2048 / out 256, 400 prompts at 16 req/s. Each arm also prints the SM ids of its streams.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s2c_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export VP_GC_LIB="$VP_DIR/vp_gc.so"
M=$HOME/models/Qwen3-4B
PORT=$((31000 + RANDOM % 2000))
printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > $OUT/pdmux.yaml
echo "== node $(hostname) $(date -Is) port $PORT"
COMMON="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.60 --context-length 4096 --max-running-requests 128 --chunked-prefill-size -1 --disable-overlap-schedule"
arm() {  # arm <name> <env> <extra args>
  local name=$1 envp=$2 extra=$3
  echo "== arm $name"
  env $envp timeout 1000 $PY -m sglang.launch_server $COMMON $extra > $OUT/$name.server.log 2>&1 &
  local sp=$! ok=0
  for i in $(seq 1 150); do
    curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $sp 2>/dev/null || break; sleep 3
  done
  echo "   healthy=$ok after ~$((i*3)) s"
  if [ $ok = 1 ]; then
    timeout 400 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
      --random-input-len 2048 --random-output-len 256 --random-range-ratio 1.0 --num-prompts 400 --request-rate 16 \
      --tokenizer $M --disable-tqdm > $OUT/$name.bench.log 2>&1
    grep -E "Successful requests|Output token throughput|Median TTFT|P99 TTFT|Median ITL|P99 ITL|Median E2E" $OUT/$name.bench.log | sed 's/^/   /'
  fi
  kill $sp 2>/dev/null; sleep 5; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
  grep -hE "vp_pdmux|Traceback|Error" $OUT/$name.server.log | grep -v "error_" | cut -c1-300 | head -6 | sed 's/^/   log: /'
  grep -c "Adjusting stream groups" $OUT/$name.server.log | sed 's/^/   stream-group switches: /'
  sleep 5
}
# base arm already measured in S2 (job 639945)
arm default "PYTHONPATH=$VP_DIR/pyhook VP_PDMUX_FIX=1 VP_PDMUX_SMIDS=1" "--enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
arm spread  "PYTHONPATH=$VP_DIR/pyhook VP_PDMUX_FIX=1 VP_PDMUX_SMIDS=1 VP_PDMUX_LAYOUT=spread" "--enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
arm conc    "PYTHONPATH=$VP_DIR/pyhook VP_PDMUX_FIX=1 VP_PDMUX_SMIDS=1 VP_PDMUX_LAYOUT=conc" "--enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
echo "== done $(date -Is)"
