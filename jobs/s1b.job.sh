#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
# vPower S1b: shim4 (no redirect during stream capture; whole-graph redirect at cuGraphLaunch). First a graph
# confinement test (smid kernel captured into a CUDA graph), then SGLang Qwen3-4B arms: native graph/nograph, vGPU graph/nograph.
# Each arm: launch, wait healthy, bench_serving random-ids (200 prompts, in 1024 / out 128, rate inf), shut down.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s1b_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim4.so"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export TMPDIR="$OUT/tmp"; mkdir -p "$TMPDIR"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx" VP_PROBE_MS=100
M=$HOME/models/Qwen3-4B
PORT=$((31000 + RANDOM % 2000))
echo "== node $(hostname) $(date -Is) port $PORT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

arm() {  # arm <name> <env prefix> <extra server args>
  local name=$1 envp=$2 extra=$3
  rm -f /dev/shm/vp_S
  echo "== arm $name"
  env $envp timeout 900 $PY -m sglang.launch_server --model-path $M --host 127.0.0.1 --port $PORT \
      --mem-fraction-static 0.40 --context-length 4096 --max-running-requests 128 $extra > $OUT/$name.server.log 2>&1 &
  local sp=$!
  local ok=0
  for i in $(seq 1 120); do
    if curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $sp 2>/dev/null; then break; fi
    sleep 3
  done
  echo "   healthy=$ok after ~$((i*3)) s"
  if [ $ok = 1 ]; then
    timeout 300 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
        --random-input-len 1024 --random-output-len 128 --random-range-ratio 1.0 --num-prompts 200 --request-rate inf \
        --tokenizer $M --disable-tqdm > $OUT/$name.bench.log 2>&1
    grep -E "Successful requests|Output token throughput|Median TTFT|Median ITL|P99 ITL|Median E2E" $OUT/$name.bench.log | sed 's/^/   /'
  fi
  kill $sp 2>/dev/null; sleep 5; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
  grep -hE "vGPU|Error|error|Traceback" $OUT/$name.server.log | grep -v "error_" | head -5 | sed 's/^/   log: /'
  grep -E "^\[vp_shim\] tenant=" $OUT/$name.server.log | tail -2 | sed 's/^/   /'
  sleep 5
}
echo "== graph confinement test"
./vp_tenant5 --groups=native --kind=graphsmid --secs=1 --tag=G 2>&1 | grep -E "SMIDS|TENANT" | sed -E 's/list=([0-9;]{0,60})[0-9;]*/list=\1.../'
env VP_TENANT=G VP_GROUPS=1,8,2,9 LD_PRELOAD=$SHIM ./vp_tenant5 --groups=native --kind=graphsmid --secs=1 --tag=G 2>&1 | grep -E "SMIDS|TENANT|vGPU|rror" | sed -E 's/list=([0-9;]{0,60})[0-9;]*/list=\1.../'
rm -f /dev/shm/vp_G
arm native_graph "X=1" ""
arm native_nograph "X=1" "--disable-cuda-graph"
arm vgpu_graph "VP_TENANT=S VP_GROUPS=0,1,2,3,4,5,6,7 LD_PRELOAD=$SHIM" ""
arm vgpu_nograph "VP_TENANT=S VP_GROUPS=0,1,2,3,4,5,6,7 LD_PRELOAD=$SHIM" "--disable-cuda-graph"
rm -f /dev/shm/vp_S
echo "== done $(date -Is)"
