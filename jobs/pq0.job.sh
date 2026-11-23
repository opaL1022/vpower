#!/bin/bash
#SBATCH --partition=8gpus
# 2026-11-23: dev QOS now MinTRES gres/gpu=16 (QOSMinGRES); 8gpus partition (p_8gpus: 1-8 GPU, same nodes, billing=cpu) used instead.
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn010
#SBATCH --time=00:28:00
#SBATCH --no-requeue
# PD gates smoke: health check, ncu counter permission, pdm.py smoke (small M1/M2/M3), M4 ncu smoke.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
TAG="${TAG:-pq0}"
OUT="$VP_DIR/${TAG}_${SLURM_JOB_ID}${SUBID:-}"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export DG_JIT_CACHE_DIR="$VP_DIR/dgcache"
M=/work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8
echo "== node $(hostname) $(date -Is)"
RS=$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
echo "   idle reasons=$RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HW power brake / slowdown on idle GPU -> exit 3"; exit 3; fi
grep -i Profiling /proc/driver/nvidia/params
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
DEF_ARGS="--vp-bs 16,64 --vp-n 0,64,512 --vp-ctx 1024 --vp-reps 2 --vp-m2 64,4096,512 --vp-cmax 4096 --vp-p 0,512;4096,512"
SA="--model-path $M --mem-fraction-static 0.85 --context-length ${CTXLEN:-8192} --max-running-requests 512 ${PGFLAG---disable-prefill-cuda-graph} --batch-size ${GBS:-64} --log-level warning"
if [ "${DO_NCU_PERM:-1}" = 1 ]; then
  echo "== ncu permission check $(date +%T)"
  timeout 180 ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum -c 2 $PY -c "import torch; a=torch.randn(4096,4096,device='cuda'); b=a@a; torch.cuda.synchronize(); print('mm ok')" > $OUT/ncu_perm.txt 2>&1
  tail -15 $OUT/ncu_perm.txt | sed 's/^/   ncu: /'
fi
if [ "${DO_PDM:-1}" = 1 ]; then
  echo "== pdm ${PDM_MODE:-smoke} $(date +%T)"
  timeout ${PDM_TO:-900} ${NCUWRAP} $PY ${PDM_PY:-$VP_DIR/pd/pdm.py} $SA --vp-mode ${PDM_MODE:-smoke} --vp-out $OUT ${PDM_ARGS:-$DEF_ARGS} > $OUT/pdm.stdout 2>&1
  echo "   rc=$?"; grep -E "model loaded|corpus|contexts|correctness|warmup|round|done|Error|error|Traceback" $OUT/pdm.stdout | cut -c1-300 | head -30 | sed 's/^/   /'
fi
if [ "${DO_M4:-1}" = 1 ]; then
  echo "== m4 ncu $(date +%T)"
  timeout ${M4_TO:-600} ncu --nvtx --nvtx-include "vpm4/" --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
     ${NCU_EXTRA:--c 40} --csv --page raw --print-nvtx-rename none --log-file $OUT/ncu.log \
     $PY $VP_DIR/pd/pdm.py $SA --disable-cuda-graph --vp-mode m4 --vp-out $OUT/m4 --vp-bs 1 --vp-ctx 64 --vp-m4n ${M4N:-2048} > $OUT/ncu.csv 2> $OUT/ncu.stderr
  echo "   rc=$?"; wc -l $OUT/ncu.csv; tail -5 $OUT/ncu.log | sed 's/^/   ncu: /'; tail -3 $OUT/ncu.stderr | cut -c1-300 | sed 's/^/   err: /'
fi
kill $SMI 2>/dev/null
echo "== done $(date -Is)"
