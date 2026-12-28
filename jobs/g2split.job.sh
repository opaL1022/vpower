#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:15:00
#SBATCH --no-requeue
# g2split: which op in the decode G2 segment waits, and the smemfit verdict without harness copies (docs/g2-split-prereg.md). single GPU, billing 2.
# health -> build -> main arm table -> analysis -> short nsys trace (not gating). No set -e / -u (HPC rule).
umask 077
REPO="${REPO:-$HOME/vpower}"; VP_DIR="${VP_DIR:-$HOME/vp}"
VENV="${VENV:-/work/$USER/qwen-pd/envs/sglang-0.5.19-cu130}"; PY=$VENV/bin/python3
OUT="$VP_DIR/g2split/${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp" "$OUT/src" "$VP_DIR/cache/dg" "$VP_DIR/cache/triton"; chmod 700 "$OUT"
cp -p $REPO/src/pd/g2split.py $REPO/src/pd/g2split_an.py $REPO/src/pd/bwattr_k.cu $REPO/docs/g2-split-prereg.md "$OUT/src/"; cp -p "$0" "$OUT/src/job.sh"
( cd $OUT/src && md5sum * | sed 's/^/   /' )
export PATH=$VENV/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp" HF_HUB_OFFLINE=1
export DG_JIT_CACHE_DIR="$VP_DIR/cache/dg" TRITON_CACHE_DIR="$VP_DIR/cache/triton" SGLANG_MOE_CONFIG_DIR=$REPO/results/moecfg_tuned
export SF_MODEL=$VP_DIR/smemfit/model30b BA_LIB=$OUT/bwattr_k.so SF_REPS=${SF_REPS:-4} SF_BUDGET_S=${SF_BUDGET_S:-480}
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) reasons $RS repo $(git -C $REPO rev-parse --short HEAD) dirty $(git -C $REPO status --porcelain | wc -l)"
nvidia-smi -i $G --query-gpu=name,driver_version,power.limit,power.draw,clocks.sm,temperature.gpu --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS -> exit 3"; exit 3; fi
cd $OUT/src || exit 1
nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC bwattr_k.cu -o $OUT/bwattr_k.so > $OUT/build.log 2>&1 || { tail -10 $OUT/build.log; exit 4; }
echo "== main $(date +%T)"
timeout 620 $PY g2split.py --mode main --out $OUT > $OUT/main.log 2>&1; RC=$?
echo "   rc=$RC arms $(grep -c '"kind": "arm"' $OUT/g2_main.jsonl 2>/dev/null)"
grep -E "^STOP|^check|^decode|captured|power limit|rep [0-9]|budget|done|Traceback|Error" $OUT/main.log | cut -c1-240 | sed 's/^/   /' | head -40
[ $RC -ne 0 ] && { tail -30 $OUT/main.log | cut -c1-300; exit 6; }
echo "== analysis"; $PY g2split_an.py $OUT 2>&1 | tee $OUT/an.txt
echo "== nsys $(date +%T)"
timeout 150 nsys profile -t cuda,nvtx --cuda-graph-trace=node -o $OUT/trace --force-overwrite true $PY g2split.py --mode nsys --out $OUT > $OUT/nsys.log 2>&1; echo "   nsys rc=$?"; tail -6 $OUT/nsys.log | cut -c1-200
timeout 90 nsys export --type sqlite -o $OUT/trace.sqlite --force-overwrite true $OUT/trace.nsys-rep > $OUT/export.log 2>&1; echo "   export rc=$?"
echo "== done $(date -Is)"; rm -rf $OUT/tmp; du -sh $OUT
