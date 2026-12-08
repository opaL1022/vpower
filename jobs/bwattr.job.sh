#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:22:00
#SBATCH --no-requeue
# Bandwidth attribution of BWA pacing + direct-control microbench (docs/bandwidth-attribution-and-direct-control.md; single GPU).
# Steps: health (0x88) -> build bwattr_k.so -> ncu bytes per unit (bwattr.py --mode ncu) -> main arm table -> nsys GPU-metrics cross-check.
# BA_SMOKE=1 (sbatch --export=ALL,BA_SMOKE=1): short subset. No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
SRC="$VP_DIR/bwattr/src"
SMOKE="${BA_SMOKE:-0}"
OUT="$VP_DIR/bwattr/ba${SMOKE}_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp" "$OUT/src"; chmod 700 "$OUT"
cp -p $SRC/bwattr.py $SRC/bwattr_k.cu $SRC/bwattr_nsys.py "$OUT/src/"; md5sum $OUT/src/* | sed 's/^/   /'
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export DG_JIT_CACHE_DIR="$VP_DIR/dgcache" SGLANG_MOE_CONFIG_DIR=$VP_DIR/moecfg_tuned
export BA_SMOKE=$SMOKE BA_LIB=$OUT/bwattr_k.so VP_GC_LIB=$VP_DIR/vp_gc.so BA_NCU_JSON=$OUT/ncu_units.json
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) smoke $SMOKE reasons $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS -> exit 3"; exit 3; fi
cd $OUT/src
nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC bwattr_k.cu -o $OUT/bwattr_k.so > $OUT/build.log 2>&1 || { tail -10 $OUT/build.log; exit 4; }
echo "== ncu $(date +%T)"
timeout 420 ncu --nvtx --nvtx-include "bw/" --cache-control none --print-units base \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_sector_hit_rate.pct,launch__grid_size,launch__block_size,launch__shared_mem_per_block_dynamic,launch__shared_mem_per_block_static,sm__warps_active.avg.pct_of_peak_sustained_active \
  --csv --page raw --log-file $OUT/ncu.csv $PY bwattr.py --mode ncu --out $OUT > $OUT/ncu.out 2>&1
echo "   rc=$? rows $(grep -c '"' $OUT/ncu.csv 2>/dev/null)"; tail -3 $OUT/ncu.out | cut -c1-300 | sed 's/^/   /'
$PY bwattr.py --mode ncuparse --csv $OUT/ncu.csv --out $OUT > $OUT/ncuparse.out 2>&1; echo "   parse rc=$?"; grep "^ncu " $OUT/ncuparse.out | sed 's/^/   /'
[ -f $OUT/ncu_units.json ] || { echo "no ncu_units.json -> exit 5"; tail -20 $OUT/ncuparse.out; exit 5; }
echo "== main $(date +%T)"
timeout $([ "$SMOKE" = 1 ] && echo 420 || echo 780) $PY bwattr.py --mode main --out $OUT > $OUT/main.log 2>&1
RC=$?; echo "   rc=$RC arms $(grep -c '"kind": "arm"' $OUT/ba_main.jsonl 2>/dev/null)"
grep -E "^STOP|unit |green context|byte twin|deep_gemm|rep [0-9]|budget|smoke:|Traceback|Error" $OUT/main.log | cut -c1-300 | sed 's/^/   /' | head -60
[ $RC -ne 0 ] && { tail -30 $OUT/main.log | cut -c1-300; exit 6; }
echo "== nsys xcheck $(date +%T)"
timeout 300 nsys profile -t nvtx --gpu-metrics-devices=cuda-visible --gpu-metrics-set=gh100-ct --gpu-metrics-frequency=10000 \
  -o $OUT/xcheck --force-overwrite true $PY bwattr.py --mode xcheck --out $OUT > $OUT/xcheck.log 2>&1
echo "   rc=$?"; tail -3 $OUT/xcheck.log | cut -c1-300 | sed 's/^/   /'
timeout 120 nsys export --type sqlite -o $OUT/xcheck.sqlite --force-overwrite true $OUT/xcheck.nsys-rep > $OUT/export.log 2>&1; echo "   export rc=$?"
python3 bwattr_nsys.py $OUT/xcheck.sqlite > $OUT/xcheck_metrics.md 2>&1; head -20 $OUT/xcheck_metrics.md | cut -c1-400
rm -f $OUT/xcheck.sqlite
echo "== done $(date -Is)"; du -sh $OUT
