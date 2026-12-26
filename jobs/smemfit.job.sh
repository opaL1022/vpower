#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
# smemfit: prefill fused_moe footprint vs decode co-residency (docs/smem-footprint-prereg.md). single GPU, billing 2.
# health -> build -> ncu (footprint, registers; gate: does a decode fused_moe block fit?) -> main arm table -> analysis. No set -e / -u (HPC rule).
umask 077
REPO="${REPO:-$HOME/vpower}"; VP_DIR="${VP_DIR:-$HOME/vp}"
VENV="${VENV:-/work/$USER/qwen-pd/envs/sglang-0.5.19-cu130}"; PY=$VENV/bin/python3
OUT="$VP_DIR/smemfit/${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp" "$OUT/src" "$VP_DIR/cache/dg" "$VP_DIR/cache/triton"; chmod 700 "$OUT"
cp -p $REPO/src/pd/smemfit.py $REPO/src/pd/smemfit_an.py $REPO/src/pd/bwattr_k.cu "$OUT/src/"; cp -p "$0" "$OUT/src/job.sh"; md5sum $OUT/src/* | sed 's/^/   /'
export PATH=$VENV/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp" HF_HUB_OFFLINE=1
export DG_JIT_CACHE_DIR="$VP_DIR/cache/dg" TRITON_CACHE_DIR="$VP_DIR/cache/triton" SGLANG_MOE_CONFIG_DIR=$REPO/results/moecfg_tuned
export SF_MODEL=$VP_DIR/smemfit/model30b BA_LIB=$OUT/bwattr_k.so SF_REPS=${SF_REPS:-3} SF_BUDGET_S=${SF_BUDGET_S:-540}
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) reasons $RS repo $(git -C $REPO rev-parse --short HEAD)"
nvidia-smi -i $G --query-gpu=name,uuid,vbios_version,driver_version,power.limit,power.draw,clocks.sm,temperature.gpu --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS -> exit 3"; exit 3; fi
cd $OUT/src || exit 1
nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC bwattr_k.cu -o $OUT/bwattr_k.so > $OUT/build.log 2>&1 || { tail -10 $OUT/build.log; exit 4; }
echo "== ncu $(date +%T)"
timeout 480 ncu --nvtx --nvtx-include "bw/" --cache-control none --print-units base \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,launch__grid_size,launch__block_size,launch__registers_per_thread,launch__shared_mem_per_block_dynamic,launch__shared_mem_per_block_static,sm__warps_active.avg.pct_of_peak_sustained_active \
  --csv --page raw --log-file $OUT/ncu.csv $PY smemfit.py --mode ncu --out $OUT > $OUT/ncu.out 2>&1
echo "   rc=$? rows $(grep -c '"' $OUT/ncu.csv 2>/dev/null)"; grep -E "^check|^decode|^STOP|Error|Traceback" $OUT/ncu.out | cut -c1-220 | sed 's/^/   /'; tail -2 $OUT/ncu.out | cut -c1-300
$PY smemfit.py --mode ncuparse --csv $OUT/ncu.csv --out $OUT > $OUT/ncuparse.out 2>&1; RC=$?
grep -E "fused_moe_kernel|^fit|^GATE|Error" $OUT/ncuparse.out | cut -c1-200 | sed 's/^/   /'
[ $RC -ne 0 ] && { echo "ncu gate rc=$RC (7 = no config leaves room for a decode fused_moe block) -> stop before main"; tail -3 $OUT/ncuparse.out; exit $RC; }
echo "== main $(date +%T)"
timeout 700 $PY smemfit.py --mode main --out $OUT > $OUT/main.log 2>&1; RC=$?
echo "   rc=$RC arms $(grep -c '"kind": "arm"' $OUT/sf_main.jsonl 2>/dev/null)"
grep -E "^STOP|^check|^decode|captured|power limit|rep [0-9]|budget|done|Traceback|Error" $OUT/main.log | cut -c1-240 | sed 's/^/   /' | head -60
[ $RC -ne 0 ] && { tail -30 $OUT/main.log | cut -c1-300; exit 6; }
echo "== analysis"; $PY smemfit_an.py $OUT 2>&1 | tee $OUT/an.txt
echo "== done $(date -Is)"; rm -rf $OUT/tmp; du -sh $OUT
