#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
# vPower M12: production decode attention (FlashInfer paged decode, sgl_kernel FA3) under the transparent vGPU shim,
# concentrated vs GPC-spread placement (same SM count), 2 shuffled rounds. Also checks PyTorch runs under the shim.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m12_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim3.so"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TORCH_EXTENSIONS_DIR=$R/cache/torch_extensions
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx" VP_PROBE_MS=100
echo "== node $(hostname) $(date -Is)"
echo "-- warmup (no shim; JIT compile if needed)"
for k in fi_decode fa3_decode; do timeout 600 $PY vp_pytenant.py --kind=$k --secs=1 --tag=W 2>&1 | grep -E "pytenant|TENANT|Error|error" | tail -3; done
declare -A G=( [g32_2g]=1,8,2,9 [g32_4h]=1,2,3,4 [g64_4g]=1,8,2,9,3,10,4,11 [g64_8h]=0,1,2,3,4,5,6,7 [full]=all )
for p in fi_decode:g32_2g_r0 fi_decode:full_r0 fi_decode:g64_8h_r0 fa3_decode:g32_2g_r0 fi_decode:g64_4g_r0 fi_decode:g32_4h_r0 fa3_decode:g64_4g_r0 fa3_decode:full_r0 fa3_decode:g64_8h_r0 fa3_decode:g32_4h_r0 fi_decode:full_r1 fa3_decode:g32_4h_r1 fa3_decode:g64_4g_r1 fa3_decode:full_r1 fi_decode:g64_4g_r1 fi_decode:g32_4h_r1 fa3_decode:g64_8h_r1 fa3_decode:g32_2g_r1 fi_decode:g32_2g_r1 fi_decode:g64_8h_r1; do
  k=${p%%:*}; c=${p#*:}; base=${c%_r*}; vg=${G[$base]}
  rm -f /dev/shm/vp_A
  if [ "$vg" = all ]; then E="VP_TENANT=A"; else E="VP_TENANT=A VP_GROUPS=$vg"; fi
  env $E LD_PRELOAD=$SHIM timeout 300 $PY vp_pytenant.py --kind=$k --secs=4 --tag=A > $OUT/${k}_$c.out 2>&1
  echo "-- ${k}_$c"; grep -h -E "TENANT|eff_TBps|sms_seen|Error|error|vGPU" $OUT/${k}_$c.out | tail -4
done
rm -f /dev/shm/vp_A
echo "== done $(date -Is)"
