#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
# vPower M11: (1) temperature target settings + per-GPC GEMV bandwidth reproduction on another node;
# (2) decode-like kernels (own decode attention, small-batch MoE grouped GEMM) concentrated vs GPC-spread;
# (3) same-GPU PD microbench: decode step (attn+MoE) on 64 SMs, prefill GEMM on 68 SMs,
#     GPC-spread (decode = half of every GPC) vs concentrated (decode = 4 whole GPCs), solo and co-located.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m11_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim3.so"; TEN="$VP_DIR/vp_tenant3"; CTL="$VP_DIR/vp_ctl3"
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx" VP_PROBE_MS=100
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
echo "== node $(hostname) pci $PCI $(date -Is)"
nvidia-smi -q -d TEMPERATURE,PERFORMANCE | grep -E "Temp|Target|Slowdown|Shutdown|Max Operating|Thermal|Power Cap|Clocks Event" | sed 's/^ *//'
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
phase() {
  local name=$1 secs=$2; shift 2
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  $CTL --tenants=A,B --secs=$((secs + 3)) --period_ms=10 --pci=$PCI --out=$OUT/$name.csv --policy=none > $OUT/$name.ctl 2>&1 &
  sleep 0.5
  for spec in "$@"; do
    IFS=: read t vg k <<< "$spec"
    if [ "$vg" = all ]; then E="VP_TENANT=$t"; else E="VP_TENANT=$t VP_GROUPS=$vg"; fi
    env $E LD_PRELOAD=$SHIM timeout 90 $TEN --groups=native --kind=$k --secs=$secs --tag=$t > $OUT/$name.$t.out 2>&1 &
  done
  wait
  echo "-- $name"; grep -h -E "TENANT|error|rror" $OUT/$name.*.out
}
declare -A G=( [g32_2g]=1,8,2,9 [g32_4h]=1,2,3,4 [g64_4g]=1,8,2,9,3,10,4,11 [g64_8h]=0,1,2,3,4,5,6,7 [full]=all )
D_sp=0,1,2,3,4,5,6,7; P_sp=8,9,10,11,12,13,14,15; D_cc=1,8,2,9,3,10,4,11; P_cc=0,15,5,12,6,13,7,14
for p in PD:soloP_sp_r0 K_moe:g32_4h_r0 K_moe:g32_2g_r0 K_attn:g64_8h_r0 K_moe:g64_4g_r0 BW_gemv32:g64_4g_r0 BW_gemv32:g64_8h_r0 K_attn:g32_4h_r0 K_attn:g64_4g_r0 BW_gemv32:full_r0 K_moe:g64_8h_r0 BW_gemv32:g32_2g_r0 PD:soloD_cc_r0 K_attn:g32_2g_r0 PD:soloD_sp_r0 PD:soloP_cc_r0 BW_gemv32:g32_4h_r0 PD:co_sp_r0 PD:co_cc_r0 K_attn:g64_8h_r1 K_moe:g64_8h_r1 K_moe:g32_4h_r1 PD:soloP_sp_r1 BW_gemv32:g64_8h_r1 BW_gemv32:full_r1 PD:soloD_cc_r1 PD:soloP_cc_r1 BW_gemv32:g64_4g_r1 K_attn:g64_4g_r1 PD:soloD_sp_r1 PD:co_cc_r1 K_moe:g32_2g_r1 BW_gemv32:g32_2g_r1 K_moe:g64_4g_r1 PD:co_sp_r1 BW_gemv32:g32_4h_r1 K_attn:g32_4h_r1 K_attn:g32_2g_r1; do
  head=${p%%:*}; c=${p#*:}; base=${c%_r*}
  case $head in
    BW_gemv32) phase ${head}_$c 4 A:${G[$base]}:gemv32 ;;
    K_attn|K_moe) phase ${head}_$c 4 A:${G[$base]}:${head#K_} ;;
    PD) case $base in
          soloD_sp) phase PD_$c 4 A:$D_sp:decstep ;;
          soloD_cc) phase PD_$c 4 A:$D_cc:decstep ;;
          soloP_sp) phase PD_$c 4 B:$P_sp:gemm ;;
          soloP_cc) phase PD_$c 4 B:$P_cc:gemm ;;
          co_sp)    phase PD_$c 4 A:$D_sp:decstep B:$P_sp:gemm ;;
          co_cc)    phase PD_$c 4 A:$D_cc:decstep B:$P_cc:gemm ;;
        esac ;;
  esac
done
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
