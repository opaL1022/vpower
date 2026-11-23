#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:15:00
# vPower S22: two symmetric, CPU-light tenants (vp_tenant6 gemm 8192^3 with an idle gap after each iteration, so each is
# ~50 % busy and reports per-iteration latency), MPS 50/50, both under shim13 with the GPU-side actuator. Semantics:
# none / static / shares / priority (low = B), plus each alone and each alone under its static share.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) $(date -Is)"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE, abort"; exit 3; fi
OUT="$VP_DIR/s22_$SLURM_JOB_ID"; mkdir -p "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
T="$VP_DIR/vp_tenant6"
SH="LD_PRELOAD=$VP_DIR/vp_shim13.so VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_PROBE_MS=1000000000"
GAP=${GAP:-2500}
run() {  # run <name> <tenants: A|B|A,B> <policy>
  local name=$1 ten=$2 pol=$3 pids=""
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  for t in ${ten//,/ }; do
    env CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 $SH VP_TENANT=$t timeout 90 "$T" --groups=native --kind=gemm --gap_us=$GAP --secs=40 --tag=$t > $OUT/$name.$t.out 2>&1 &
    pids="$pids $!"
  done
  sleep 1
  timeout 70 $PY $VP_DIR/vp_power10.py --tenants $ten --policy $pol --shares A=275,B=275 --target_w 650 --low B --log $OUT/$name.ctl.csv --secs 45 > $OUT/$name.ctl.log 2>&1 & local cp=$!
  nvidia-smi --query-gpu=power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader -lms 200 > $OUT/$name.nvml 2>&1 & local nv=$!
  wait $pids; kill $cp $nv 2>/dev/null; wait $cp 2>/dev/null
  echo "-- $name ($ten, $pol)"
  grep -h "^TENANT" $OUT/$name.*.out | awk -F, '{printf "   %s: p50 %.3f ms  p99 %.3f ms  %.1f it/s\n", $2, $7, $8, $9}'
  awk -F', ' '{gsub(/ W/,"",$1); gsub(/ MHz/,"",$2); p+=$1; c+=$2; k++; if($3!="0x0000000000000000"&&$3!="0x0000000000000001") t++} END{if(k) printf "   GPU %.0f W, %.0f MHz, limited %.0f%%\n", p/k, c/k, 100*t/k}' $OUT/$name.nvml
  $PY - $OUT/$name.ctl.csv <<'PY' 2>/dev/null
import csv, sys
r = [x for x in csv.DictReader(open(sys.argv[1])) if x["phase"] == "ctl"]
if r:
    cols = [k for k in r[0] if k.startswith(("dyn_", "vf_"))]
    print("   " + "  ".join("%s=%.0f" % (k, sum(float(x[k]) for x in r) / len(r)) for k in cols))
PY
  sleep 3
}
run aloneA        A    none
run aloneB        B    none
run aloneA_static A    static
run aloneB_static B    static
run both_none     A,B  none
run both_static   A,B  static
run both_shares   A,B  shares
run both_priority A,B  priority
run both_none2    A,B  none
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
