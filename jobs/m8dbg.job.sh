#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:05:00
# vPower M8dbg: backtrace of the segfault in the transparent-vGPU redirect path (debug shim, gdb batch).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) $(date -Is)"
rm -f /dev/shm/vp_A
timeout 120 gdb -q -batch -ex "set pagination off" -ex "set environment VP_TENANT=A" -ex "set environment VP_GROUPS=1,8,2,9" \
  -ex "set environment LD_PRELOAD=$VP_DIR/vp_shim_dbg.so" -ex run -ex "bt 20" -ex "info registers rip" \
  --args ./vp_tenant --groups=native --kind=ffma --secs=2 --tag=A 2>&1 | grep -vE "^\[(New|Thread)|^warning" | tail -40
rm -f /dev/shm/vp_A
echo "== done"
