#!/bin/bash
# hang_diag.sh <pid> <out prefix>: GPU-side evidence for a TP2 scheduler hang (P2 design section 23). Called by tp2_probe's
# watchdog (VP_TP2_HANG_DIAG) from inside the hung process; every step has its own timeout (total < 230 s).
# No set -e / -u (HPC rule).
umask 077
pid=$1; out=$2
R=$(ls -d $HOME/q?ub/root 2>/dev/null); SPY=$R/venv/sglang/bin/py-spy
{ date -Is; echo "ptrace_scope $(cat /proc/sys/kernel/yama/ptrace_scope 2>/dev/null)"
  nvidia-smi --query-gpu=index,utilization.gpu,clocks.sm,power.draw,clocks_event_reasons.active --format=csv
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv; } > $out.smi.txt 2>&1
timeout 40 $SPY dump --native --pid $pid > $out.pyspy.txt 2>&1
# v2 (P2 section 29): native backtraces of EVERY thread (NCCL proxy / driver-internal threads included; py-spy only sees
# Python threads) -> who holds the driver lock and what the non-Python threads wait on.
timeout 60 /usr/bin/gdb -p $pid -batch -ex "set pagination off" -ex "info threads" -ex "thread apply all bt 40" -ex "detach" > $out.gdbbt.txt 2>&1
echo "rc=$? $(date -Is)" >> $out.gdbbt.txt
timeout 120 /usr/local/cuda/bin/cuda-gdb -p $pid -batch -ex "info cuda devices" -ex "info cuda kernels" -ex "info cuda sms" -ex "detach" > $out.cudagdb.txt 2>&1
echo "rc=$? $(date -Is)" >> $out.cudagdb.txt
