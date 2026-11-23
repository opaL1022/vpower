#!/bin/bash
# Sensor semantics: what do hwmon PPT and gpu_metrics fields react to? (CPU-only vs GPU-only), and how fast?
umask 077
cd ~/vpower/sim || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-7.11/lib
T=../vp_htenant
trap 'sudo -n /usr/local/sbin/vp-gpuclk reset >/dev/null 2>&1; kill $(jobs -p) 2>/dev/null' EXIT
python3 mon.py probe1.csv 0.02 & M=$!
mark(){ echo "$(date +%s.%N | cut -c1-14) $1" >> probe1.marks; }
: > probe1.marks
mark idle; sleep 6
mark cpu1; timeout 8 python3 -c "
while True: pass" ; mark rest; sleep 5
mark cpu32; for i in $(seq 32); do timeout 8 python3 -c "
while True: pass" & done; sleep 8.5; mark rest; sleep 6
mark gpu_ffma; timeout 30 $T --kind=ffma --secs=8 --tag=A; mark rest; sleep 6
mark gpu_triad; timeout 30 $T --kind=triad --secs=8 --tag=A; mark rest; sleep 6
mark gpu_gemm; timeout 30 $T --kind=gemm --secs=8 --tag=A; mark end; sleep 3
kill $M
