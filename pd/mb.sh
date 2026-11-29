#!/bin/bash
# mb.sh <outname> <bench-spec> [extra pdserver args] -- overlap microbench (pdserver --bench), auto clock, HWQ=16.
umask 077
cd ~/vpower/pd || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-7.11/lib GPU_MAX_HW_QUEUES=${HWQ:-16}
CLK=/usr/local/sbin/vp-gpuclk
sudo -n $CLK reset > /dev/null 2>&1
trap 'sudo -n $CLK reset > /dev/null 2>&1' EXIT
trap 'sudo -n $CLK reset > /dev/null 2>&1; exit 130' INT TERM
out=$1; spec=$2; shift 2
M=~/models/qwen2.5-3b-gguf/qwen2.5-3b-instruct-q8_0.gguf
./pdserver -m $M --bench "$spec" "$@" > data/$out.txt 2> data/$out.err
echo "rc=$?" >> data/$out.txt
