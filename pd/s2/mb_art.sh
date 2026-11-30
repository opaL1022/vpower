#!/bin/bash
# mb_art.sh <outname> <bench-spec> [extra pdserver args] -- overlap microbench (pdserver --bench) on art. Env passes through
# (PD_DIAG_NOLOGITS, PD_BENCH_KV, PD_BENCH_THR).
umask 077
cd ~/vpower/pd || exit 1
export LD_LIBRARY_PATH=~/vpower/build/cuda/bin:/usr/local/cuda/lib64
out=$1; spec=$2; shift 2
M=~/vpower/models/qwen2.5-3b-instruct-q8_0.gguf
nvidia-smi -i ${GPUQ:-0} --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader > data/$out.clk
./pdserver -m $M --bench "$spec" "$@" > data/$out.txt 2> data/$out.err
echo "rc=$?" >> data/$out.txt
nvidia-smi -i ${GPUQ:-0} --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader >> data/$out.clk
