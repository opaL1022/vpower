#!/bin/bash
# job.sh <cmd...> -- Slurm wrapper (art): log job id / node / GPU UUID / clocks+throttle at start and end, refuse to measure
# when the GPU starts with a HW slowdown / thermal / power-brake throttle bit, pick a free port, then run <cmd...>.
umask 077
PD=~/vpower/pd; DATA=$PD/data; JL=$DATA/jobs.log
cd $PD || exit 1
# nvidia-smi index of the allocated GPU: inside the allocation only that GPU is visible
export GPUQ=0
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
NG=$(nvidia-smi -L | wc -l)
Q="index,uuid,pci.bus_id,name,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active"
echo "$(date -Is) job $SLURM_JOB_ID START node $(hostname) visible_gpus $NG CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES uuid $UUID cmd: $*" >> $JL
nvidia-smi --query-gpu=$Q --format=csv,noheader >> $JL
thr=$(nvidia-smi --query-gpu=clocks_throttle_reasons.active --format=csv,noheader | head -1)
# bad bits: 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal, 0x80 HW power brake
if [ $(( thr & 0xE8 )) -ne 0 ]; then echo "$(date -Is) job $SLURM_JOB_ID ABORT throttle $thr" >> $JL; exit 2; fi
# free port
for p in $(seq 18931 18999); do ss -ltn | grep -q ":$p " || { export PORT=$p; break; }; done
echo "$(date -Is) job $SLURM_JOB_ID port $PORT" >> $JL
"$@"
rc=$?
echo "$(date -Is) job $SLURM_JOB_ID END rc=$rc" >> $JL
nvidia-smi --query-gpu=$Q --format=csv,noheader >> $JL
exit $rc
