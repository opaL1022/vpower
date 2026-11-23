#!/bin/bash
# vPower co-location on the mini APU: does CU partitioning (HSA_CU_MASK) isolate power / clock / bandwidth?
# Victim A on CUs 0-19, aggressor B on CUs 20-39 (each its own process). Logs GPU power / sclk / temp every 100 ms.
umask 077
cd ~/vpower || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-7.11/lib
T=./vp_htenant
H=$(ls -d /sys/class/drm/card1/device/hwmon/hwmon*)
OUT=~/vpower/coloc; mkdir -p $OUT
sudo -n /usr/local/sbin/vp-gpuclk reset > /dev/null 2>&1
mon() { while true; do echo "$(date +%s.%N | cut -c1-14),$(( $(cat $H/power1_average) / 1000000 )),$(( $(cat $H/freq1_input) / 1000000 )),$(( $(cat $H/temp1_input) / 1000 ))"; sleep 0.1; done > $1; }
stat() { awk -F, '{p+=$2; f+=$3; if($4>t)t=$4; n++} END{printf "GPU %.0f W, sclk %.0f MHz, max %d C", p/n, f/n, t}' $1; }
run() {  # run <name> <A kind> <B kind or none> [mask A] [mask B]
  local name=$1 ak=$2 bk=$3 ma=${4:-0:0-19} mb=${5:-0:20-39}
  mon $OUT/$name.mon & local mp=$!
  if [ "$bk" != none ]; then HSA_CU_MASK=$mb timeout 60 $T --kind=$bk --secs=14 --tag=B > $OUT/$name.B 2>&1 & local bp=$!; sleep 1; fi
  HSA_CU_MASK=$ma timeout 60 $T --kind=$ak --secs=12 --tag=A > $OUT/$name.A 2>&1
  [ "$bk" != none ] && wait $bp
  kill $mp; wait $mp 2>/dev/null
  echo "$name | $(cut -d, -f2,3,6,8 $OUT/$name.A) | $( [ $bk != none ] && cut -d, -f2,3,6,8 $OUT/$name.B) | $(stat $OUT/$name.mon)"
  sleep 3
}
for r in 1 2; do
  echo "#### round $r"
  for a in ffma triad; do
    run ${a}_solo_r$r     $a none
    run ${a}_gemm_r$r     $a gemm
    run ${a}_triad_r$r    $a triad
    run ${a}_ffma_r$r     $a ffma
  done
  run gemm_solo_r$r gemm none 0:20-39
done
echo "== done $(date)"
