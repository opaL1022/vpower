#!/bin/bash
# vPower fidelity sweep on mini: real locked clock vs virtual DVFS (vp_hshim6, runtime sensitivity learned with
# calibration windows during warm-up only, then frozen) for two models and three target clocks.
umask 077
cd ~/vpower || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-7.11/lib GGML_CUDA_DISABLE_GRAPHS=1
S=~/llama.cpp/build-rocm/bin/llama-server
CLK=/usr/local/sbin/vp-gpuclk
OUT=~/vpower/fid6; mkdir -p $OUT
declare -A MODEL=( [llama1b]=$HOME/models/llama-3.2-1b-gguf/Llama-3.2-1B-Instruct-Q8_0.gguf [qwen3b]=$HOME/models/qwen2.5-3b-gguf/qwen2.5-3b-instruct-q4_k_m.gguf )
declare -A LOAD=( [llama1b]="--rate 1.5 --plen 600 --max_tokens 128" [qwen3b]="--rate 0.8 --plen 400 --max_tokens 128" )

start_server() {  # start_server <model> <name> <env...>
  local m=$1 name=$2; shift 2
  env "$@" $S -m ${MODEL[$m]} -ngl 99 -c 16384 -np 4 --port 8090 --host 127.0.0.1 > $OUT/srv_$name.log 2>&1 &
  SP=$!
  for i in $(seq 1 90); do curl -s -m 2 127.0.0.1:8090/health | grep -q ok && break; sleep 1; done
}
stop_server() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 2; }
warm() { python3 vp_serve_bench.py --n 90 --rate 2 --plen 500 --max_tokens 96 --seed 7 > /dev/null 2>&1; }
measure() { python3 vp_serve_bench.py --n 80 ${LOAD[$1]} --seed 1 --out $OUT/$2.json; }

for m in llama1b qwen3b; do
  for f in 2000 1200 800; do
    # real lowered clock
    sudo -n $CLK set $f > /dev/null
    start_server $m real_${m}_$f LD_PRELOAD=./vp_hshim6.so VP_MODE=off
    warm
    echo "real $m $f: $(measure $m real_${m}_$f)"
    stop_server
    # virtual DVFS at 2900: calibrate during warm-up, then freeze
    sudo -n $CLK set 2900 > /dev/null; printf 0 > /dev/shm/vp_calib
    vf=$(python3 -c "print(round($f/2900, 4))")
    start_server $m emu_${m}_$f LD_PRELOAD=./vp_hshim6.so VP_MODE=sensrt VP_VF=$vf VP_SENS_DEFAULT=0.5 VP_MIN_US=300 \
      VP_SPIN_COST_US=13 VP_PROFILE=$OUT/prof_emu_${m}_$f.tsv
    ./calib5.sh & CP=$!
    warm
    kill $CP; wait $CP 2>/dev/null; sleep 0.1
    sudo -n $CLK set 2900 > /dev/null; printf 0 > /dev/shm/vp_calib; sleep 1
    echo "emu  $m $f (vf=$vf): $(measure $m emu_${m}_$f)"
    stop_server
  done
  # reference at full clock
  sudo -n $CLK set 2900 > /dev/null
  start_server $m real_${m}_2900 LD_PRELOAD=./vp_hshim6.so VP_MODE=off
  warm
  echo "real $m 2900: $(measure $m real_${m}_2900)"
  stop_server
done
sudo -n $CLK reset > /dev/null 2>&1
printf 0 > /dev/shm/vp_calib
echo "== done $(date)"
