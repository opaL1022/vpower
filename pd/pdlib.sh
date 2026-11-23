# pdlib.sh -- sourced by campaign scripts on mini.  No set -e / set -u (by policy).
# Provides: srv_start <name> <model-key> <server args...>, srv_stop, mon_start <file>, mon_stop, bench <args...>
umask 077
PD=~/vpower/pd
DATA=$PD/data
mkdir -p $DATA
export LD_LIBRARY_PATH=/opt/rocm/core-7.11/lib
SRV=~/llama.cpp/build-rocm/bin/llama-server
CLK=/usr/local/sbin/vp-gpuclk
HW=$(ls -d /sys/class/drm/card1/device/hwmon/hwmon* | head -1)
declare -A MODEL=( [q3b]=$HOME/models/qwen2.5-3b-gguf/qwen2.5-3b-instruct-q8_0.gguf
                   [l1b]=$HOME/models/llama-3.2-1b-gguf/Llama-3.2-1B-Instruct-Q8_0.gguf )
PORT=${PORT:-8090}
SP=""; MP=""

clk_reset() { sudo -n $CLK reset > /dev/null 2>&1; }
cleanup() { [ -n "$SP" ] && kill $SP 2>/dev/null; [ -n "$MP" ] && kill $MP 2>/dev/null; clk_reset; }
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

mon_start() {  # GPU power(W), sclk(MHz), temp(C), busy% every 200 ms
  ( while true; do
      echo "$(date +%s.%N | cut -c1-14),$(( $(cat $HW/power1_average 2>/dev/null || echo 0) / 1000000 )),$(( $(cat $HW/freq1_input 2>/dev/null || echo 0) / 1000000 )),$(( $(cat $HW/temp1_input) / 1000 )),$(cat /sys/class/drm/card1/device/gpu_busy_percent 2>/dev/null)"
      sleep 0.2
    done ) > $1 &
  MP=$!
}
mon_stop() { [ -n "$MP" ] && kill $MP 2>/dev/null; wait $MP 2>/dev/null; MP=""; }

srv_start() {  # srv_start <logname> <model-key> <extra args...>   (env prefix via SRV_ENV)
  local name=$1 m=$2; shift 2
  clk_reset
  echo "$(date +%T) START $name: ${SRV_ENV} llama-server -m ${MODEL[$m]} $*" >> $DATA/campaign.log
  env ${SRV_ENV} $SRV -m ${MODEL[$m]} -ngl 99 --host 127.0.0.1 --port $PORT --cache-ram 0 --no-cache-prompt \
      -t 4 --no-warmup "$@" > $DATA/srv_$name.log 2>&1 &
  SP=$!
  local i
  for i in $(seq 1 120); do
    curl -s -m 2 127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"' && return 0
    kill -0 $SP 2>/dev/null || { echo "server $name died" >> $DATA/campaign.log; SP=""; return 1; }
    sleep 1
  done
  echo "server $name not healthy" >> $DATA/campaign.log; return 1
}
srv_stop() { [ -n "$SP" ] && kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2; }

bench() { python3 $PD/pdbench.py --port $PORT --ban ${BAN:-$PD/badtok_q3b.json} "$@"; }
# warm-up with prompts that are never used for measurement (skip 900000)
warm() { python3 $PD/pdbench.py --port $PORT --wl "$1" --mode closed --conc ${2:-4} --n ${3:-8} --skip 900000 --ban ${BAN:-$PD/badtok_q3b.json} --out /dev/null; }
