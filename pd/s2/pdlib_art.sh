# pdlib_art.sh -- stage 2 (art, V100) port of pdlib.sh + pdlib_pd.sh.  Sourced inside a Slurm job.  No set -e / set -u.
# Differences to mini: no clock control (no root; auto/application clocks, logged), GPU monitor via nvidia-smi instead of
# sysfs, CUDA build paths, port from $PORT (shared login/compute node: never the default 8090), pdserver without
# GPU_MAX_HW_QUEUES (HIP-only knob; CUDA: each llama_context has its own non-blocking stream, see README 階段 2).
umask 077
PD=~/vpower/pd
DATA=$PD/data
mkdir -p $DATA
LB=~/vpower/build/cuda/bin
export LD_LIBRARY_PATH=$LB:/usr/local/cuda/lib64
SRV=$LB/llama-server
PDSRV=$PD/pdserver
declare -A MODEL=( [q3b]=$HOME/vpower/models/qwen2.5-3b-instruct-q8_0.gguf )
PORT=${PORT:-18931}
SP=""; MP=""
GPUQ=${GPUQ:-0}     # nvidia-smi index of the allocated GPU (set by the job wrapper)

cleanup() { [ -n "$SP" ] && kill $SP 2>/dev/null; [ -n "$MP" ] && kill $MP 2>/dev/null; }
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

mon_start() {  # time, power W, sm MHz, mem MHz, temp C, util %, throttle reasons -- every 200 ms
  nvidia-smi -i $GPUQ --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
             --format=csv,noheader,nounits -lms 200 > $1 2>/dev/null &
  MP=$!
}
mon_stop() { [ -n "$MP" ] && kill $MP 2>/dev/null; wait $MP 2>/dev/null; MP=""; }

wait_health() {  # wait_health <name> <tries>
  local i
  for i in $(seq 1 $2); do
    curl -s -m 2 127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"' && return 0
    kill -0 $SP 2>/dev/null || { echo "server $1 died" >> $DATA/campaign.log; SP=""; return 1; }
    sleep 1
  done
  echo "server $1 not healthy" >> $DATA/campaign.log; return 1
}
srv_start() {  # srv_start <logname> <model-key> <extra args...>
  local name=$1 m=$2; shift 2
  echo "$(date +%T) START $name: ${SRV_ENV} llama-server -m ${MODEL[$m]} $*" >> $DATA/campaign.log
  env ${SRV_ENV} $SRV -m ${MODEL[$m]} -ngl 99 --host 127.0.0.1 --port $PORT --cache-ram 0 --no-cache-prompt \
      -t 4 --no-warmup "$@" > $DATA/srv_$name.log 2>&1 &
  SP=$!
  wait_health $name 120
}
srv_start_pd() {  # srv_start_pd <logname> <model-key> <pdserver args...>
  local name=$1 m=$2; shift 2
  echo "$(date +%T) START $name: ${SRV_ENV} pdserver -m ${MODEL[$m]} $*" >> $DATA/campaign.log
  env ${SRV_ENV} $PDSRV -m ${MODEL[$m]} --host 127.0.0.1 --port $PORT -t 4 "$@" > $DATA/srv_$name.log 2>&1 &
  SP=$!
  wait_health $name 180
}
srv_stop() { [ -n "$SP" ] && kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; sleep 2; }

bench() { python3 $PD/pdbench.py --port $PORT --ban ${BAN:-$PD/badtok_q3b.json} "$@"; }
warm() { python3 $PD/pdbench.py --port $PORT --wl "$1" --mode closed --conc ${2:-4} --n ${3:-8} --skip 900000 --ban ${BAN:-$PD/badtok_q3b.json} --out /dev/null; }
