# pdlib_pd.sh -- pdlib.sh + starting pdserver (same port / health check / logs).  No set -e / set -u (policy).
source ~/vpower/pd/pdlib.sh
PDSRV=$PD/pdserver
srv_start_pd() {  # srv_start_pd <logname> <model-key> <pdserver args...>
  local name=$1 m=$2; shift 2
  clk_reset
  echo "$(date +%T) START $name: GPU_MAX_HW_QUEUES=16 pdserver -m ${MODEL[$m]} $*" >> $DATA/campaign.log
  env GPU_MAX_HW_QUEUES=16 $PDSRV -m ${MODEL[$m]} --host 127.0.0.1 --port $PORT -t 4 "$@" > $DATA/srv_$name.log 2>&1 &
  SP=$!
  local i
  for i in $(seq 1 180); do
    curl -s -m 2 127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"' && return 0
    kill -0 $SP 2>/dev/null || { echo "server $name died" >> $DATA/campaign.log; SP=""; return 1; }
    sleep 1
  done
  echo "server $name not healthy" >> $DATA/campaign.log; return 1
}
