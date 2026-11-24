#!/bin/bash
# jsrvm.job.sh -- run one arm (ARMS) over several workloads in sequence on one GPU: for wl in $WLS, calls
# ${JSRV:-jsrv11.job.sh} with WL=$wl, RATES=$RATES_<wl>, TAG=${TAG}<wl>1 (a0_report naming: <prefix><wl><rep>).
# Server restarts per workload (CTXLEN differs for (c)).
VP_DIR="${VP_DIR:-/work/$USER/vp}"
for wl in ${WLS:-a b c}; do
  v="RATES_$wl"; r="${!v}"
  [ -z "$r" ] && continue
  echo "==== jsrvm: wl $wl rates $r $(date +%T)"
  WL=$wl RATES="$r" TAG="${TAG}${wl}1" bash $VP_DIR/${JSRV:-jsrv11.job.sh}
done
echo "==== jsrvm done $(date +%T)"
