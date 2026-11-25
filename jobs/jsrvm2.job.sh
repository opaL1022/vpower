#!/bin/bash
# jsrvm2.job.sh -- jsrvm.job.sh, but a workload also runs when only the low-rate grid LRATES is set (RATES_<wl> empty).
VP_DIR="${VP_DIR:-/work/$USER/vp}"
for wl in ${WLS:-a b c}; do
  v="RATES_$wl"; r="${!v}"
  [ -z "$r" ] && [ -z "${LRATES:-}" ] && continue
  echo "==== jsrvm2: wl $wl lrates ${LRATES:-} rates $r $(date +%T)"
  WL=$wl RATES="$r" TAG="${TAG}${wl}1" bash $VP_DIR/${JSRV:-jsrv11.job.sh}
done
echo "==== jsrvm2 done $(date +%T)"
