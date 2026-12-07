#!/bin/bash
# jsrvm_pp.job.sh -- frozen copy of jsrvm2.job.sh for the PP evaluation (JSRV default jsrv_pp.job.sh); a workload also runs when only LRATES is set.
VP_DIR="${VP_DIR:-/work/$USER/vp}"
for wl in ${WLS:-a b c}; do
  v="RATES_$wl"; r="${!v}"
  [ -z "$r" ] && [ -z "${LRATES:-}" ] && continue
  echo "==== jsrvm2: wl $wl lrates ${LRATES:-} rates $r $(date +%T)"
  WL=$wl RATES="$r" TAG="${TAG}${wl}1" bash $VP_DIR/${JSRV:-jsrv_pp.job.sh}
done
echo "==== jsrvm2 done $(date +%T)"
