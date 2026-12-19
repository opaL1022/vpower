#!/bin/bash
# Goodput of arms measured with run/bench.sh on the same rates.   usage: run/score.sh <workload> <report rate> <arm> [<arm> ...]
# The SLO is 7.5x the solo latency of the reference run (our H200, B0). On another GPU set VP_REF_SOLO=<your B0.solo.json>.
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
WL="$1"; RR="$2"; shift 2; [ $# -ge 1 ] || die "usage: run/score.sh <workload> <report rate> <arm> ..."
workload "$WL"
L=(); for a in "$@"; do L+=("$a=$VP_WORK/out/${a}_$WL/$a"); done
"$VP_PY" "$REPO/src/pd/ladder_score.py" "$WL" "$REF" "$RR" "${L[@]}"
