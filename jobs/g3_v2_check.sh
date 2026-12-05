#!/bin/bash
# G3 v2 monitor check (one shot): last line OK / BAD <reason> / END.  usage: g3_v2_check.sh <job> "<dir prefix per gpu>" "<last rate per gpu>" "<_kc gpus>"
#   e.g. smoke: g3_v2_check.sh 123 "baca1 baca1" "r13 r13" "0 1"
#        8-GPU: g3_v2_check.sh 123 "baca1 baca1 baca1 baca1 bacc1 bacc1 bacc1 bacc1" "r16 r16 r16 r16 r5 r5 r5 r5" "2 6"
# BAD: a non-SystemExit Traceback in an arm that has NOT finished its last rate (972208 rule: shutdown tracebacks of finished arms
# do not count); a _kc arm missing its milestones (graphs 9 min, controller 12 min after its server log appears) -- judged only
# once every arm's server log exists (all workers up); _kc first 5 observes with median T outside 0.1..1.2 or any outside 0.05..1.5.
J=$1; read -ra DIRS <<< "$2"; read -ra LAST <<< "$3"; KC="$4"; V=/work/$USER/vp; NG=${#DIRS[@]}
st=$(squeue -h -j $J -o %T 2>/dev/null)
[ -z "$st" ] && { echo "END $(sacct -X -n -j $J -o State,Elapsed | head -1)"; exit 0; }
now=$(date +%s); bad=""; up=""; allup=1
exc=""; for ((g=0; g<NG; g++)); do
  d=$V/${DIRS[$g]}_${J}_g$g
  ls $d/*.server.log > /dev/null 2>&1 || allup=0
  grep -aq "${LAST[$g]} rc=" $V/pk_${J}_g$g.out 2>/dev/null && continue   # finished arm: its shutdown tracebacks do not count
  for f in $d/*.server.log $V/pk_${J}_g$g.out; do [ -f "$f" ] && exc="$exc $(tr '\r' '\n' < "$f" | awk -v g=g$g '/^Traceback/{t=1;next} t && /^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Exit|Interrupt)(:|$)/{print g":"$1; t=0}' | grep -v ':SystemExit:\?$' | sort -u | tr '\n' ' ')"; done
done
exc=$(echo $exc)
[ -n "$exc" ] && bad="$bad traceback:$exc"
for ((g=0; g<NG; g++)); do
  l=$(tr '\r' '\n' < $V/pk_${J}_g$g.out 2>/dev/null | grep -a '^   .*rc=' | tail -1 | awk '{print $1}' | sed 's/.*\.//')
  up="$up g$g:${l:-starting}"
done
ms=""
for g in $KC; do
  KB=$(ls $V/${DIRS[$g]}_${J}_g$g/*_kc*.server.log 2>/dev/null | head -1); [ -z "$KB" ] && continue
  B=${KB%.server.log}; age=$(( now - $(stat -c %Y $KB) )); m=""
  L=$(tr '\r' '\n' < $KB | grep -a '\[vp_bwa\]')
  echo "$L" | grep -q 'reference table' && m="$m tref"
  echo "$L" | grep -q 'WARNING: no reference table' && bad="$bad g$g-no-tref"
  echo "$L" | grep -q 'prefill graph for pm@40' && m="$m graphs"
  echo "$L" | grep -q 'controller ES9' && m="$m ctrl"
  echo "$L" | grep -q 'SLO from this arm' && m="$m slo"
  if [ -f $B.bwa.jsonl ]; then
    m="$m | $(python3 - $B.bwa.jsonl <<'PY'
import json, sys, statistics as S, collections
r = []; nl = 0; rung = collections.Counter(); ys = 0.0; w = None
for ln in open(sys.argv[1]):
    try: d = json.loads(ln)
    except Exception: continue
    nl += 1; rung[d.get("rung")] += 1; ys += d.get("yms") or 0.0; w = d.get("w")
    if d.get("tv") is not None and d.get("tl") is not None: r.append((d["tv"], d["tl"]))
f = r[:5]
if not f: print(f"win={nl} nobs=0"); sys.exit()
tv = [a for a, _ in f]; tl = [b for _, b in f]
ok = all(0.1 <= S.median(x) <= 1.2 for x in (tv, tl)) and all(0.05 <= v <= 1.5 for v in tv + tl)
print(f"win={nl} nobs={len(r)} rungs={dict(rung)} yield_s={ys/1e3:.1f} w={[round(x,3) for x in w] if w else None} {'TVTL_OK' if len(f) == 5 and ok else ('TVTL_WAIT' if ok else 'TVTL_BAD')}")
PY
)"
  fi
  if [ $allup = 1 ]; then
    echo "$m" | grep -q graphs || { [ $age -gt 540 ] && bad="$bad g$g-no-graph-capture-9min"; }
    echo "$m" | grep -q ctrl || { [ $age -gt 720 ] && bad="$bad g$g-no-controller-12min"; }
  fi
  echo "$m" | grep -q TVTL_BAD && bad="$bad g$g-tv/tl-out-of-range"
  ms="$ms [g$g$m]"
done
echo "STATE $st allup=$allup |$up | exc: $exc |$ms"
[ -n "$bad" ] && echo "BAD $bad" || echo OK
