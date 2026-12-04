#!/bin/bash
# (a) monitor check (one shot), G3 4-GPU job: last line OK / BAD <reason> / END.
# BAD: any non-SystemExit Traceback in any arm (server logs + pk outs); g2 (_kbA) milestones missing (graphs 9 min, controller
# 12 min after its server log appears); g2 first 5 observes: median T outside 0.1..1.2 or any outside 0.05..1.5.
J=$1; V=/work/$USER/vp
st=$(squeue -h -j $J -o %T 2>/dev/null)
[ -z "$st" ] && { echo "END $(sacct -X -n -j $J -o State,Elapsed | head -1)"; exit 0; }
now=$(date +%s); bad=""; up=""
exc=$(for g in 0 1 2 3; do for f in $V/baa1_${J}_g$g/*.server.log $V/pk_${J}_g$g.out; do [ -f "$f" ] && tr '\r' '\n' < "$f" | awk -v g=g$g '/^Traceback/{t=1;next} t && /^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Exit|Interrupt)(:|$)/{print g":"$1; t=0}'; done; done | sort | uniq -c | tr '\n' ' ')
# 972208: an arm whose benches are all done shuts its server down (uvicorn raises CancelledError / SystemExit) -> such arms are
# excluded; only tracebacks of arms still serving count.
done_g=$(for g in 0 1 2 3; do grep -aq "r16 rc=" $V/pk_${J}_g$g.out 2>/dev/null && echo g$g; done | tr '\n' '|')
bx=$(echo "$exc" | tr ' ' '\n' | grep ':' | grep -v ':SystemExit:\?$' | grep -vE "^(${done_g%|})x?:" | head -3 | tr '\n' ' ')
[ -n "$bx" ] && bad="$bad traceback:$bx"
for g in 0 1 2 3; do
  l=$(tr '\r' '\n' < $V/pk_${J}_g$g.out 2>/dev/null | grep -a '^   .*rc=' | tail -1 | awk '{print $1}' | sed 's/.*\.//')
  up="$up g$g:${l:-starting}"
done
KB=$(ls $V/baa1_${J}_g2/*_kbA.server.log 2>/dev/null | head -1); ms=""
if [ -n "$KB" ]; then
  B=${KB%.server.log}; age=$(( now - $(stat -c %Y $KB) ))
  L=$(tr '\r' '\n' < $KB | grep -a '\[vp_bwa\]')
  echo "$L" | grep -q 'reference table' && ms="$ms tref"
  echo "$L" | grep -q 'WARNING: no reference table' && bad="$bad no-tref"
  echo "$L" | grep -q 'prefill graph for pm@40' && ms="$ms graphs"
  echo "$L" | grep -q 'controller ES8' && ms="$ms ctrl"
  if [ -f $B.bwa.jsonl ]; then
    ms="$ms | $(python3 - $B.bwa.jsonl <<'PY'
import json, sys, statistics as S, collections
r = []; md = mp = 0; nl = 0; rung = collections.Counter()
for ln in open(sys.argv[1]):
    try: d = json.loads(ln)
    except Exception: continue
    nl += 1; m = d.get("miss") or (0, 0); md += m[0]; mp += m[1]; rung[d.get("rung")] += 1
    if d.get("tv") is not None and d.get("tl") is not None: r.append((d["tv"], d["tl"]))
f = r[:5]
if not f: print(f"win={nl} nobs=0"); sys.exit()
tv = [a for a, _ in f]; tl = [b for _, b in f]
ok = all(0.1 <= S.median(x) <= 1.2 for x in (tv, tl)) and all(0.05 <= v <= 1.5 for v in tv + tl)
print(f"win={nl} miss_d={md} miss_p={mp} nobs={len(r)} rungs={dict(rung)} first5_tv={[round(x,3) for x in tv]} first5_tl={[round(x,3) for x in tl]} {'TVTL_OK' if len(f) == 5 and ok else ('TVTL_WAIT' if ok else 'TVTL_BAD')}")
PY
)"
  fi
  echo "$ms" | grep -q graphs || { [ $age -gt 540 ] && bad="$bad g2-no-graph-capture-9min"; }
  echo "$ms" | grep -q ctrl || { [ $age -gt 720 ] && bad="$bad g2-no-controller-12min"; }
  echo "$ms" | grep -q TVTL_BAD && bad="$bad g2-tv/tl-out-of-range"
fi
echo "STATE $st |$up | exc: $exc |$ms"
[ -n "$bad" ] && echo "BAD $bad" || echo OK
