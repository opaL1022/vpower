#!/bin/bash
# smoke monitor check (one shot): prints "STATE ..." lines; last line is OK / BAD <reason> / END
J=$1; V=/work/$USER/vp; OUT=$V/yba1_${J}_g0; PK=$V/pk_${J}_g0.out
KB=$OUT/pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_kb
st=$(squeue -h -j $J -o %T 2>/dev/null)
[ -z "$st" ] && { echo "END $(sacct -X -n -j $J -o State,Elapsed | head -1)"; exit 0; }
now=$(date +%s)
# tracebacks: exception names after each Traceback; SystemExit (normal shutdown) is not a stop condition
exc=$(for f in $OUT/*.server.log $PK; do [ -f "$f" ] && tr '\r' '\n' < "$f" | awk '/^Traceback/{t=1;next} t && /^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Exit|Interrupt)(:|$)/ && !/^  /{print $1; t=0}'; done | sort | uniq -c | tr '\n' ' ')
bad=$(echo "$exc" | tr ' ' '\n' | grep -v '^[0-9]*$' | grep -v '^SystemExit:\?$' | grep -v '^$' | head -3 | tr '\n' ' ')
ms=""
if [ -f $KB.server.log ]; then
  c0=$(stat -c %Y $KB.server.log); age=$(( now - c0 ))
  L=$(tr '\r' '\n' < $KB.server.log | grep -a '\[vp_bwa\]')
  echo "$L" | grep -q 'green contexts part' && ms="$ms side"
  echo "$L" | grep -q 'prefill graph for part' && ms="$ms g_part($(echo "$L" | grep -o 'prefill graph for part[^,]*, memory [0-9.]* GiB (after empty_cache [0-9.]* GiB)' | sed 's/.*memory //'))"
  echo "$L" | grep -q 'prefill graph for pm@40' && ms="$ms g_pm40($(echo "$L" | grep -o 'prefill graph for pm@40[^,]*, memory [0-9.]* GiB (after empty_cache [0-9.]* GiB)' | sed 's/.*memory //'))"
  echo "$L" | grep -q 'controller ES8' && ms="$ms ctrl"
  if [ -f $KB.bwa.jsonl ]; then
    obs=$(python3 - $KB.bwa.jsonl <<'PY'
import json, sys, statistics as S
r = []; md = mp = 0; nl = 0
for ln in open(sys.argv[1]):
    try: d = json.loads(ln)
    except Exception: continue
    nl += 1; m = d.get("miss") or (0, 0); md += m[0]; mp += m[1]
    if d.get("tv") is not None and d.get("tl") is not None: r.append((d["tv"], d["tl"]))
f = r[:5]
if not f: print(f"win={nl} miss_d={md} miss_p={mp} nobs=0"); sys.exit()
tv = [a for a, _ in f]; tl = [b for _, b in f]
ok = all(0.1 <= S.median(x) <= 1.2 for x in (tv, tl)) and all(0.05 <= v <= 1.5 for v in tv + tl)
print(f"win={nl} miss_d={md} miss_p={mp} nobs={len(r)} first5_tv={[round(x,3) for x in tv]} first5_tl={[round(x,3) for x in tl]} {'TVTL_OK' if len(f) == 5 and ok else ('TVTL_WAIT' if ok else 'TVTL_BAD')}")
PY
)
    ms="$ms | $obs"
  fi
  echo "$ms" | grep -q 'g_pm40' || { [ $age -gt 540 ] && bad="$bad no-graph-capture-9min"; }
  echo "$ms" | grep -q ctrl || { [ $age -gt 720 ] && bad="$bad no-controller-12min"; }
  echo "$ms" | grep -q TVTL_BAD && bad="$bad tv/tl-out-of-range"
fi
echo "STATE $st $(tr '\r' '\n' < $PK 2>/dev/null | grep -a '^== ' | tail -1 | cut -c1-80) | exc: $exc |$ms"
[ -n "$bad" ] && echo "BAD $bad" || echo OK
