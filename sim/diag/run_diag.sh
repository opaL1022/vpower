#!/bin/bash
# Diagnostics runner. Cell line: <id> <MHz> <secs> <spec> [<spec> ...]
# spec: <mask|all>,<vp_diag arg>,<vp_diag arg>...   One process per spec. Resumable. Always restores the clock.
umask 077
cd ~/vpower/sim/diag || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-7.11/lib
CK="sudo -n /usr/local/sbin/vp-gpuclk"
CELLS=$1; OUT=$2; mkdir -p "$OUT"; chmod 700 "$OUT"
cleanup() { $CK reset >/dev/null 2>&1; [ -n "$MP" ] && kill "$MP" 2>/dev/null; }
trap cleanup EXIT
trap 'exit 1' TERM INT HUP
[ -f "$OUT/results.csv" ] || echo "cell,mhz,cpu,t_start,t_end,tag,kind,iters,secs,p50_ms,p99_ms,its" > "$OUT/results.csv"
while read -r id mhz secs specs; do
  [ -z "$id" ] && continue
  grep -q "^$id," "$OUT/results.csv" && continue
  $CK set "$mhz" >/dev/null 2>&1 || { echo "FAIL set $mhz"; exit 2; }
  python3 ../mon.py "$OUT/$id.mon" 0.1 & MP=$!
  sleep 1
  t0=$(date +%s.%N | cut -c1-14)
  n=0; pids=""
  for s in $specs; do
    m=${s%%,*}; a=${s#*,}; a=${a//,/ }
    if [ "$m" = all ]; then
      timeout $((secs + 40)) ./vp_diag $a --secs=$secs --tag=t$n > "$OUT/$id.t$n" 2>&1 &
    else
      HSA_CU_MASK=0:$m timeout $((secs + 40)) ./vp_diag $a --secs=$secs --tag=t$n > "$OUT/$id.t$n" 2>&1 &
    fi
    pids="$pids $!"; n=$((n + 1))
  done
  wait $pids
  t1=$(date +%s.%N | cut -c1-14)
  for ((i = 0; i < n; i++)); do
    if grep -qa '^TENANT,' "$OUT/$id.t$i"; then
      grep -a '^TENANT,' "$OUT/$id.t$i" | cut -d, -f2- | while read -r r; do echo "$id,$mhz,0,$t0,$t1,$r" >> "$OUT/results.csv"; done
    else
      echo "$id,$mhz,0,$t0,$t1,FAILED,FAILED,0,0,0,0,0" >> "$OUT/results.csv"
    fi
  done
  kill "$MP" 2>/dev/null; wait "$MP" 2>/dev/null; MP=""
  sleep 2
done < "$CELLS"
$CK reset >/dev/null 2>&1
$CK show | head -1
echo "== done $(date)"
