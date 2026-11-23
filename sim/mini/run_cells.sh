#!/bin/bash
# Run measurement cells from a file. Usage: run_cells.sh <cells.txt> <outdir>
# Cell line: <id> <MHz|auto> <cpuN> <secs> <kind,cuFirst-cuLast,gap_us|none> ...
# Output: <outdir>/results.csv (one row per tenant) and <outdir>/<id>.mon (sensors).
umask 077
cd ~/vpower/sim || exit 1
export LD_LIBRARY_PATH=/opt/rocm/core-7.11/lib
CK="sudo -n /usr/local/sbin/vp-gpuclk"
CELLS=$1; OUT=$2; mkdir -p "$OUT"; chmod 700 "$OUT"
cleanup() { $CK reset >/dev/null 2>&1; [ -n "$MP" ] && kill "$MP" 2>/dev/null; }
trap cleanup EXIT
trap 'exit 1' TERM INT HUP
echo "cell,mhz,cpu,t_start,t_end,tag,kind,iters,secs,p50_ms,p99_ms,its" > "$OUT/results.csv.new"
[ -f "$OUT/results.csv" ] || mv "$OUT/results.csv.new" "$OUT/results.csv"
rm -f "$OUT/results.csv.new"
while read -r id mhz cpu secs specs; do
  [ -z "$id" ] && continue
  grep -q "^$id," "$OUT/results.csv" && continue   # resumable
  if [ "$mhz" = auto ]; then $CK reset >/dev/null 2>&1; else $CK set "$mhz" >/dev/null 2>&1 || { echo "FAIL set $mhz"; exit 2; }; fi
  python3 mon.py "$OUT/$id.mon" 0.1 & MP=$!
  sleep 1
  cp=""
  for ((i = 0; i < cpu; i++)); do timeout "$((secs + 2))" python3 -c "while True: pass" & cp="$cp $!"; done
  [ "$cpu" -gt 0 ] && sleep 4
  t0=$(date +%s.%N | cut -c1-14)
  pids=""; n=0
  for s in $specs; do
    [ "$s" = none ] && continue
    IFS=, read -r kind cu gap <<< "$s"
    HSA_CU_MASK=0:$cu timeout $((secs + 40)) ./vp_stenant --kind=$kind --secs=$secs --gap-us=$gap --tag=t$n > "$OUT/$id.t$n" 2>&1 &
    pids="$pids $!"; n=$((n + 1))
  done
  if [ -n "$pids" ]; then wait $pids; else sleep "$secs"; fi
  t1=$(date +%s.%N | cut -c1-14)
  for ((i = 0; i < n; i++)); do
    r=$(grep -a '^TENANT,' "$OUT/$id.t$i" | head -1 | cut -d, -f2-)
    echo "$id,$mhz,$cpu,$t0,$t1,${r:-FAILED}" >> "$OUT/results.csv"
  done
  [ "$n" = 0 ] && echo "$id,$mhz,$cpu,$t0,$t1,idle,idle,0,$secs,0,0,0" >> "$OUT/results.csv"
  kill "$MP" 2>/dev/null; wait "$MP" 2>/dev/null; MP=""
  wait 2>/dev/null
  sleep 2
done < "$CELLS"
$CK reset >/dev/null 2>&1
$CK show | head -1
echo "== done $(date)"
