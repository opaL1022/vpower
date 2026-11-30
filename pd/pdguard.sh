#!/bin/bash
# pdguard.sh <run-name> <server-log> -- unattended stop rule: touch PAUSE (and log why) if the PD server log shows a
# selftest FAIL or any decode step > 200 ms, or the run's JSONL has any request error / mid-stream zero chunk.
PD=~/vpower/pd; DATA=$PD/data
name=$1; slog=$2
why=""
if [ -f "$slog" ] && grep -q "pdserver:" "$slog"; then
  grep -q "selftest.*FAIL" "$slog" && why="$why selftest-FAIL"
  grep -E "stalls>200ms [1-9]" "$slog" > /dev/null && why="$why decode-stall>200ms"
fi
python3 - "$DATA/$name.jsonl" <<'PY' || why="$why integrity"
import json, sys
bad = 0
for l in open(sys.argv[1]):
    d = json.loads(l)
    if "i" in d and (d.get("err") or d.get("n_zero_chunks")):
        bad += 1
sys.exit(1 if bad else 0)
PY
if [ -n "$why" ]; then
  touch $PD/PAUSE
  echo "$(date +%T) GUARD PAUSE after $name:$why" >> $DATA/campaign.log
fi
