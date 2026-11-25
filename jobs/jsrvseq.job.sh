#!/bin/bash
# jsrvseq.job.sh -- run several jsrvm2 configurations one after another on the same GPU.
# SEQFILE=<file>: one line per step, each a list of env assignments for jsrvm2.job.sh (shell syntax).
VP_DIR="${VP_DIR:-/work/$USER/vp}"
n=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  n=$((n + 1)); echo "==== jsrvseq step $n $(date +%T): $(echo "$line" | cut -c1-160)"
  bash -c "$line bash $VP_DIR/jsrvm2.job.sh"
done < "$SEQFILE"
echo "==== jsrvseq done $(date +%T)"
