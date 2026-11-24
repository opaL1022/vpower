#!/bin/bash
# submit the remaining round-J packs in order as job slots free up (max 3 of my pk jobs)
D=/home/<user>/Documents/vpower/results/a0q; S=/tmp/claude-1000/-home-<user>-Documents-HPC-TODO-LLM-Wiki/cbbba546-ebe6-49a4-b4a4-d1fcdc977473/scratchpad
for spec in "pack_J_c_main.lst pack_J_c_off.lst" "pack_J_a_s1.lst" "pack_J_low.lst"; do
  set -- $spec; need=1; [ -n "$2" ] && need=2
  until n=$(bash $S/nmine.sh); [ $((n + need)) -le 3 ]; do sleep 45; done
  bash $D/roundJ_submit.sh $spec
done
echo "queue done $(date +%T)"
