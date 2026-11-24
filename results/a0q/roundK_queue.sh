#!/bin/bash
D=/home/<user>/Documents/vpower/results/a0q; S=/tmp/claude-1000/-home-<user>-Documents-HPC-TODO-LLM-Wiki/cbbba546-ebe6-49a4-b4a4-d1fcdc977473/scratchpad
for pf in pack_K_c.lst pack_K_a.lst pack_K_b.lst pack_K_low.lst; do
  until n=$(bash $S/nmine.sh); [ $((n + 1)) -le 3 ]; do sleep 45; done
  SU_CAP=4000 bash $D/roundJ_submit.sh $pf
done
echo "queueK done $(date +%T)"
