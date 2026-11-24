#!/bin/bash
D=/home/<user>/Documents/vpower/results/a0q; S=/tmp/claude-1000/-home-<user>-Documents-HPC-TODO-LLM-Wiki/cbbba546-ebe6-49a4-b4a4-d1fcdc977473/scratchpad
until n=$(bash $S/nmine.sh); [ $((n + 2)) -le 3 ]; do sleep 45; done
bash $D/roundJ_submit.sh pack_J_a_main.lst pack_J_a_off.lst
# then the P5 bisection round 2 (3 GPU, one job)
until n=$(bash $S/nmine.sh); [ $((n + 1)) -le 3 ]; do sleep 45; done
pf=pack_p5bis2.lst; timeout 60 ssh -o BatchMode=yes nano4 "cat > /work/\$USER/vp/packs/$pf" < $D/packfiles/$pf
out=$(timeout 60 ssh -o BatchMode=yes nano4 "cd /work/\$USER/vp; REF_MS=1.40 sbatch -J pk --time=00:20:00 --gres=gpu:3 --cpus-per-task=18 --mem=240G --exclude=25a-hgpn010,25a-hgpn012,25a-hgpn[101-177] -o /work/\$USER/vp/pk_%j.out pack5.job.sh packs/$pf" 2>&1)
echo "$(date +%T) $(echo $out|awk '{print $4}') pack=$pf gpus=3 :: P5 bisection 2: none / formcpu / formgpu" >> $D/submitted_pack.txt; echo "p5 $out"
echo "queue2 done $(date +%T)"
