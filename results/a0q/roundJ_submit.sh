#!/bin/bash
# round J submitter (run after 00:00 Taiwan time). usage: bash roundJ_submit.sh <main pack> [<off pack>]
# Checks today's SU (sacct) + worst case <= 2900 and <= 3 of my pk jobs, submits the main pack (4 GPU, 1xx excluded),
# waits until it is RUNNING, then submits the off pack (2 GPU) with -w on the same node.
D=/home/<user>/Documents/vpower/results/a0q; S=/tmp/claude-1000/-home-<user>-Documents-HPC-TODO-LLM-Wiki/cbbba546-ebe6-49a4-b4a4-d1fcdc977473/scratchpad
main=$1; off=$2
SU=$(bash $S/su.sh); n=$(bash $S/nmine.sh); need=97; [ -n "$off" ] && need=$((97 + 49))
echo "today $SU, my pk jobs $n, worst +$need"; [ $((SU + need)) -le ${SU_CAP:-3600} ] || { echo "over budget"; exit 1; }
k=1; [ -n "$off" ] && k=2; [ $((n + k)) -le 3 ] || { echo "too many jobs"; exit 1; }
for pf in $main $off; do timeout 60 ssh -o BatchMode=yes nano4 "cat > /work/\$USER/vp/packs/$pf" < $D/packfiles/$pf; done
out=$(timeout 60 ssh -o BatchMode=yes nano4 "cd /work/\$USER/vp; REF_MS=1.40 sbatch -J pk --gres=gpu:4 --cpus-per-task=40 --mem=320G --exclude=25a-hgpn010,25a-hgpn012,25a-hgpn[101-177] -o /work/\$USER/vp/pk_%j.out pack5.job.sh packs/$main" 2>&1)
j=$(echo $out | awk '{print $4}'); echo "$(date +%T) $j pack=$main gpus=4 :: round J" >> $D/submitted_pack.txt; echo "main $j"
[ -z "$off" ] && exit 0
until node=$(timeout 30 ssh -o BatchMode=yes nano4 "squeue -h -j $j -o '%T %N'" | awk '$1=="RUNNING"{print $2}'); [ -n "$node" ]; do sleep 20; done
out=$(timeout 60 ssh -o BatchMode=yes nano4 "cd /work/\$USER/vp; REF_MS=1.40 sbatch -J pk -w $node --gres=gpu:2 --cpus-per-task=20 --mem=160G -o /work/\$USER/vp/pk_%j.out pack5.job.sh packs/$off" 2>&1)
j2=$(echo $out | awk '{print $4}'); echo "$(date +%T) $j2 pack=$off gpus=2 node=$node :: round J v3-off controls" >> $D/submitted_pack.txt; echo "off $j2 on $node"
