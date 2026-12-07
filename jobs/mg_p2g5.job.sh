#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=400G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=01:50:00
#SBATCH --no-requeue
# P2 section 41: formal TP2 measurement = gate 4 (978755) rerun with PRIO + NCCL_CGA_CLUSTER_SIZE=1 (_cg1) as the PRIO arm, hook pyhook46v7 (probe on), wrapper jsrv51.
# Multi-GPU P2 gate 4 (pd/MULTIGPU_P2_DESIGN.md sections 5 / 21): two TP2 slots at once, each on its own GPU pair and its own
# 10 CPUs (disjoint): slot A GPU 0-1 = TP2 mixed, TP2 mixed + FlashInfer AR fusion (reference); slot B GPU 2-3 = TP2 green ctx (PD arm), then TP2 PRIO pdgo (reference: known hang at high load, section 24),
# Each slot: workload (a) 8..32 x 1000 req, then (c) 2..8 x 600 req; hook v5 on every arm (hang diagnostics on).
# Safety exits on: a rank mismatch or a 60 s hang kills that server (the scenario is void anyway).
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "== mg_p2g5 $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $VP_DIR/pyhook46v7/*.py $VP_DIR/jsrv51.job.sh $VP_DIR/jsrvm2.job.sh | sed "s#$HOME#~#g; s/^/   /"
nvidia-smi --query-gpu=index,clocks_event_reasons.active,temperature.gpu,power.draw --format=csv,noheader | sed 's/^/   idle: /'
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
CPUS=($(taskset -cp $$ | sed 's/.*: //' | $PY -c "
import sys
s=[]
for p in sys.stdin.read().strip().split(','):
    a,_,b=p.partition('-'); s+=list(range(int(a),int(b or a)+1))
print(' '.join(map(str,s)))"))
[ ${#CPUS[@]} -ge 20 ] || { echo "FATAL: need 20 CPUs, got ${#CPUS[@]} -> exit 3"; exit 3; }
SA=$(echo "${CPUS[@]:0:10}" | tr ' ' ','); SB=$(echo "${CPUS[@]:10:10}" | tr ' ' ',')
echo "   slot A gpus 0,1 cpus $SA | slot B gpus 2,3 cpus $SB"
export TP=2 HOOK=pyhook46v7 JSRV=jsrv51.job.sh
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=3000 BTO=900 LPCHECK=0 NSOLO=64
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20 VP_TP2_HANG_DIAG=$VP_DIR/g3/hang_diag.sh
slot() {   # slot <A|B> <gpus> <cpus> <arms>
  for wl in a c; do
    if [ $wl = a ]; then r="8 12 16 20 24 28 32"; n=1000; else r="2 3 4 5 6 7 8"; n=600; fi
    echo "== slot $1 wl $wl start $(date +%T)"
    CUDA_VISIBLE_DEVICES=$2 SUBID=_$1 TAG=mgg4 WLS=$wl RATES_a="$r" RATES_c="$r" NREQ=$n ARMS="$4" \
      taskset -c $3 bash $VP_DIR/jsrvm2.job.sh
    echo "== slot $1 wl $wl done rc=$? $(date +%T)"
  done
}
slot A 0,1 $SA "mixed4096_p256 mixed4096_p256_fuse" > $VP_DIR/mgg4_${SLURM_JOB_ID}_A.out 2>&1 &
PA=$!
slot B 2,3 $SB "pdspread40go_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_cg1" > $VP_DIR/mgg4_${SLURM_JOB_ID}_B.out 2>&1 &
PB=$!
wait $PA; echo "   slot A rc=$? $(date +%T)"
wait $PB; echo "   slot B rc=$? $(date +%T)"
grep -ah " rc=\|FATAL\|skipping" $VP_DIR/mgg4_${SLURM_JOB_ID}_[AB].out | cut -c1-200
echo "== mg_p2g5 done $(date -Is)"
