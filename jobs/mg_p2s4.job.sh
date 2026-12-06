#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:40:00
#SBATCH --no-requeue
# Multi-GPU P2 gate 2 rerun 3: pyhook46v2 v3 (prefill-thread multimem bypass + shared-resource CROSS) + fusion off (design 13): TP2 mixed and TP2 pdgo with pyhook46, (c) r3.5 x 300.
# Safety exits on (VP_TP2_CHECK_EXIT / VP_TP2_HANG_EXIT): a rank mismatch or a 60 s hang kills the server instead of burning the slot.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== mg_p2s4 $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $VP_DIR/pyhook46v2/*.py $VP_DIR/jsrv46.job.sh | sed "s#$HOME#~#g; s/^/   /"
export TAG=mgs4 TP=2 HOOK=pyhook46v2 JSRV=jsrv46.job.sh WLS="c" RATES_c="3.5" NREQ=300 NSOLO=16
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=2000 BTO=900 KEEPTEXT=0 LPCHECK=0
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20
export ARMS="mixed4096_p256 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC"
bash $VP_DIR/jsrvm2.job.sh
echo "== mg_p2s4 done $(date -Is)"
