#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=01:00:00
#SBATCH --no-requeue
# Multi-GPU P2 gate 3 v2 (re-registered after seeing data, pd/MULTIGPU_P2_DESIGN.md section 16): solo 64 bs1 identity, TP1 pdgo reference, GSM8K 200.
# Safety exits on (VP_TP2_CHECK_EXIT / VP_TP2_HANG_EXIT): a rank mismatch or a 60 s hang kills the server instead of burning the slot.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== mg_p2n2 $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $VP_DIR/pyhook46v2/*.py $VP_DIR/jsrv46.job.sh | sed "s#$HOME#~#g; s/^/   /"
export TAG=mgn2 TP=2 HOOK=pyhook46v2 JSRV=jsrv46.job.sh WLS="a" RATES_a="4" NREQ=300 NSOLO=64
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=2000 BTO=900 KEEPTEXT=1 LPCHECK=0
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20
export ARMS="mixed4096_p256 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC mixed4096_p256_t1 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_t1"
export GSM8K=/work/$USER/vp/data/gsm8k_test.jsonl GSM8K_N=200 GSM8K_CONC=32
bash $VP_DIR/jsrvm2.job.sh
echo "== mg_p2n2 done $(date -Is)"
