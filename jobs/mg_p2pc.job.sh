#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=02:45:00
#SBATCH --no-requeue
# P2 section 40: production-config confirmation of the fix NCCL_CGA_CLUSTER_SIZE=1 with the probe OFF (VP_TP2_PROBE_MODE=off).
# Arms in order on one GPU pair, (a) r24 r28 r32 x1000, own server per repeat: A = PRIO probe off (hazard control, x4 at
# start / after C5 / after C10 / end), C = PRIO probe off + cluster 1 (_poff_cg1, x14). On a hang: hang_diag v2 + v7 state query.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== mg_p2pc $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $VP_DIR/pyhook46v7/*.py $VP_DIR/jsrv51.job.sh $VP_DIR/g3/hang_diag.sh | sed "s#$HOME#~#g; s/^/   /"
export TAG=mgpc TP=2 HOOK=pyhook46v7 JSRV=jsrv51.job.sh WLS="a" RATES_a="24 28 32" NREQ=1000 NSOLO=0
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=2000 BTO=900 KEEPTEXT=0 LPCHECK=0
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20 VP_TP2_HANG_DIAG=$VP_DIR/g3/hang_diag.sh
export ARMS="pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_s1 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s1 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s2 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s3 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s4 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s5 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_s2 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s6 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s7 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s8 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s9 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s10 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_s3 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s11 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s12 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s13 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_cg1_s14 pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_poff_s4"
bash $VP_DIR/jsrvm2.job.sh
echo "== mg_p2pc done $(date -Is)"
