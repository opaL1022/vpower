#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=01:30:00
#SBATCH --no-requeue
# P2 section 38: primary fix = NCCL_CGA_CLUSTER_SIZE=1 (NCCL kernels without thread-block clusters; mechanism in sections 35-37).
# Prelude: 2-GPU NCCL all-reduce latency, default vs cluster 1 (ABBA), prefill payload sizes. Then the 983918 stress design with
# probe ON: arms in order on one GPU pair, (a) r24 r28 r32 x1000, own server per repeat: A = PRIO as is (positive control,
# first and last), C = PRIO + cluster 1 (_cg1, x5). On a hang: hang_diag v2 + v7 post-hang stream/event state query.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== mg_p2c $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $VP_DIR/pyhook46v7/*.py $VP_DIR/jsrv50.job.sh $VP_DIR/pq/nccl_ar_bench.py $VP_DIR/g3/hang_diag.sh | sed "s#$HOME#~#g; s/^/   /"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
ARO=$VP_DIR/mgp2c_ar_${SLURM_JOB_ID:-x}; mkdir -p $ARO && chmod 700 $ARO
for t in def cg1 cg1 def; do
  if [ $t = cg1 ]; then e="NCCL_CGA_CLUSTER_SIZE=1"; else e="X=1"; fi
  env $e timeout 300 $PY $VP_DIR/pq/nccl_ar_bench.py $t >> $ARO/ar.jsonl 2>> $ARO/ar.err; echo "ar $t rc=$? $(date +%T)" | tee -a $ARO/ar.rc
done
export TAG=mgc TP=2 HOOK=pyhook46v7 JSRV=jsrv50.job.sh WLS="a" RATES_a="24 28 32" NREQ=1000 NSOLO=0
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=2000 BTO=900 KEEPTEXT=0 LPCHECK=0
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20 VP_TP2_HANG_DIAG=$VP_DIR/g3/hang_diag.sh
P=pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC
export ARMS="${P}_s1 ${P}_cg1_s1 ${P}_cg1_s2 ${P}_cg1_s3 ${P}_cg1_s4 ${P}_cg1_s5 ${P}_s2"
bash $VP_DIR/jsrvm2.job.sh
echo "== mg_p2c done $(date -Is)"
