#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:50:00
#SBATCH --no-requeue
# Multi-GPU P2 deadlock diagnosis (pd/MULTIGPU_P2_DESIGN.md section 23): three arms in order on one GPU pair, (a) r24 r28 r32: A = PRIO pdgo as is, B = PRIO pdgo with the prefill group on pynccl (_pn), C = green ctx spread40. On a hang the probe runs g3/hang_diag.sh (nvidia-smi, py-spy --native, cuda-gdb kernels) before the watchdog exit.
# Safety exits on (VP_TP2_CHECK_EXIT / VP_TP2_HANG_EXIT): a rank mismatch or a 60 s hang kills the server instead of burning the slot.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
echo "== mg_p2dl $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $VP_DIR/pyhook46v5/*.py $VP_DIR/jsrv47.job.sh | sed "s#$HOME#~#g; s/^/   /"
export TAG=mgdl TP=2 HOOK=pyhook46v5 JSRV=jsrv47.job.sh WLS="a" RATES_a="24 28 32" NREQ=1000 NSOLO=0
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=2000 BTO=900 KEEPTEXT=0 LPCHECK=0
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20 VP_TP2_HANG_DIAG=$VP_DIR/g3/hang_diag.sh
export ARMS="pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_pn pdspread40go_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC"
bash $VP_DIR/jsrvm2.job.sh
echo "== mg_p2dl done $(date -Is)"
