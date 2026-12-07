#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=03:20:00
#SBATCH --no-requeue
# P2 section 51: structural fix retest. ONE TP2 slot (one GPU pair, its 10 CPUs) runs every arm in sequence:
#   part 1 (a)(c) as gate 4: mixed, PRIO + fix, BWA-TP2 + fix; fix = _pn (P group all-reduce via NCCL) + _dcap (D CA grid
#   <= SMs - NCCL_MAX_CTAS=24) + _cg1 (NCCL_CGA_CLUSTER_SIZE=1).
#   part 2 hang stress (probe on): each PD arm restarted once, (a) r28 r32 x 3 (labels 28 / 28.0 / 28.00 keep the result files apart) x 1000.
# Scored offline by src/pd/mg_gate5.py <dir> <job> bw4s _pn_dcap_cg1 (part 1); part 2: hang / rc per run.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "== mg_bwa4 $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $VP_DIR/pyhook47/*.py $VP_DIR/pyhook47/*.cu $VP_DIR/jsrv52.job.sh $VP_DIR/jsrvm2.job.sh $VP_DIR/pyhook44/bwa_ctrl16.py | sed "s#$HOME#~#g; s/^/   /"
nvidia-smi --query-gpu=index,clocks_event_reasons.active,temperature.gpu,power.draw --format=csv,noheader | sed 's/^/   idle: /'
export TP=2 HOOK=pyhook47 JSRV=jsrv52.job.sh
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=3000 BTO=900 LPCHECK=0 NSOLO=64
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20 VP_TP2_HANG_DIAG=$VP_DIR/g3/hang_diag.sh
P=pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC
for wl in a c; do
  if [ $wl = a ]; then r="8 12 16 20 24 28 32"; n=1000; t=26.1; f=245; else r="2 3 4 5 6 7 8"; n=600; t=27.2; f=831; fi
  echo "== wl $wl start $(date +%T)"
  # controller SLO = this job's own TP2 mixed solo of the workload (= the scorer's SLO); env values are the 988825 fallback
  SUBID=_S TAG=bw4s WLS=$wl RATES_a="$r" RATES_c="$r" NREQ=$n ARMS="mixed4096_p256 ${P}_pn_dcap_cg1 ${P}_kdM2b_pn_dcap_cg1" \
    BWA_SLO_TPOT=$t BWA_SLO_TTFT=$f BWA_SLO_REF=$VP_DIR/bw4s${wl}1_${SLURM_JOB_ID}_S/mixed4096_p256.solo.json \
    bash $VP_DIR/jsrvm2.job.sh > $VP_DIR/bw4s_${SLURM_JOB_ID}_$wl.out 2>&1
  echo "== wl $wl done rc=$? $(date +%T)"
  grep -ah " rc=\|FATAL\|skipping\|controller SLO" $VP_DIR/bw4s_${SLURM_JOB_ID}_$wl.out | cut -c1-200
done
echo "== stress start $(date +%T)"
SUBID=_S TAG=bw4x WLS=a RATES_a="28 32 28.0 32.0 28.00 32.00" NREQ=1000 NSOLO=16 ARMS="${P}_pn_dcap_cg1 ${P}_kdM2b_pn_dcap_cg1" \
  BWA_SLO_TPOT=26.1 BWA_SLO_TTFT=245 BWA_SLO_REF=$VP_DIR/bw4sa1_${SLURM_JOB_ID}_S/mixed4096_p256.solo.json \
  bash $VP_DIR/jsrvm2.job.sh > $VP_DIR/bw4x_${SLURM_JOB_ID}_a.out 2>&1
echo "== stress done rc=$? $(date +%T)"
grep -ah " rc=\|FATAL\|skipping" $VP_DIR/bw4x_${SLURM_JOB_ID}_a.out | cut -c1-200
grep -al "] HANG:" $VP_DIR/bw4[sx]?1_${SLURM_JOB_ID}_S/*.server.log | sed "s#^#   HANG in #"
echo "== mg_bwa4 done $(date -Is)"
