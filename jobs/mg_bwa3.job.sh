#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=02:50:00
#SBATCH --no-requeue
# P2 section 49: BWA-TP2 v1 step 3 serving. ONE TP2 slot (one GPU pair, its 10 CPUs) runs all three arms in sequence, so every
# arm sees the same node and GPU pair (the 988825 cross-pair confound): mixed (reference, SLO source), PRIO + cluster 1, BWA-TP2
# (M2b, own mark). Workloads as gate 4: (a) 8..32 x 1000, (c) 2..8 x 600; solo 64. Hook pyhook47 on every arm (probe on).
# Scored offline (local copy) by src/pd/mg_gate5.py. Safety exits on: a rank mismatch or a 60 s hang kills that server.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "== mg_bwa3 $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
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
  SUBID=_S TAG=bw3s WLS=$wl RATES_a="$r" RATES_c="$r" NREQ=$n ARMS="mixed4096_p256 ${P}_cg1 ${P}_kdM2b_cg1" \
    BWA_SLO_TPOT=$t BWA_SLO_TTFT=$f BWA_SLO_REF=$VP_DIR/bw3s${wl}1_${SLURM_JOB_ID}_S/mixed4096_p256.solo.json \
    bash $VP_DIR/jsrvm2.job.sh > $VP_DIR/bw3s_${SLURM_JOB_ID}_$wl.out 2>&1
  echo "== wl $wl done rc=$? $(date +%T)"
  grep -ah " rc=\|FATAL\|skipping\|controller SLO" $VP_DIR/bw3s_${SLURM_JOB_ID}_$wl.out | cut -c1-200
done
echo "== mg_bwa3 done $(date -Is)"
