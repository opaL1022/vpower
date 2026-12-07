#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=400G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=01:15:00
#SBATCH --no-requeue
# P2 section 46: BWA-TP2 v1 step 2 = fixed-rung short TP2 runs (src/pyhook47, wrapper jsrv52 knob _kd).
# Origin = PRIO + NCCL_CGA_CLUSTER_SIZE=1 (_cg1). Two TP2 slots at once, each on its own GPU pair and its own 10 CPUs:
#   slot A GPU 0-1, wl a: _kdFY1 _kdFY4 _kdFpm85 _kdFpm55 _kdM2b
#   slot B GPU 2-3, wl a: _kdFY2 _kdFpmoe _kdFpm70 _kdFpm40, then wl c: _kdM2b
# Short: a rates 16 24 x 300 req, c rates 4 6 x 150 req, solo 16. Controller SLO = 988825's TP2 mixed solo (BWA_SLO_REF).
# Safety exits on: a rank mismatch or a 60 s hang kills that server.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "== mg_bwa2s $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $VP_DIR/pyhook47/*.py $VP_DIR/jsrv52.job.sh $VP_DIR/jsrvm2.job.sh $VP_DIR/pyhook44/bwa_ctrl16.py | sed "s#$HOME#~#g; s/^/   /"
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
export TP=2 HOOK=pyhook47 JSRV=jsrv52.job.sh
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=3000 BTO=900 LPCHECK=0 NSOLO=16
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20 VP_TP2_HANG_DIAG=$VP_DIR/g3/hang_diag.sh
P=pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC
run() {   # run <slot> <gpus> <cpus> <wl> <arm suffixes>
  if [ $4 = a ]; then r="16 24"; n=300; t=26.1; f=245; else r="4 6"; n=150; t=27.2; f=831; fi
  local arms=""; for s in $5; do arms="$arms ${P}_${s}_cg1"; done
  echo "== slot $1 wl $4 start $(date +%T) arms$arms"
  CUDA_VISIBLE_DEVICES=$2 SUBID=_$1 TAG=bw2s WLS=$4 RATES_a="$r" RATES_c="$r" NREQ=$n ARMS="$arms" \
    BWA_SLO_TPOT=$t BWA_SLO_TTFT=$f BWA_SLO_REF=$VP_DIR/mgg4${4}1_988825_A/mixed4096_p256.solo.json \
    taskset -c $3 bash $VP_DIR/jsrvm2.job.sh
  echo "== slot $1 wl $4 done rc=$? $(date +%T)"
}
( run A 0,1 $SA a "kdFY1 kdFY4 kdFpm85 kdFpm55 kdM2b" ) > $VP_DIR/bw2s_${SLURM_JOB_ID}_A.out 2>&1 &
PA=$!
( run B 2,3 $SB a "kdFY2 kdFpmoe kdFpm70 kdFpm40"; run B 2,3 $SB c "kdM2b" ) > $VP_DIR/bw2s_${SLURM_JOB_ID}_B.out 2>&1 &
PB=$!
wait $PA; echo "   slot A rc=$? $(date +%T)"
wait $PB; echo "   slot B rc=$? $(date +%T)"
grep -ah " rc=\|FATAL\|skipping" $VP_DIR/bw2s_${SLURM_JOB_ID}_[AB].out | cut -c1-200
echo "== mg_bwa2s done $(date -Is)"
