# cmp4_env.sh -- shared settings of the 4-GPU comparison jobs (pd/MULTIGPU_4GPU_COMPARE.md section 4.1); sourced by cmp4_j{0,1,2}.job.sh.
# BWA S arms: controller SLO = M's own solo in the same run dir (BWA_SLO_REF, set per call; M runs first); BWA_SLO_TPOT/TTFT
#   = the 990023 per-workload env fallbacks ((a) 26.1/245, (c) and ph 27.2/831).
# S_ARM (required): the same-GPU PD shipping config decided by section 51 (job 990023), WITHOUT the x2 prefix.
# DRYRUN=1: no GPU work anywhere (jsrv53 prints every arm's env / server / router / bench lines and checks referenced files).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ "${DRYRUN:-0}" = 1 ] && export SLURM_JOB_ID=${SLURM_JOB_ID:-99$$}   # numeric (jsrv port arithmetic); never an existing job's dir
[ -n "${S_ARM:-}" ] || { echo "FATAL: S_ARM unset (section 51 decides it)"; exit 2; }
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export TP=2 HOOK=${HOOK:-pyhook47} JSRV=jsrv53.job.sh
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=${SRV_TO:-3600} BTO=${BTO:-900} LPCHECK=0 NSOLO=64 KEEPTEXT=1 GPU_LMS=200
export SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"
export VP_TP2_CHECK_EXIT=1 VP_TP2_HANG_EXIT=1 VP_TP2_REPORT_S=20 VP_TP2_HANG_DIAG=$VP_DIR/g3/hang_diag.sh
# J0 decision (990156 / 990277): UCX default picked rc_mlx5 (no cuda_ipc rows); the registered fallback gives cuda_ipc zero-copy
# GPU0->2 / GPU1->3 with the same r32 result (TTFT p50 98.9 vs 102.8 ms, v1 0.97 / k=3 0.99 both) -> fallback for the D arm from J1 on.
export XPD_UCX_TLS=${XPD_UCX_TLS:-cuda_ipc,cuda_copy,sm,self,tcp}
# client CPUs (after J2 990764: router + bench on 2 shared CPUs hit 100% with 1024-token streams): 6 client CPUs = router 4 +
# bench_serving 2, on the NUMA node holding most of the job's CPUs; jobs ask for 24 CPUs so the servers keep their 18.
export CLI_N=${CLI_N:-7} RTR_N=${RTR_N:-3} NCLI=${NCLI:-4}   # 9.5: router 3 CPUs + 4 bench clients on 4 CPUs (one arrival process dealt round robin)
export ROUTER_FLAGS="--policy round_robin --disable-retries --disable-circuit-breaker"
ARM_M=x2mixed4096_p256; ARM_S=x2$S_ARM; ARM_D=xpd_p256; ARM_MP=x2mixed4096_p256_s2
echo "== $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES DRYRUN=${DRYRUN:-0} arms M=$ARM_M S=$ARM_S D=$ARM_D"
md5sum $VP_DIR/$HOOK/*.py $VP_DIR/jsrv53.job.sh $VP_DIR/clienthook53/sitecustomize.py $VP_DIR/pd/mg_cmp4.py 2>&1 | sed "s#$HOME#~#g; s#/work/$USER#/work/\$USER#g; s/^/   /"
if [ "${DRYRUN:-0}" != 1 ]; then
  nvidia-smi --query-gpu=index,clocks_event_reasons.active,temperature.gpu,power.draw --format=csv,noheader | sed 's/^/   idle: /'
  df -h /work/$USER | tail -1 | sed 's/^/   work: /'
fi
