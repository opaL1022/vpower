#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
# PRIO deadlock microbench v3 (pd/MULTIGPU_P2_DESIGN.md section 35, rerun v3b section 37: warm-up + EAGER): GPC map, then "can a cluster-4 NCCL-like kernel
# be placed next to a CA-like spinner that leaves only scattered SMs free", then the cuGraphLaunch / cuEventCreate
# lock link. One GPU, no SGLang, standalone binary pq3. Every sub-run wrapped in timeout; one JSON line each.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
D=$VP_DIR/pq
OUT="${OUT:-$VP_DIR/mgpq3b_${SLURM_JOB_ID:-x}}"
mkdir -p "$OUT" && chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export TMPDIR="$OUT/tmp"; mkdir -p "$TMPDIR"
export CUDA_DEVICE_MAX_CONNECTIONS=8 CUDA_MODULE_LOADING=EAGER
echo "== mg_pq3b CUDA_MODULE_LOADING=$CUDA_MODULE_LOADING $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $D/pq3.cu $D/pq3 $D/pq3_plan.py | sed "s#$HOME#~#g; s/^/   /"
nvidia-smi --query-gpu=name,uuid,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu --format=csv | tee $OUT/health.csv
/usr/local/cuda/bin/cuobjdump -res-usage $D/pq3 2>&1 | grep -A1 -E "k_ncclish|k_spin_sel|k_small" > $OUT/resusage.txt
run() { timeout 60 $D/pq3 "$@" >> $OUT/pq3.jsonl 2>> $OUT/pq3.err; echo "rc=$? $* $(date +%T)" | tee -a $OUT/pq3.rc; }
# 1. GPC map
for K in 16 8 4 2; do run map $K 3; done
# observed CA-side free sets from the 9 hang dumps (results/mg/*/…hang.cudagdb.txt)
cat > $OUT/observed.json <<'EOF'
[[112,113,124,126],[31,93,106,107],[106,107,124,126],[98,99,113,121,123],[108,109,124,126],[6,10,11,17,22,23],[106,107,124,125],[96,110,111,117,119,121,123],[96,97,110,113,115,117,119,121,123]]
EOF
$PY $D/pq3_plan.py $OUT/pq3.jsonl $OUT/observed.json | tee $OUT/plan.json
SCAT=$($PY -c "import json;print(json.load(open('$OUT/plan.json'))['SCAT'])")
GRP4=$($PY -c "import json;print(json.load(open('$OUT/plan.json'))['GRP4'])")
echo "SCAT=$SCAT GRP4=$GRP4" | tee -a $OUT/pq3.rc
[ -n "$SCAT" ] || SCAT=98,99,113,121,123
[ -n "$GRP4" ] || GRP4=0,1,2,3
# 2. shape arms (spinner 2000 ms)
for r in 1 2 3; do run shape $SCAT nccl4 2000 S1_scat_c4 $r; done
for r in 1 2 3; do run shape $SCAT nccl1 2000 S2_scat_c1 $r; done
for r in 1 2 3; do run shape $GRP4 nccl4 2000 S3_grp4_c4 $r; done
for r in 1 2 3; do run shape none small 2000 S4_none_small $r; done
for r in 1 2 3; do run shape none nccl1 2000 S5_none_c1 $r; done
run shape none nccl4 2000 S6_none_c4 1
i=0; for s in $($PY -c "import json;print(' '.join(','.join(map(str,x)) for x in json.load(open('$OUT/observed.json'))))"); do
  i=$((i+1)); run shape $s nccl4 2000 S7_obs$i 1; done
# 3. lock link (spinner 3000 ms on S, P thread floods cuGraphLaunch of a 32-kernel graph, E thread cuEventCreate every 1 ms)
run lock 3000 32 L1_nk32 1

nvidia-smi --query-gpu=name,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu --format=csv | tee -a $OUT/health.csv
echo "== mg_pq3b done $(date -Is)"
