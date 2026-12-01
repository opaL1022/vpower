#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn009,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH -J yk6
# One process (two streams) vs two processes under MPS (pre-registration in pd/MEASURE.md "一個 process 對兩個 process（MPS）").
# src/pd/mps_bench.py coord: per rep one session without MPS (C1/C0/T1 + solo) and one with a user MPS daemon
# (C1m/M1/M0/M1lo + solo), order alternating per rep; workers are long-lived processes pinned to separate cores.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/yk6_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp" YK_LIB=$OUT/yld_k.so PYTHONPATH=$VP_DIR/pd
NODE=$(hostname)
echo "== node $NODE $(date -Is)"
G=${CUDA_VISIBLE_DEVICES:-0}
echo "== CUDA_VISIBLE_DEVICES=$G"
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,uuid,driver_version,compute_mode,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 (0x80 = HW power brake) -> exit 3"; exit 3; fi
H2=$(LOAD_S=20 timeout 150 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
GM=$(echo "$H2" | cut -d, -f5)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health2: $H2  ref_ms $REF"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
( cd $VP_DIR/pd && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_k.cu -lcuda -o $OUT/yld_k.so > $OUT/yk_build.log 2>&1 ); echo "== yld_k.so rc=$?"
[ -s $OUT/yld_k.so ] || { tail -20 $OUT/yk_build.log; exit 4; }
# private MPS base under /tmp/$USER (rules: umask 077, not a symlink, owned by me, 700; unique per run via mktemp)
mkdir -p /tmp/$USER 2>/dev/null
if [ -L /tmp/$USER ] || [ "$(stat -c %U /tmp/$USER)" != "$USER" ]; then echo "/tmp/$USER is a symlink or not mine -> exit 5"; exit 5; fi
chmod 700 /tmp/$USER
MPS_BASE=$(mktemp -d /tmp/$USER/mb.XXXXXX) || { echo "mktemp failed"; exit 5; }
ls -ld /tmp/$USER $MPS_BASE
echo "== nvidia-cuda-mps-control: $(which nvidia-cuda-mps-control)"
echo "== mps_bench $(date +%T)"
MPS_BASE=$MPS_BASE MB_REPS=${MB_REPS:-3} MB_BUDGET_S=${MB_BUDGET_S:-330} timeout 450 $PY $VP_DIR/pd/mps_bench.py coord --out $OUT > $OUT/mb.log 2>&1
echo "   rc=$? arms $(grep -c '^arm' $OUT/mb.log)"
grep -vE "^arm" $OUT/mb.log | cut -c1-400 | sed 's/^/   /' | head -80
# make sure no daemon of ours is left behind
pgrep -u $(id -u) -f nvidia-cuda-mps > /dev/null && { echo "   leftover MPS process -> quit"; for d in $MPS_BASE/s*; do CUDA_MPS_PIPE_DIRECTORY=$d/pipe nvidia-cuda-mps-control <<< quit; done; sleep 2; }
$PY $VP_DIR/pd/mps_an.py $OUT > $OUT/mb_an.txt 2>&1; echo "== an rc=$?"
rm -rf $OUT/tmp $MPS_BASE
du -sh $OUT
echo "== done $(date -Is)"
