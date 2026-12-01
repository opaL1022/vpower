#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn009,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH -J yk2
# Direction 2 (per-phase L2 policy): src/pd/yld_l2.py on green contexts (decode 40 SM / prefill 92 SM), then ncu of
# the prefill kernels alone (L2 hit rate, DRAM bytes).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/yk2_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so YK_LIB=$OUT/yld_k.so
NODE=$(hostname)
echo "== node $NODE $(date -Is)"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
H2=$(LOAD_S=20 timeout 150 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
GM=$(echo "$H2" | cut -d, -f5)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health2: $H2  ref_ms $REF"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
( cd $VP_DIR/pd && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_k.cu -lcuda -o $OUT/yld_k.so > $OUT/yk_build.log 2>&1 ); echo "== yld_k.so rc=$?"
[ -s $OUT/yld_k.so ] || exit 4
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 500 > $OUT/gpu.csv 2>&1 &
SMI=$!
echo "== yld_l2 $(date +%T)"
timeout 700 $PY $VP_DIR/pd/yld_l2.py --out $OUT > $OUT/yl2.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/yl2.log)"
grep -E "^green|^L2|^streamer|Traceback|Error" $OUT/yl2.log | cut -c1-300 | sed 's/^/   /'
kill $SMI 2>/dev/null
echo "== ncu $(date +%T)"
NR=""; for p in "reuse|base" "reuse|evl" "fa3p|base" "gemm|base"; do NR="$NR --nvtx-include $p/"; done
YL_NCU=1 timeout 300 ncu --nvtx $NR --metrics lts__t_sector_hit_rate.pct,dram__bytes_read.sum,lts__t_sectors_op_read.sum,gpu__time_duration.sum \
  --csv --page raw --log-file $OUT/ncu_pre.csv $PY $VP_DIR/pd/yld_l2.py --out $OUT > $OUT/ncu_pre.out 2>&1; echo "   rc=$?"
grep -c '"' $OUT/ncu_pre.csv
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
