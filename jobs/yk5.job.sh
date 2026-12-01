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
#SBATCH -J yk5
# Job 2 of the decode-side interference-tolerance microbench (amended pre-registration in pd/MEASURE.md): chase start fix,
# victims timed as CUDA graphs, MoE inplace fix, pmoe primary load, pstr resized to ~1.8 TB/s, duty fixed 40/60 (job 1 pilot).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/yk5_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so YK_LIB=$OUT/yld_k.so VP_V6_LIB=$OUT/x3_v6.so PYTHONPATH=$VP_DIR/pd
NODE=$(hostname)
echo "== node $NODE $(date -Is)"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 (0x80 = HW power brake) -> exit 3"; exit 3; fi
H2=$(LOAD_S=20 timeout 150 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
GM=$(echo "$H2" | cut -d, -f5)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health2: $H2  ref_ms $REF"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
( cd $VP_DIR/pd && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_k.cu -lcuda -o $OUT/yld_k.so > $OUT/yk_build.log 2>&1 ) &
B1=$!
( cd $VP_DIR/pd && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -lcuda -o $OUT/x3_v6.so > $OUT/v6_build.log 2>&1 ) &
B2=$!
wait $B1; echo "== yld_k.so rc=$?"; wait $B2; echo "== x3_v6.so rc=$?"
[ -s $OUT/yld_k.so ] || { cat $OUT/yk_build.log | tail -20; exit 4; }
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 500 > $OUT/gpu.csv 2>&1 &
SMI=$!
echo "== yld_lat $(date +%T)"
YT_LOADS=pmoe,gemm,pstr YT_PSTR_GBS=1800 YT_PILOT=0 YT_DUTY=40,60 YT_SECS=1.0 YT_SECS_ALONE=0.6 YT_REPS=2 YT_BUDGET_S=${YT_BUDGET_S:-420} timeout 600 $PY $VP_DIR/pd/yld_lat.py --out $OUT > $OUT/ylat.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/ylat.log)"
grep -E "^green|^load|^victim|^v6_|^decode|^deep|^spin|^setup|^pilot|^==|done|Traceback|Error|FAILED" $OUT/ylat.log | cut -c1-300 | sed 's/^/   /'
kill $SMI 2>/dev/null
$PY $VP_DIR/pd/yld_lat_an.py $OUT > $OUT/ylat_an.txt 2>&1; echo "== an rc=$?"
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
