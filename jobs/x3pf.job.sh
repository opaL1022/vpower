#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
# X3 (cont. 10) item 1: L2-prefetch microbench (x3pf.cu): readers with a small TMA window read what the same thread /
# a producer warp / k dedicated SMs prefetched into L2; 40 / 48 / 132 SM; optional 8-SM streaming interference.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x3pf_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
BIN=${X3BIN:-$VP_DIR/pd/x3bw2}
NODE=$(hostname)
echo "== node $NODE $(date -Is) bin $BIN"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
H=$(timeout 200 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
GM=$(echo "$H" | cut -d, -f5); CK=$(echo "$H" | cut -d, -f6)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health2: $H  ref_ms $REF  (60 s load clock ${CK} MHz, record only: every node power-caps ~1,450 MHz under this load)"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
echo "$(date +%F),$NODE,$G,$RS,,,${GM},$REF,$OK,$SLURM_JOB_ID,$CK" >> $OUT/node_health_row.csv
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
echo "== build x3pf $(date +%T)"
( cd $VP_DIR/pd && nvcc -O3 -arch=sm_90a -std=c++17 x3pf.cu -lcuda -o $OUT/x3pf > $OUT/build.log 2>&1 ); echo "   rc=$?"; grep -E "error" $OUT/build.log | head -5
[ -x $OUT/x3pf ] && [ "${DO_ALL:-1}" = 1 ] && { timeout ${PF_TO:-900} $OUT/x3pf ${PF_ARGS:-all} > $OUT/x3pf.csv 2> $OUT/x3pf.err; echo "   run rc=$? rows $(wc -l < $OUT/x3pf.csv)"; tail -3 $OUT/x3pf.err; }
[ -x $OUT/x3pf ] && [ "${DO_PDL:-0}" = 1 ] && { timeout 600 $OUT/x3pf pdl > $OUT/x3pdl.csv 2> $OUT/x3pdl.err; echo "   pdl rc=$? rows $(wc -l < $OUT/x3pdl.csv)"; tail -3 $OUT/x3pdl.err; }
[ -x $OUT/x3pf ] && [ "${DO_MOE:-0}" = 1 ] && { timeout 600 $OUT/x3pf moe > $OUT/x3moe.csv 2> $OUT/x3moe.err; echo "   moe rc=$? rows $(wc -l < $OUT/x3moe.csv)"; tail -3 $OUT/x3moe.err; }
[ -x $OUT/x3pf ] && [ "${DO_ISS:-0}" = 1 ] && { timeout 600 $OUT/x3pf iss > $OUT/x3iss.csv 2> $OUT/x3iss.err; echo "   iss rc=$? rows $(wc -l < $OUT/x3iss.csv)"; tail -3 $OUT/x3iss.err; }
if [ "${DO_MG:-0}" = 1 ]; then
  ( cd $VP_DIR/pd && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC -Xptxas -v x3_moegemv.cu -lcuda -o $OUT/x3_moegemv.so > $OUT/mg_build.log 2>&1 ); echo "   mg build rc=$?"
  grep -E "error|spill|Used" $OUT/mg_build.log | sort | uniq -c | head -8 | sed 's/^/   /'
  export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x3 VP_GC_LIB=$VP_DIR/vp_gc.so
  MG_LIB=$OUT/x3_moegemv.so PYTHONPATH=$VP_DIR/pd timeout 600 $PY $VP_DIR/pd/x3_moegemv.py --out $OUT > $OUT/mg.log 2>&1; echo "   mg rc=$?"
  grep -E "^\{|valid|Traceback|Error" $OUT/mg.log | cut -c1-330 | sed 's/^/   /'
fi
if [ "${DO_DRAIN:-0}" = 1 ]; then
  ( cd $VP_DIR/pd && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -lcuda -o $OUT/x3_v6.so > $OUT/v6_build.log 2>&1 ); echo "   v6 build rc=$?"
  export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x3 VP_GC_LIB=$VP_DIR/vp_gc.so
  VP_V6_LIB=$OUT/x3_v6.so PYTHONPATH=$VP_DIR/pd timeout 600 $PY $VP_DIR/pd/x3_drain.py --out $OUT > $OUT/drain.log 2>&1; echo "   drain rc=$?"
  grep -E "^\{|failed|Traceback|Error" $OUT/drain.log | cut -c1-400 | sed 's/^/   /'
fi
if [ -n "${PF_NCU:-}" ]; then
  timeout 600 ncu --clock-control none -k regex:k_pf --metrics gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_read_lookup_hit.sum,lts__t_sector_op_read_hit_rate.pct,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum --csv --page raw --log-file $OUT/ncu.csv env $PF_NCU $OUT/x3pf all > $OUT/ncu.stdout 2>&1; echo "   ncu rc=$?"
fi
kill $SMI 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
