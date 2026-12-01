#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn009,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:29:00
#SBATCH --no-requeue
#SBATCH -J yk1
# Direction 1 (bounded yield): build FA3 variants Y (VP_YIELD=1) and NP (VP_NP=1) from the stock sgl-attn tarball
# (src/pd/fa3vp/apply_yld.py on top of apply_vp.py; only the bf16 paged TU is recompiled, base objects reused),
# build yld_k.so, check numerics + forced yields, then (if the checks pass) run the attention-only bench
# (src/pd/yld_bench.py) for Y (with stock / sm_margin / green-context arms) and NP. Stop on any failed check.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"; FV=$VP_DIR/fa3vp; SRC=$VP_DIR/fa3src; H=$SRC/hopper
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/yk1_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
CUT=$R/cache/cutlass-src; SGLK=$R/cache/sglang-v0519-src/kernels/aot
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

echo "== yld_k.so $(date +%T)"
( cd $VP_DIR/pd && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_k.cu -lcuda -o $OUT/yld_k.so > $OUT/yk_build.log 2>&1 ); echo "   rc=$?"; head -5 $OUT/yk_build.log
[ -s $OUT/yld_k.so ] || exit 4
cuobjdump -sass $OUT/yld_k.so | grep -E "Function|LDG" | sed -E 's/ +/ /g' | sort | uniq -c | sort -rn | head -20

echo "== FA3 build $(date +%T)"
source /etc/profile.d/lmod.sh 2>/dev/null; module load gcc/13.2 2>&1 | tail -1
g++ --version | head -1; nvcc --version | tail -1
if [ ! -f $FV/yld.stamp ]; then $PY $VP_DIR/pd/fa3vp/apply_yld.py $H && touch $FV/yld.stamp || { echo "apply_yld failed"; exit 1; }; fi
TI="$($PY -c 'import torch.utils.cpp_extension as e; print(" ".join("-I"+p for p in e.include_paths()))')"
PI="$($PY -c 'import sysconfig; print("-I"+sysconfig.get_paths()["include"])')"
TL="$($PY -c 'import torch,os; print(os.path.join(os.path.dirname(torch.__file__),"lib"))')"
INC="-I$H -I$CUT/include -I$CUT/tools/util/include -I$SGLK/include -I$SGLK/csrc $TI $PI"
BASE="-DNDEBUG -DOPERATOR_NAMESPACE=sgl-kernel -O3 -Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -std=c++17 -DCUTE_USE_PACKED_TUPLE=1 -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 -DCUTLASS_VERSIONS_GENERATED -DCUTLASS_TEST_LEVEL=0 -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math -DFLASHATTENTION_DISABLE_BACKWARD -DFLASHATTENTION_DISABLE_DROPOUT -DFLASHATTENTION_DISABLE_UNEVEN_K -DFLASHATTENTION_VARLEN_ONLY -DFLASHATTENTION_DISABLE_SM8x -DFLASHATTENTION_DISABLE_SPARSE_MASK -DFLASHATTENTION_DISABLE_HDIM64 -DFLASHATTENTION_DISABLE_HDIM96 -DFLASHATTENTION_DISABLE_HDIM192 -DFLASHATTENTION_DISABLE_HDIM256 -DFLASHATTENTION_DISABLE_FP16 -DFLASHATTENTION_DISABLE_FP8 -DFLASHATTENTION_DISABLE_SOFTCAP -DFLASHATTENTION_DISABLE_LOCAL -DFLASHATTENTION_DISABLE_CLUSTER"
UNITS="$H/instantiations/flash_fwd_hdim128_bf16_sm90.cu $H/instantiations/flash_fwd_hdim128_bf16_packgqa_sm90.cu $H/instantiations/flash_fwd_hdim128_bf16_split_sm90.cu $H/instantiations/flash_fwd_hdim128_bf16_paged_split_sm90.cu $H/flash_api.cpp $H/flash_prepare_scheduler.cu $H/flash_fwd_combine.cu $FV/flash_extension_vp.cc"
declare -A VF=( [Y]="-DVP_YIELD=1" [NP]="-DVP_NP=1" )
pids=()
for v in Y NP; do
  obj=$FV/obj/paged_$v.o; [ -s "$obj" ] && continue
  ( s=$(date +%s); nvcc -c $H/instantiations/flash_fwd_hdim128_bf16_paged_sm90.cu -o "$obj.tmp" $INC $BASE ${VF[$v]} -Xptxas -v > "$obj.log" 2>&1 && mv "$obj.tmp" "$obj"; rc=$?; echo "   paged_$v.o rc=$rc $(( $(date +%s) - s ))s" ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
for v in Y NP; do grep -E " error" $FV/obj/paged_$v.o.log | head -5; done
for v in Y NP; do
  base=(); for u in $UNITS; do base+=("$FV/obj/$(basename $u).o"); done
  ok=1; for o in "${base[@]}" "$FV/obj/paged_$v.o"; do [ -s "$o" ] || { ok=0; echo "   missing $o"; }; done
  [ $ok = 1 ] && nvcc -shared -o $FV/lib/vp_$v.so "${base[@]}" $FV/obj/paged_$v.o -L"$TL" -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart -lcuda -Xlinker -rpath -Xlinker "$TL" && echo "   vp_$v.so ok"
done
nm -D $FV/lib/vp_Y.so 2>/dev/null | grep -c vp_yield_ctrl_ptr
[ -s $FV/lib/vp_Y.so ] && [ -s $FV/lib/vp_NP.so ] || { echo "BUILD FAIL"; exit 4; }

echo "== checks $(date +%T)"
for v in Y NP; do
  timeout 300 $PY $VP_DIR/pd/yld_bench.py --out $OUT --lib $FV/lib/vp_$v.so --kind $v --check > $OUT/check_$v.log 2>&1; echo "   $v rc=$?"
  grep -E "^check|Error|error|Traceback" $OUT/check_$v.log | cut -c1-400 | sed 's/^/   /'
done
NB=$(grep -h "^check" $OUT/check_Y.log $OUT/check_NP.log | grep -cE '"vp_vs_ref_bitwise": false|"forced_bad": [1-9]|"graph_forced_bad": [1-9]')
NOK=$(grep -h "yb check done" $OUT/check_Y.log $OUT/check_NP.log | wc -l)
if [ "$NB" != 0 ] || [ "$NOK" != 2 ]; then echo "CHECK FAIL (bad $NB, done $NOK) -> stop"; exit 5; fi

echo "== bench Y $(date +%T)"
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 500 > $OUT/gpu.csv 2>&1 &
SMI=$!
timeout 720 $PY $VP_DIR/pd/yld_bench.py --out $OUT --lib $FV/lib/vp_Y.so --kind Y > $OUT/bench_Y.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/bench_Y.log)"
grep -E "Traceback|Error" $OUT/bench_Y.log | head -5
echo "== bench NP $(date +%T)"
timeout 300 $PY $VP_DIR/pd/yld_bench.py --out $OUT --lib $FV/lib/vp_NP.so --kind NP > $OUT/bench_NP.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/bench_NP.log)"
grep -E "Traceback|Error" $OUT/bench_NP.log | head -5
kill $SMI 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
