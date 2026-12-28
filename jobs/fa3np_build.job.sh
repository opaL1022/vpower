#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:25:00
#SBATCH --no-requeue
# Build two copies of sgl-attn f89bc23 (the commit SGLang 0.5.19 pins) and check them: fa3_B.so = stock source, fa3_N.so = the prefill unit with VP_NP=1
# (src/pd/fa3vp/apply_yld.py: one tile per CTA instead of a persistent grid of 132). L3 prefill runs page_size 256 with varlen q, which always selects
# pack_gqa, i.e. the unit flash_fwd_hdim128_bf16_packgqa_sm90.cu; the microbench of job 893717 rebuilt only the paged (page_size 1) unit. (Job 1148533 patched
# the unit without pack_gqa by mistake; the check below caught it. fa3_N.so now has VP_NP=1 in both units.) Existing objects are kept. No set -e / -u (HPC rule).
# Sources (public tarballs) are expected in $FN/src: sgl-flash-attn-f89bc23, cutlass-57e3cfb*, sglk/aot (flash_extension.cc and two headers of SGLang v0.5.19).
umask 077
REPO="${REPO:-$HOME/vpower}"; FN="${FN:-$HOME/vp/fa3np}"; VENV="${VENV:-/work/$USER/qwen-pd/envs/sglang-0.5.19-cu130}"; PY=$VENV/bin/python3
OUT=$FN/$SLURM_JOB_ID; mkdir -p $OUT/tmp $FN/obj $FN/lib; chmod 700 $OUT $FN; export TMPDIR=$OUT/tmp CUDA_HOME=/usr/local/cuda PATH=$VENV/bin:/usr/local/cuda/bin:$PATH
cp -p "$0" $OUT/job.sh; cp -p $REPO/src/pd/fa3np_check.py $OUT/
G=${CUDA_VISIBLE_DEVICES:-0}; RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) reasons $RS repo $(git -C $REPO rev-parse --short HEAD) dirty $(git -C $REPO status --porcelain | wc -l)"
source /etc/profile.d/lmod.sh 2>/dev/null; module load gcc/13.2 2>&1 | tail -1; g++ --version | head -1; nvcc --version | tail -1
H=$FN/hopper; if [ ! -f $FN/applied.stamp ]; then rm -rf $H; cp -r $FN/src/sgl-flash-attn-f89bc23/hopper $H && $PY -I $REPO/src/pd/fa3vp/apply_vp.py $H && $PY -I $REPO/src/pd/fa3vp/apply_yld.py $H && touch $FN/applied.stamp || { echo "patch failed"; exit 1; }; fi
CUT=$(ls -d $FN/src/cutlass-57e3cfb*); AOT=$FN/src/sglk/aot
for v in B:fb N:fn; do sed "s/TORCH_LIBRARY_FRAGMENT(sgl_kernel, m)/TORCH_LIBRARY_FRAGMENT(sgl_kernel_${v#*:}, m)/; s/^REGISTER_EXTENSION(flash_ops)//" $AOT/csrc/flash_extension.cc > $FN/ext_${v%:*}.cc; grep -c "sgl_kernel_${v#*:}, m" $FN/ext_${v%:*}.cc; done
TI="$($PY -c 'import torch.utils.cpp_extension as e; print(" ".join("-I"+p for p in e.include_paths()))')"; PI="$($PY -c 'import sysconfig; print("-I"+sysconfig.get_paths()["include"])')"
TL="$($PY -c 'import torch,os; print(os.path.join(os.path.dirname(torch.__file__),"lib"))')"
INC="-I$H -I$CUT/include -I$CUT/tools/util/include -I$AOT/include -I$AOT/csrc $TI $PI"
BASE="-DNDEBUG -DOPERATOR_NAMESPACE=sgl-kernel -O3 -Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -std=c++17 -DCUTE_USE_PACKED_TUPLE=1 -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 -DCUTLASS_VERSIONS_GENERATED -DCUTLASS_TEST_LEVEL=0 -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math -DFLASHATTENTION_DISABLE_BACKWARD -DFLASHATTENTION_DISABLE_DROPOUT -DFLASHATTENTION_DISABLE_UNEVEN_K -DFLASHATTENTION_VARLEN_ONLY -DFLASHATTENTION_DISABLE_SM8x -DFLASHATTENTION_DISABLE_SPARSE_MASK -DFLASHATTENTION_DISABLE_HDIM64 -DFLASHATTENTION_DISABLE_HDIM96 -DFLASHATTENTION_DISABLE_HDIM192 -DFLASHATTENTION_DISABLE_HDIM256 -DFLASHATTENTION_DISABLE_FP16 -DFLASHATTENTION_DISABLE_FP8 -DFLASHATTENTION_DISABLE_SOFTCAP -DFLASHATTENTION_DISABLE_LOCAL -DFLASHATTENTION_DISABLE_CLUSTER"
I=$H/instantiations; PRE=$I/flash_fwd_hdim128_bf16_sm90.cu
T=("$PRE|pre_B|" "$PRE|pre_N|-DVP_NP=1" "$I/flash_fwd_hdim128_bf16_paged_sm90.cu|paged|" "$I/flash_fwd_hdim128_bf16_packgqa_sm90.cu|packgqa_B|" "$I/flash_fwd_hdim128_bf16_packgqa_sm90.cu|packgqa_N|-DVP_NP=1" "$I/flash_fwd_hdim128_bf16_split_sm90.cu|split|" "$I/flash_fwd_hdim128_bf16_paged_split_sm90.cu|paged_split|" "$H/flash_api.cpp|api|" "$H/flash_prepare_scheduler.cu|prep|" "$H/flash_fwd_combine.cu|combine|" "$FN/ext_B.cc|ext_B|" "$FN/ext_N.cc|ext_N|")
[ -s $FN/obj/packgqa.o ] && mv $FN/obj/packgqa.o $FN/obj/packgqa_B.o
echo "== compile $(date +%T)"
for t in "${T[@]}"; do IFS='|' read -r s o x <<< "$t"; [ -s $FN/obj/$o.o ] && continue
  while [ $(jobs -rp | wc -l) -ge 8 ]; do sleep 1; done
  ( t0=$SECONDS; timeout 1200 nvcc -c "$s" -o $FN/obj/$o.tmp.o $INC $BASE $x > $FN/obj/$o.log 2>&1 && mv $FN/obj/$o.tmp.o $FN/obj/$o.o; echo "   $o rc=$? $((SECONDS - t0)) s" ) &
done; wait
grep -lE "error" $FN/obj/*.log 2>/dev/null | while read f; do echo "-- $f"; grep -E "error" $f | head -4 | cut -c1-300; done
echo "== link $(date +%T)"
for v in B N; do O=$FN/obj; nvcc -shared -o $FN/lib/fa3_$v.so $O/pre_$v.o $O/paged.o $O/packgqa_$v.o $O/split.o $O/paged_split.o $O/api.o $O/prep.o $O/combine.o $O/ext_$v.o -L"$TL" -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart -lcuda -Xlinker -rpath -Xlinker "$TL" -Xlinker -Bsymbolic; echo "   fa3_$v.so rc=$?"; done
ls -la $FN/lib | cut -c1-10,40-140; [ -s $FN/lib/fa3_B.so ] && [ -s $FN/lib/fa3_N.so ] || { echo "BUILD FAIL"; exit 4; }
echo "== check $(date +%T)"; timeout 300 $PY $OUT/fa3np_check.py $FN/lib 2>&1 | grep -v USDT | tee $OUT/check.txt | cut -c1-260; ( cd $FN/lib && md5sum *.so ) | tee $OUT/libs.md5
rm -rf $OUT/tmp; chmod -R go-rwx $FN; echo "== done $(date -Is)"
