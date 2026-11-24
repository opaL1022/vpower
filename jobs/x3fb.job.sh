#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010
#SBATCH --time=00:29:00
#SBATCH --no-requeue
# X3 (cont.): build vPower FA3 variants (stock sgl-attn f89bc23 + src/pd/fa3vp/apply_vp.py, macro-gated) on a compute
# node. Base objects are shared; only the bf16 paged decode TU is compiled once per variant. Resumable: existing .o kept.
# env: VARIANTS="A B C D E" (see VFLAGS below), JOBS (default 4)
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"; FV=$VP_DIR/fa3vp; SRC=$VP_DIR/fa3src; H=$SRC/hopper
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
CUT=$R/cache/cutlass-src; SGLK=$R/cache/sglang-v0519-src/kernels/aot
JOBS=${JOBS:-4}
echo "== node $(hostname) $(date -Is)"
source /etc/profile.d/lmod.sh 2>/dev/null; module load gcc/13.2 2>&1 | tail -1
export PATH=/usr/local/cuda/bin:$PATH
g++ --version | head -1; nvcc --version | tail -1
mkdir -p $FV/obj $FV/lib; chmod 700 $FV
if [ ! -f $FV/applied.stamp ]; then $PY $VP_DIR/pd/fa3vp/apply_vp.py $H && touch $FV/applied.stamp || { echo "apply failed"; exit 1; }; fi
sed "s/TORCH_LIBRARY_FRAGMENT(sgl_kernel, m)/TORCH_LIBRARY_FRAGMENT(sgl_kernel_vp, m)/" $SGLK/csrc/flash_extension.cc > $FV/flash_extension_vp.cc
grep -c "sgl_kernel_vp, m" $FV/flash_extension_vp.cc
TI="$($PY -c 'import torch.utils.cpp_extension as e; print(" ".join("-I"+p for p in e.include_paths()))')"
PI="$($PY -c 'import sysconfig; print("-I"+sysconfig.get_paths()["include"])')"
TL="$($PY -c 'import torch,os; print(os.path.join(os.path.dirname(torch.__file__),"lib"))')"
INC="-I$H -I$CUT/include -I$CUT/tools/util/include -I$SGLK/include -I$SGLK/csrc $TI $PI"
BASE="-DNDEBUG -DOPERATOR_NAMESPACE=sgl-kernel -O3 -Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -std=c++17 -DCUTE_USE_PACKED_TUPLE=1 -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 -DCUTLASS_VERSIONS_GENERATED -DCUTLASS_TEST_LEVEL=0 -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math -DFLASHATTENTION_DISABLE_BACKWARD -DFLASHATTENTION_DISABLE_DROPOUT -DFLASHATTENTION_DISABLE_UNEVEN_K -DFLASHATTENTION_VARLEN_ONLY -DFLASHATTENTION_DISABLE_SM8x -DFLASHATTENTION_DISABLE_SPARSE_MASK -DFLASHATTENTION_DISABLE_HDIM64 -DFLASHATTENTION_DISABLE_HDIM96 -DFLASHATTENTION_DISABLE_HDIM192 -DFLASHATTENTION_DISABLE_HDIM256 -DFLASHATTENTION_DISABLE_FP16 -DFLASHATTENTION_DISABLE_FP8 -DFLASHATTENTION_DISABLE_SOFTCAP -DFLASHATTENTION_DISABLE_LOCAL -DFLASHATTENTION_DISABLE_CLUSTER"
declare -A VFLAGS=(
  [A]=""
  [B]="-DVP_FA3_STAGES=3"
  [C]="-DVP_FA3_STAGES=4 -DVP_FA3_BLOCKN=64"
  [D]="-DVP_FA3_MINB=2 -DVP_FA3_BLOCKN=64"
  [E]="-DVP_FA3_MINB=2 -DVP_FA3_BLOCKN=64 -DVP_FA3_STAGES=3"
  [F]="-DVP_FA3_MINB=2 -DVP_FA3_BLOCKN=64 -DVP_FA3_LOAD_REG=56 -DVP_FA3_MMA_REG=192"
  [G]="-DVP_FA3_STAGES=3 -DVP_FA3_BLOCKN=64"
  [H]="-DVP_FA3_BLOCKN=192"
  [I]="-DVP_FA3_MINB=2 -DVP_FA3_BLOCKN=96"
  [J]="-DVP_FA3_MINB=2 -DVP_FA3_BLOCKN=96 -DVP_FA3_LOAD_REG=56 -DVP_FA3_MMA_REG=192"
  [K]="-DVP_FA3_BLOCKN=160"
)
UNITS="$H/instantiations/flash_fwd_hdim128_bf16_sm90.cu $H/instantiations/flash_fwd_hdim128_bf16_packgqa_sm90.cu $H/instantiations/flash_fwd_hdim128_bf16_split_sm90.cu $H/instantiations/flash_fwd_hdim128_bf16_paged_split_sm90.cu $H/flash_api.cpp $H/flash_prepare_scheduler.cu $H/flash_fwd_combine.cu $FV/flash_extension_vp.cc"
tasks=()
for u in $UNITS; do tasks+=("$u|$FV/obj/$(basename $u).o|"); done
for v in ${VARIANTS:-A B C D E}; do tasks+=("$H/instantiations/flash_fwd_hdim128_bf16_paged_sm90.cu|$FV/obj/paged_$v.o|${VFLAGS[$v]}"); done
pids=(); n=0; fails=0
for t in "${tasks[@]}"; do
  IFS='|' read -r src obj extra <<< "$t"
  [ -s "$obj" ] && continue
  ( s=$(date +%s); nvcc -c "$src" -o "$obj.tmp" $INC $BASE $extra -Xptxas -v > "$obj.log" 2>&1 && mv "$obj.tmp" "$obj"; rc=$?; echo "   $(basename $obj) rc=$rc $(( $(date +%s) - s ))s" ) &
  pids+=($!); n=$((n+1))
  if [ ${#pids[@]} -ge $JOBS ]; then wait ${pids[0]}; pids=("${pids[@]:1}"); fi
done
for p in "${pids[@]}"; do wait $p; done
echo "== link $(date +%T)"
for v in ${VARIANTS:-A B C D E}; do
  base=(); for u in $UNITS; do base+=("$FV/obj/$(basename $u).o"); done
  ok=1; for o in "${base[@]}" "$FV/obj/paged_$v.o"; do [ -s "$o" ] || ok=0; done
  if [ $ok = 1 ]; then
    nvcc -shared -o $FV/lib/vp_$v.so "${base[@]}" $FV/obj/paged_$v.o -L"$TL" -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart -lcuda -Xlinker -rpath -Xlinker "$TL" && echo "   vp_$v.so ok"
  else echo "   vp_$v.so: missing objects"; fi
done
grep -hE "error|spill|registers" $FV/obj/paged_*.o.log | grep -E "error|device_kernel.*Flash|bytes spill" | sort | uniq -c | head -30
ls -la $FV/lib
echo "== done $(date -Is)"
