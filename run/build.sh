#!/bin/bash
# Build the three small CUDA libraries and collect the BWA controller modules. Needs nvcc (CUDA 13); a GPU is not needed.
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
command -v nvcc > /dev/null || die "nvcc not found; set CUDA_HOME"
mkdir -p "$BUILD/ctrl" || die "cannot create $BUILD"
F90A="-O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC"
nvcc -O2 -arch=sm_90 -shared -Xcompiler -fPIC "$REPO/src/vp_gc.cu" -lcuda -o "$BUILD/vp_gc.so" & p1=$!
nvcc $F90A "$REPO/src/pyhook43/vp_pace.cu" -o "$BUILD/vp_pace.so" & p2=$!
nvcc $F90A "$REPO/src/pd/yld_side_k.cu" -o "$BUILD/yld_side_k.so" & p3=$!
wait $p1 || die "vp_gc.so failed"
wait $p2 || die "vp_pace.so failed"
wait $p3 || die "yld_side_k.so failed"
cp "$REPO"/src/pd/bwa_ctrl*.py "$REPO/src/pd/yld_side.py" "$REPO/src/pd/yld_place.py" "$BUILD/ctrl/" || die "copy failed"
echo "built in $BUILD"
