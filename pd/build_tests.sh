#!/bin/bash
# build the two HIP feasibility tests on mini (run when no experiment is running: compiling loads the CPU)
umask 077
cd ~/vpower/pd || exit 1
R=/opt/rocm/core-7.11
L=~/llama.cpp
hipcc --rocm-path=$R -O2 -D__AMDGCN_WAVEFRONT_SIZE=32 --offload-arch=gfx1151 prio.hip -o prio || exit 1
hipcc --rocm-path=$R -O2 -D__AMDGCN_WAVEFRONT_SIZE=32 --offload-arch=gfx1151 -std=c++17 \
  -I$L/include -I$L/ggml/include dualctx.cpp -o dualctx \
  -L$L/build-rocm/bin -lllama -lggml -lggml-base -ldl -lpthread -rdynamic -Wl,-rpath,$L/build-rocm/bin || exit 1
echo built
