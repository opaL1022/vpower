#!/bin/bash
# build_cuda.sh -- llama.cpp 5157172 (CUDA, sm70, Release) on art: llama-server + libllama/libggml only. No set -e/-u (policy).
umask 077
echo "job $SLURM_JOB_ID on $(hostname) start $(date -Is)"
export PYTHONUSERBASE=$HOME/vpower/pyuser
export PATH=$HOME/vpower/pyuser/bin:/usr/local/cuda/bin:$PATH
S=$HOME/vpower/src/llama.cpp; B=$HOME/vpower/build/cuda
mkdir -p $B
cmake -S $S -B $B -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc > $B/configure.log 2>&1 || { echo configure failed; tail -30 $B/configure.log; exit 1; }
cmake --build $B --target llama-server -j ${SLURM_CPUS_PER_TASK:-16} > $B/build.log 2>&1 || { echo build failed; grep -n "error" $B/build.log | head -30; tail -20 $B/build.log; exit 1; }
ls -la $B/bin
sha256sum $B/bin/llama-server $B/bin/*.so* 2>/dev/null
echo "end $(date -Is)"
