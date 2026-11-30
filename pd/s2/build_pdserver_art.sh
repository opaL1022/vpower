#!/bin/bash
# build pdserver on art against the CUDA build of llama.cpp 5157172 (same flags as build_pdserver.sh). No set -e/-u.
umask 077
cd ~/vpower/pd || exit 1
L=~/vpower/src/llama.cpp; LB=~/vpower/build/cuda/bin
mkdir -p build
if [ ! -f build/httplib.o ]; then
  g++ -O2 -std=c++17 -fPIC -w -DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576 -DCPPHTTPLIB_LISTEN_BACKLOG=512 \
      -DCPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768 -DCPPHTTPLIB_TCP_NODELAY=1 -I$L/vendor/cpp-httplib \
      -c $L/vendor/cpp-httplib/httplib.cpp -o build/httplib.o || { echo "httplib build failed"; exit 1; }
fi
g++ -O2 -std=c++17 -Wall -Wno-sign-compare -DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576 -DCPPHTTPLIB_LISTEN_BACKLOG=512 \
    -DCPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768 -DCPPHTTPLIB_TCP_NODELAY=1 \
    -I$L/include -I$L/ggml/include -I$L/vendor/cpp-httplib -I$L/vendor \
    pdserver.cpp build/httplib.o -o pdserver -L$LB -lllama -lggml -lggml-base -lpthread \
    -Wl,-rpath,$LB || { echo "pdserver build failed"; exit 1; }
sha256sum pdserver pdserver.cpp
echo built
