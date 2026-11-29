#!/bin/bash
# build pdserver on mini (only when nothing is measuring: compiling loads the CPU). No set -e / -u by policy.
umask 077
cd ~/vpower/pd || exit 1
L=~/llama.cpp
mkdir -p build
# cpp-httplib compiled with the same definitions as llama.cpp's vendor/cpp-httplib/CMakeLists.txt
if [ ! -f build/httplib.o ] || [ $L/vendor/cpp-httplib/httplib.cpp -nt build/httplib.o ]; then
  g++ -O2 -std=c++17 -fPIC -w -DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576 -DCPPHTTPLIB_LISTEN_BACKLOG=512 \
      -DCPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768 -DCPPHTTPLIB_TCP_NODELAY=1 -I$L/vendor/cpp-httplib \
      -c $L/vendor/cpp-httplib/httplib.cpp -o build/httplib.o || { echo "httplib build failed"; exit 1; }
fi
g++ -O2 -std=c++17 -Wall -Wno-sign-compare -DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576 -DCPPHTTPLIB_LISTEN_BACKLOG=512 \
    -DCPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768 -DCPPHTTPLIB_TCP_NODELAY=1 \
    -I$L/include -I$L/ggml/include -I$L/vendor/cpp-httplib -I$L/vendor \
    pdserver.cpp build/httplib.o -o pdserver -L$L/build-rocm/bin -lllama -lggml -lggml-base -lpthread \
    -Wl,-rpath,$L/build-rocm/bin -Wl,-rpath-link,/opt/rocm/core-7.11/lib || { echo "pdserver build failed"; exit 1; }
echo built
