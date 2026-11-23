// t_cublas.cpp — login-node probe: which symbols does cuBLAS look up at handle creation?
#include <cublas_v2.h>
#include <cstdio>
int main() { cublasHandle_t h; int s = cublasCreate(&h); printf("cublasCreate=%d\n", s); return 0; }
