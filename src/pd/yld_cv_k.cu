// yld_cv_k.cu -- smem-carveout check (pd/MEASURE.md "carveout 驗證", 2026-12-05). New file; yld_bwa_k.cu / yld_dec_k.cu unchanged.
// Variants of the no-smem pressurers (separate kernel instances so the base arms keep the exact old kernels yk_rl / yd_occ):
//   V = 1 ("max"): cudaFuncAttributePreferredSharedMemoryCarveout = 100 (max smem), no dynamic smem
//   V = 2 ("dsm"): no attribute, 8 KB dummy dynamic smem per block (never touched)
// k_rlv<V> = copy of yld_bwa_k.cu k_rl<4, false> (unpaced); k_occv<V> = copy of yld_dec_k.cu k_occ.
// build: nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_cv_k.cu -o yld_cv_k.so
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ unsigned long long gt2() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint4 ld16q(const uint4* p) {
    uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
template <int V>
__global__ void __launch_bounds__(256) k_rlv(const uint4* __restrict__ a, size_t n16, unsigned* out) {
    unsigned acc = 0; const int U = 4;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (U - 1) * stride < n16; i += U * stride) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = ld16q(a + i + u * stride);
#pragma unroll
        for (int u = 0; u < U; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n16; i += stride) { uint4 v = ld16q(a + i); acc += v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) out[2] = acc;
}
template <int V>
__global__ void k_occv(unsigned long long dur) {
    __shared__ unsigned long long t0;
    if (threadIdx.x == 0) { t0 = gt2(); }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { while (gt2() < t0 + dur) __nanosleep(2000); }
    __syncwarp();
}
static const int DSM = 8 * 1024;
extern "C" int yc_init() {   // set the carveout preference of the V=1 instances once, before any launch / graph capture
    int e1 = (int)cudaFuncSetAttribute((const void*)k_rlv<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int e2 = (int)cudaFuncSetAttribute((const void*)k_occv<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    return e1 * 100 + e2;
}
extern "C" int yc_get(int which, int* vals) {  // read back attributes: which 0..3 = rlv<1>, rlv<2>, occv<1>, occv<2>
    cudaFuncAttributes fa; const void* f = which == 0 ? (const void*)k_rlv<1> : which == 1 ? (const void*)k_rlv<2>
                                        : which == 2 ? (const void*)k_occv<1> : (const void*)k_occv<2>;
    int e = (int)cudaFuncGetAttributes(&fa, f); vals[0] = fa.preferredShmemCarveout; vals[1] = (int)fa.sharedSizeBytes;
    vals[2] = fa.numRegs; vals[3] = fa.maxDynamicSharedSizeBytes; return e;
}
extern "C" int yc_rl(void* s, int v, int blocks, const void* a, size_t bytes, unsigned* out) {
    cudaStream_t st = (cudaStream_t)s; size_t n16 = bytes / 16;
    if (v == 1) k_rlv<1><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    else k_rlv<2><<<blocks, 256, DSM, st>>>((const uint4*)a, n16, out);
    return (int)cudaGetLastError();
}
extern "C" int yc_occ(void* s, int v, int grid, int thr, unsigned long long dur) {
    cudaStream_t st = (cudaStream_t)s;
    if (v == 1) k_occv<1><<<grid, thr, 0, st>>>(dur);
    else k_occv<2><<<grid, thr, DSM, st>>>(dur);
    return (int)cudaGetLastError();
}
