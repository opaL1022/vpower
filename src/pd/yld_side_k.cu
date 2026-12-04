// yld_side_k.cu -- per-node L2-side check (pd/MEASURE.md "逐節點側別驗證", 2026-12-05). k_side_lat is a copy of yld_k.cu k_mp_lat
// (yld_k.cu is not modified): DRAM-cold ld.global.cg latency per 4 KB chunk, from one SM (tsm >= 0) or from every SM (tsm < 0, SM s
// probes chunks[s*per_sm ...]); one claiming block per SM; lane 0 of each warp; min over nl different 128-B lines per chunk.
// build: nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_side_k.cu -o yld_side_k.so
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned side_smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__global__ void k_side_lat(const unsigned char* __restrict__ base, const int* __restrict__ chunks, int n, int per_sm, int tsm,
                           int lines, int nl, unsigned short* out, int* claim, unsigned zero) {
    unsigned sm = side_smid();
    if (tsm >= 0 && sm != (unsigned)tsm) return;
    __shared__ int ok;
    __shared__ volatile unsigned sink[32];
    if (threadIdx.x == 0) ok = (atomicCAS(&claim[sm], 0, 1) == 0);
    __syncthreads();
    if (!ok) return;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, W = blockDim.x >> 5;
    if (lane) return;
    const int* my = tsm >= 0 ? chunks : chunks + (size_t)sm * per_sm;
    unsigned short* o = tsm >= 0 ? out : out + (size_t)sm * per_sm;
    int cnt = tsm >= 0 ? n : per_sm;
    unsigned v = 0;
    for (int i = w; i < cnt; i += W) {
        long long c = my[i];
        unsigned best = 0xffffffffu;
        for (int k = 0; k < nl; ++k) {
            const unsigned* p = (const unsigned*)(base + c * 4096 + ((lines >> (5 * k)) & 31) * 128 + (v & zero));
            long long t0 = clock64();
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
            sink[w] = v;
            long long t1 = clock64();
            unsigned d = (unsigned)(t1 - t0);
            best = d < best ? d : best;
        }
        o[i] = (unsigned short)(best > 65535u ? 65535u : best);
    }
}
extern "C" int ys_lat(void* s, int grid, int warps, const void* base, const int* chunks, int n, int per_sm, int tsm,
                      int lines, int nl, unsigned short* out, int* claim) {
    k_side_lat<<<grid, 32 * warps, 0, (cudaStream_t)s>>>((const unsigned char*)base, chunks, n, per_sm, tsm, lines, nl, out, claim, 0u);
    return (int)cudaGetLastError();
}
