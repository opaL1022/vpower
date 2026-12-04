// yld_bwa_k2.cu -- BWA G2b (2026-12-05; pre-registration pd/MEASURE.md "BWA G2b"): bounded-yield stream pressurer k_yrl and the
// victim-side flag kernels. New file; yld_bwa_k.cu is not modified.
//   k_yrl : persistent stream reader (grid = blocks, 256 threads). Work = items of ITEM bytes over a buffer of n_items items; a global
//           monotonic ticket gidx picks the next item (item = ticket % n_items). Each launch processes at most `quota` items (per-launch
//           counter lctr[slot], reset by k_yrst in the same graph). Before taking an item, thread 0 of the CTA reads the yield flag (one
//           of NREPY replicated 128-B-apart copies, chosen by blockIdx) and the whole CTA exits if it is set ("bounded yield": a CTA
//           finishes at most one item, ~ITEM / per-CTA rate, after the flag goes up). The host continues from gidx in the next launch.
//           Accounting: done_bytes (u64) += ITEM per finished item; checksum (u64) += per-item sum of 32-bit words; cov[item] += 1 when
//           cov != nullptr (correctness gate only). `limit` (gate only) stops taking tickets >= limit.
//   k_yflag: writes v to all NREPY copies (the victim launches it with 1 before and 0 after each victim graph).
// build: nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_bwa_k2.cu -o yld_bwa_k2.so
#include <cuda_runtime.h>
#include <stdint.h>
#define NREPY 64
#define ITEM (64 * 1024)
__device__ __forceinline__ uint4 ld16y(const uint4* p) {
    uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ unsigned ldvoly(const unsigned* p) {
    unsigned v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__global__ void k_yrst(unsigned* lctr, int slot) { if (threadIdx.x == 0) lctr[slot] = 0; }
__global__ void __launch_bounds__(256) k_yrl(const uint4* __restrict__ a, unsigned long long n_items, const unsigned* flag,
                                              unsigned long long* gidx, unsigned* lctr, int slot, unsigned quota,
                                              unsigned long long limit, unsigned long long* done_bytes, unsigned long long* csum,
                                              unsigned* cov) {
    __shared__ unsigned long long item; __shared__ int stop;
    __shared__ unsigned long long part[8];
    const unsigned* f = flag + (blockIdx.x % NREPY) * 32;
    for (;;) {
        if (threadIdx.x == 0) {
            stop = 0;
            if (ldvoly(f)) stop = 1;
            else if (atomicAdd(lctr + slot, 1u) >= quota) stop = 1;
            else {
                unsigned long long t = atomicAdd(gidx, 1ull);
                if (t >= limit) stop = 1; else item = t % n_items;
            }
        }
        __syncthreads();
        if (stop) return;
        const uint4* p = a + item * (ITEM / 16);
        unsigned long long acc = 0;
#pragma unroll 4
        for (int i = threadIdx.x; i < ITEM / 16; i += 256) { uint4 v = ld16y(p + i); acc += (unsigned long long)v.x + v.y + v.z + v.w; }
        for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long s = 0; for (int w = 0; w < 8; ++w) s += part[w];
            atomicAdd(csum, s); atomicAdd(done_bytes, (unsigned long long)ITEM);
            if (cov) atomicAdd(cov + item, 1u);
        }
        __syncthreads();
    }
}
extern "C" int yy_item() { return ITEM; }
extern "C" int yy_nrep() { return NREPY; }
extern "C" int yy_rl(void* s, int blocks, const void* a, size_t bytes, const unsigned* flag, unsigned long long* gidx, unsigned* lctr,
                     int slot, unsigned quota, unsigned long long limit, unsigned long long* done, unsigned long long* csum, unsigned* cov) {
    cudaStream_t st = (cudaStream_t)s;
    k_yrst<<<1, 32, 0, st>>>(lctr, slot);
    k_yrl<<<blocks, 256, 0, st>>>((const uint4*)a, (unsigned long long)(bytes / ITEM), flag, gidx, lctr, slot, quota, limit, done, csum, cov);
    return (int)cudaGetLastError();
}
__global__ void k_yflag(unsigned* flag, unsigned v) { if (threadIdx.x < NREPY) flag[threadIdx.x * 32] = v; }
extern "C" int yy_flag(void* s, unsigned* flag, unsigned v) { k_yflag<<<1, NREPY, 0, (cudaStream_t)s>>>(flag, v); return (int)cudaGetLastError(); }
// concurrency check: one block per SM-ish sleeping `ns` (used to verify that a green-context stream and S_DEC run at the same time)
__global__ void k_ysleep(unsigned long long ns) {
    unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (;;) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); if (t - t0 > ns) break; __nanosleep(2000); }
}
extern "C" int yy_sleep(void* s, int grid, unsigned long long ns) { k_ysleep<<<grid, 32, 0, (cudaStream_t)s>>>(ns); return (int)cudaGetLastError(); }
