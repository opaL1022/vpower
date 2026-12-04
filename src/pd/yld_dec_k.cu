// yld_dec_k.cu -- kernels for the interference decomposition microbench (pd/MEASURE.md "干擾分解", 2026-12-05). New file;
// yld_bwa_k.cu (victims s8x4, mem-lite pressurer yk_rl, clock arm yk_clk) is loaded alongside and not modified.
// Single-resource pressurers (all time-bounded per block with %globaltimer, launched with a chosen grid / block / dynamic smem so
// that their residency footprint matches the real pressurer's):
//   yd_occ  : resident, does nothing (lane 0 nanosleeps until t0 + dur; other lanes wait at __syncwarp) -> residency only
//   yd_alu  : same footprint, every thread runs an FMA loop until t0 + dur -> residency + issue (no memory)
//   yd_l2   : same footprint, every thread streams 16-B loads over a small (L2-resident) buffer until t0 + dur -> residency +
//             issue + LSU / L2 / crossbar, no DRAM
// Victim-side instruments:
//   yd_stamp : 1 thread writes %globaltimer (marks "the victim launch is next in its stream")
//   yd_tprobe: victim-footprint probe; thread 0 of each block writes start, end (%globaltimer) and %smid, block sleeps dur_ns
//   yd_chase : 1-thread pointer chase over a DRAM-sized buffer; writes ns per hop -> DRAM load latency
// build: nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_dec_k.cu -o yld_dec_k.so
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ uint4 ld16(const uint4* p) {
    uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
extern __shared__ unsigned char dsm[];

__global__ void k_occ(unsigned long long dur) {
    __shared__ unsigned long long t0;
    if (threadIdx.x == 0) { t0 = gt(); dsm[0] = 1; }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { while (gt() < t0 + dur) __nanosleep(2000); }
    __syncwarp();
}
__global__ void k_alu(unsigned long long dur, float* out) {
    __shared__ unsigned long long t0;
    if (threadIdx.x == 0) { t0 = gt(); dsm[0] = 1; }
    __syncthreads();
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f, d = blockIdx.x * 1e-3f;
    for (;;) {
#pragma unroll 1
        for (int i = 0; i < 256; ++i) { a = fmaf(a, b, c); d = fmaf(d, c, b); a = fmaf(a, c, d); d = fmaf(d, b, a); }
        if (gt() >= t0 + dur) break;
    }
    if (a + d == 1234.5f) out[blockIdx.x] = a;
}
__global__ void k_l2(const uint4* __restrict__ a, size_t n16, unsigned long long dur, unsigned* out) {
    __shared__ unsigned long long t0;
    if (threadIdx.x == 0) { t0 = gt(); dsm[0] = 1; }
    __syncthreads();
    unsigned acc = 0; size_t stride = (size_t)gridDim.x * blockDim.x; size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) % n16;
    for (;;) {
#pragma unroll 1
        for (int k = 0; k < 64; ++k) {
            uint4 v0 = ld16(a + i), v1 = ld16(a + (i + stride) % n16), v2 = ld16(a + (i + 2 * stride) % n16), v3 = ld16(a + (i + 3 * stride) % n16);
            acc += v0.x ^ v1.y ^ v2.z ^ v3.w; i = (i + 4 * stride) % n16;
        }
        if (gt() >= t0 + dur) break;
    }
    if (acc == 0x9e3779b9u) out[2] = acc;
}
static int set_smem(const void* f, int smem) {
    if (smem > 48 * 1024) return (int)cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    return 0;
}
extern "C" int yd_occ(void* s, int grid, int thr, int smem, unsigned long long dur) {
    int e = set_smem((const void*)k_occ, smem); if (e) return 1000 + e;
    k_occ<<<grid, thr, smem, (cudaStream_t)s>>>(dur); return (int)cudaGetLastError();
}
extern "C" int yd_alu(void* s, int grid, int thr, int smem, unsigned long long dur, float* out) {
    int e = set_smem((const void*)k_alu, smem); if (e) return 1000 + e;
    k_alu<<<grid, thr, smem, (cudaStream_t)s>>>(dur, out); return (int)cudaGetLastError();
}
extern "C" int yd_l2(void* s, int grid, int thr, int smem, const void* a, size_t bytes, unsigned long long dur, unsigned* out) {
    int e = set_smem((const void*)k_l2, smem); if (e) return 1000 + e;
    k_l2<<<grid, thr, smem, (cudaStream_t)s>>>((const uint4*)a, bytes / 16, dur, out); return (int)cudaGetLastError();
}

__global__ void k_stamp(unsigned long long* buf, int idx) { if (threadIdx.x == 0) buf[idx] = gt(); }
extern "C" int yd_stamp(void* s, unsigned long long* buf, int idx) { k_stamp<<<1, 32, 0, (cudaStream_t)s>>>(buf, idx); return (int)cudaGetLastError(); }
__global__ void k_tprobe(unsigned long long* buf, unsigned long long dur) {
    if (threadIdx.x == 0) {
        unsigned long long t0 = gt(); dsm[0] = 1;
        while (gt() < t0 + dur) __nanosleep(500);
        unsigned long long t1 = gt();
        buf[3 * blockIdx.x] = t0; buf[3 * blockIdx.x + 1] = t1; buf[3 * blockIdx.x + 2] = smid();
    }
    __syncthreads();
}
extern "C" int yd_tprobe(void* s, int grid, int thr, int smem, unsigned long long* buf, unsigned long long dur) {
    int e = set_smem((const void*)k_tprobe, smem); if (e) return 1000 + e;
    k_tprobe<<<grid, thr, smem, (cudaStream_t)s>>>(buf, dur); return (int)cudaGetLastError();
}
__global__ void k_chase(const unsigned* __restrict__ nxt, int hops, unsigned long long* out, int idx) {
    if (threadIdx.x == 0) {
        unsigned p = 0; unsigned long long t0 = gt();
        for (int h = 0; h < hops; ++h) p = __ldcg(nxt + p);
        unsigned long long t1 = gt();
        out[2 * idx] = t1 - t0; out[2 * idx + 1] = p;
    }
}
extern "C" int yd_chase(void* s, const unsigned* nxt, int hops, unsigned long long* out, int idx) {
    k_chase<<<1, 32, 0, (cudaStream_t)s>>>(nxt, hops, out, idx); return (int)cudaGetLastError();
}
