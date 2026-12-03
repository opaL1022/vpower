// yld_k.cu -- helpers for the bounded-yield (direction 1) and per-phase L2 policy (direction 2) microbenches.
//   stream memory ops (no SM needed): yk_write / yk_wait_eq      -> cuStreamWriteValue32 / cuStreamWaitValue32
//   yk_probe: 1-CTA kernel that records %globaltimer and %smid (first SM available to the decode stream)
//   yk_stream: grid-stride 16-byte streaming read; mode 0 = plain ld.global, 1 = ld.global.cs (__ldcs),
//              2 = ld.global.L1::no_allocate.L2::cache_hint with an L2 evict_first createpolicy
//   yk_reuse : grid-stride read of a small buffer `passes` times (L2-resident working set, positive control);
//              mode 0 = plain, 1 = L2 evict_last createpolicy
//   yk_window / yk_persist_limit / yk_attr: CUDA access policy window (stream attribute), persisting L2 set-aside
// build: nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_k.cu -lcuda -o yld_k.so
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" int yk_write(void* s, void* p, unsigned v) {
    return (int)cuStreamWriteValue32((CUstream)s, (CUdeviceptr)p, v, CU_STREAM_WRITE_VALUE_DEFAULT);
}
extern "C" int yk_wait_eq(void* s, void* p, unsigned v) {
    return (int)cuStreamWaitValue32((CUstream)s, (CUdeviceptr)p, v, CU_STREAM_WAIT_VALUE_EQ);
}

__global__ void k_probe(unsigned long long* buf, int idx) {
    if (threadIdx.x == 0) {
        unsigned long long t; unsigned sm;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        buf[2 * idx] = t; buf[2 * idx + 1] = sm;
    }
}
extern "C" int yk_probe(void* s, unsigned long long* buf, int idx) {
    k_probe<<<1, 32, 0, (cudaStream_t)s>>>(buf, idx);
    return (int)cudaGetLastError();
}

template <int MODE>
__device__ __forceinline__ uint4 ld16(const uint4* p, uint64_t pol) {
    uint4 v;
    if (MODE == 0) {
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    } else if (MODE == 1) {
        v = __ldcs(p);
    } else {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    }
    return v;
}

template <int MODE>
__global__ void __launch_bounds__(256) k_stream(const uint4* __restrict__ a, size_t n16, unsigned* out) {
    uint64_t pol = 0;
    if (MODE == 2) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    unsigned acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        uint4 v0 = ld16<MODE>(a + i, pol), v1 = ld16<MODE>(a + i + stride, pol);
        uint4 v2 = ld16<MODE>(a + i + 2 * stride, pol), v3 = ld16<MODE>(a + i + 3 * stride, pol);
        acc ^= (v0.x ^ v0.y ^ v0.z ^ v0.w) + (v1.x ^ v1.y ^ v1.z ^ v1.w) + (v2.x ^ v2.y ^ v2.z ^ v2.w) + (v3.x ^ v3.y ^ v3.z ^ v3.w);
    }
    for (; i < n16; i += stride) { uint4 v = ld16<MODE>(a + i, pol); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) out[0] = acc;   // practically never; keeps the loads alive
}
extern "C" int yk_stream(void* s, int mode, int blocks, const void* a, size_t bytes, unsigned* out) {
    size_t n16 = bytes / 16; cudaStream_t st = (cudaStream_t)s;
    if (mode == 0) k_stream<0><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    else if (mode == 1) k_stream<1><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    else k_stream<2><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    return (int)cudaGetLastError();
}

template <int MODE>
__global__ void __launch_bounds__(256) k_reuse(const uint4* __restrict__ a, size_t n16, int passes, unsigned* out) {
    uint64_t pol = 0;
    if (MODE == 1) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    unsigned acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        // rotate the starting point per pass so a CTA does not re-read its own lines from L1
        size_t off = ((size_t)p * 7919 * 256) % n16;
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
            size_t j = i + off; if (j >= n16) j -= n16;
            uint4 v;
            if (MODE == 0) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a + j));
            else asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a + j), "l"(pol));
            acc += v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (acc == 0x9e3779b9u) out[1] = acc;
}
extern "C" int yk_reuse(void* s, int mode, int blocks, const void* a, size_t bytes, int passes, unsigned* out) {
    size_t n16 = bytes / 16; cudaStream_t st = (cudaStream_t)s;
    if (mode == 0) k_reuse<0><<<blocks, 256, 0, st>>>((const uint4*)a, n16, passes, out);
    else k_reuse<1><<<blocks, 256, 0, st>>>((const uint4*)a, n16, passes, out);
    return (int)cudaGetLastError();
}

// access policy window on a stream. prop: 0 normal, 1 streaming, 2 persisting. bytes == 0 clears the window.
extern "C" int yk_window(void* s, void* p, size_t bytes, float hit_ratio, int hit_prop, int miss_prop) {
    cudaStreamAttrValue v = {};
    v.accessPolicyWindow.base_ptr = p;
    v.accessPolicyWindow.num_bytes = bytes;
    v.accessPolicyWindow.hitRatio = hit_ratio;
    cudaAccessProperty pr[3] = {cudaAccessPropertyNormal, cudaAccessPropertyStreaming, cudaAccessPropertyPersisting};
    v.accessPolicyWindow.hitProp = pr[hit_prop];
    v.accessPolicyWindow.missProp = pr[miss_prop];
    return (int)cudaStreamSetAttribute((cudaStream_t)s, cudaStreamAttributeAccessPolicyWindow, &v);
}
extern "C" int yk_persist_limit(size_t bytes) {
    int rc = (int)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes);
    if (bytes == 0) cudaCtxResetPersistingL2Cache();
    return rc;
}
extern "C" long long yk_get_persist_limit() { size_t v = 0; cudaDeviceGetLimit(&v, cudaLimitPersistingL2CacheSize); return (long long)v; }
// which: 0 max persisting L2 bytes, 1 max access policy window bytes, 2 L2 size
extern "C" long long yk_attr(int which) {
    int v = 0;
    cudaDeviceAttr a = which == 0 ? cudaDevAttrMaxPersistingL2CacheSize : which == 1 ? cudaDevAttrMaxAccessPolicyWindowSize : cudaDevAttrL2CacheSize;
    cudaDeviceGetAttribute(&v, a, 0);
    return (long long)v;
}

// ---- added 2026-12-01 for yld_lat.py (decode-side interference tolerance vs bytes in flight); existing kernels unchanged
// yk_stream_u: grid-stride 16-byte plain ld.global stream with U independent loads in flight per thread (U = 1, 4, 16)
template <int U>
__global__ void __launch_bounds__(256) k_stream_u(const uint4* __restrict__ a, size_t n16, unsigned* out) {
    unsigned acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (U - 1) * stride < n16; i += U * stride) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = ld16<0>(a + i + u * stride, 0);
#pragma unroll
        for (int u = 0; u < U; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n16; i += stride) { uint4 v = ld16<0>(a + i, 0); acc += v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) out[2] = acc;
}
extern "C" int yk_stream_u(void* s, int unroll, int blocks, const void* a, size_t bytes, unsigned* out) {
    size_t n16 = bytes / 16; cudaStream_t st = (cudaStream_t)s;
    if (unroll == 1) k_stream_u<1><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    else if (unroll == 16) k_stream_u<16><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    else k_stream_u<4><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    return (int)cudaGetLastError();
}
// yk_chase: pointer chase, one block of `lanes` threads (<= 32); each lane follows the single-cycle permutation `nxt`
// (int64 entries) from its own start for `hops` dependent ld.global.cg loads. out[2*idx] = ns (lane 0, %globaltimer),
// out[2*idx+1] = SM cycles (clock64) for the same span (lane 0).
__global__ void k_chase(const long long* __restrict__ nxt, long long n, int hops, unsigned long long* out, int idx, long long seed) {
    // start node from a run-global call counter (`seed`): consecutive calls walk different parts of the cycle (DRAM-cold).
    // (job 911421 used j = lane * 2654435761 % n, so every call re-walked the same 4000 nodes -> L2-resident; invalid)
    long long j = (long long)(((unsigned long long)(seed + 1) * 0x9E3779B97F4A7C15ULL + (unsigned long long)threadIdx.x * 2654435761ULL) % (unsigned long long)n);
    unsigned long long t0, t1; long long c0, c1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); c0 = clock64();
    for (int h = 0; h < hops; ++h) j = __ldcg(nxt + j);
    c1 = clock64(); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (threadIdx.x == 0) { out[2 * idx] = t1 - t0; out[2 * idx + 1] = (unsigned long long)(c1 - c0); }
    if (j == -7) out[0] = 0;   // never true; keeps the chain alive
}
extern "C" int yk_chase(void* s, const void* nxt, long long n, int hops, int lanes, unsigned long long* out, int idx, long long seed) {
    k_chase<<<1, lanes, 0, (cudaStream_t)s>>>((const long long*)nxt, n, hops, out, idx, seed);
    return (int)cudaGetLastError();
}
// yk_spin: register-only FMA chain (no memory traffic in the loop): its time on a fixed partition tracks the SM clock
__global__ void __launch_bounds__(128) k_spin(int iters, float* out) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f, d = blockIdx.x * 1e-3f;
    for (int i = 0; i < iters; ++i) { a = fmaf(a, b, c); d = fmaf(d, c, b); a = fmaf(a, c, d); d = fmaf(d, b, a); }
    if (a + d == 1234.5f) out[blockIdx.x] = a;
}
extern "C" int yk_spin(void* s, int blocks, int iters, float* out) {
    k_spin<<<blocks, 128, 0, (cudaStream_t)s>>>(iters, out);
    return (int)cudaGetLastError();
}
// yk_clk: 1 CTA (32 threads), dependent FMA chain of `iters` steps; out[2*idx] = ns (%globaltimer), out[2*idx+1] = SM cycles
// (clock64) over the same span -> in-kernel SM clock in MHz = cycles / ns * 1000 (catches bursts that nvidia-smi 100 ms misses).
__global__ void k_clk(int iters, unsigned long long* out, int idx) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f;
    unsigned long long t0, t1; long long c0, c1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); c0 = clock64();
    for (int i = 0; i < iters; ++i) a = fmaf(a, b, c);
    c1 = clock64(); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (threadIdx.x == 0) { out[2 * idx] = t1 - t0; out[2 * idx + 1] = (unsigned long long)(c1 - c0); }
    if (a == 1234.5f) out[0] = 0;
}
extern "C" int yk_clk(void* s, int iters, unsigned long long* out, int idx) {
    k_clk<<<1, 32, 0, (cudaStream_t)s>>>(iters, out, idx);
    return (int)cudaGetLastError();
}

// ---- added 2026-12-03 for yld_mp.py (H200 L2/HBM memory-affinity partitions: recover the 4 KB "color", then stream by color);
//      existing kernels unchanged.
__device__ __forceinline__ unsigned yk_smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
// yk_mp_lat: DRAM-cold load latency per 4 KB chunk, measured from ONE SM (tsm >= 0) or from every SM (tsm < 0, SM s probes
// chunks[s*per_sm ...]). One block per SM claims the role through claim[smid] (atomicCAS); every other block exits. Inside the
// claiming block, lane 0 of each warp walks its share of the chunks; for each chunk it loads nl different 128-B lines
// (line k = (lines >> 5k) & 31, so different SMs/passes can use disjoint lines and never hit L2), each load timed with clock64
// around an ld.global.cg whose value is stored to volatile shared memory before the second clock read (forces the wait);
// the next address depends on the loaded value through `zero` (= 0 at runtime). out[chunk] = min over the nl loads (cycles,
// saturates at 65535): the min drops the first-touch TLB miss of a 2 MB page.
__global__ void k_mp_lat(const unsigned char* __restrict__ base, const int* __restrict__ chunks, int n, int per_sm, int tsm,
                         int lines, int nl, unsigned short* out, int* claim, unsigned zero) {
    unsigned sm = yk_smid();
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
extern "C" int yk_mp_lat(void* s, int grid, int warps, const void* base, const int* chunks, int n, int per_sm, int tsm,
                         int lines, int nl, unsigned short* out, int* claim) {
    k_mp_lat<<<grid, 32 * warps, 0, (cudaStream_t)s>>>((const unsigned char*)base, chunks, n, per_sm, tsm, lines, nl, out, claim, 0u);
    return (int)cudaGetLastError();
}
// yk_smids: every block records its %smid (out[blockIdx.x]) -> which SMs a (green-context) stream can run on.
__global__ void k_smids(int* out) { if (threadIdx.x == 0) out[blockIdx.x] = (int)yk_smid(); }
extern "C" int yk_smids(void* s, int grid, int* out) {
    k_smids<<<grid, 32, 0, (cudaStream_t)s>>>(out);
    return (int)cudaGetLastError();
}
// yk_ctab: 16-byte streaming read of the 4 KB chunks listed in tab[0..n) (chunk index relative to base). One block (256 thr)
// reads one whole chunk per load (thread t -> bytes 16t..16t+15), U chunks in flight per thread.
//   ctr == NULL: static split, block b takes tab entries b*U, b*U + grid*U, ... (same shape as yk_stream_u)
//   ctr != NULL: dynamic split through atomicAdd(ctr, U) (ctr must be zeroed before each call); with allow != NULL, blocks on
//                SMs with allow[smid] == 0 exit at once, so only the allowed SMs (B blocks each) do the work.
template <int U>
__global__ void __launch_bounds__(256) k_ctab(const uint4* __restrict__ base, const int* __restrict__ tab, int n,
                                               const int* __restrict__ allow, unsigned* ctr, unsigned* out) {
    if (allow && !allow[yk_smid()]) return;
    unsigned acc = 0;
    __shared__ int s_i;
    int i = blockIdx.x * U;
    const int step = gridDim.x * U;
    while (true) {
        if (ctr) {
            __syncthreads();
            if (threadIdx.x == 0) s_i = (int)atomicAdd(ctr, (unsigned)U);
            __syncthreads();
            i = s_i;
        }
        if (i >= n) break;
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int c = (i + u < n) ? tab[i + u] : tab[i];
            v[u] = ld16<0>(base + (size_t)c * 256 + threadIdx.x, 0);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        if (!ctr) i += step;
    }
    if (acc == 0x9e3779b9u) out[3] = acc;
}
extern "C" int yk_ctab(void* s, int unroll, int blocks, const void* base, const int* tab, int n, const int* allow, unsigned* ctr, unsigned* out) {
    cudaStream_t st = (cudaStream_t)s;
    if (unroll == 1) k_ctab<1><<<blocks, 256, 0, st>>>((const uint4*)base, tab, n, allow, ctr, out);
    else k_ctab<4><<<blocks, 256, 0, st>>>((const uint4*)base, tab, n, allow, ctr, out);
    return (int)cudaGetLastError();
}
