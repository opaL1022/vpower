// yld_rl_k.cu -- kernels for the "limit traffic, not memory space" microbench (yld_rl.py, 2026-12-04).
// Pre-registration: pd/MEASURE.md "只切流量、不切記憶體空間：施壓者 HBM 流量限流". yld_k.cu is NOT modified; the helpers
// below (probe, stream_u, spin, clk, smids) are copied from it unchanged so this file builds and runs on its own.
//   yk_probe / yk_stream_u / yk_spin / yk_clk / yk_smids : as in yld_k.cu
//   yk_rl     : 16-byte grid-stride streaming read (same access shape as yk_stream_u, U loads in flight per thread) with an
//               in-kernel per-WARP token bucket: lane 0 of every warp keeps a due time t_due (%globaltimer ns); before each
//               iteration (32 lanes x 16 B x U bytes) it sleeps (__nanosleep, re-checking the timer) until now >= t_due,
//               then t_due += q, q = ns per iteration per warp = bytes_per_iter * n_warps_total / cap_GBps (GB/s == B/ns).
//               No credit at launch (t_due starts at launch + a per-warp stagger in [0, q)), and catch-up is bounded to one
//               quantum (if now > t_due + q, t_due is pulled up to now - q), so the in-arm rate cannot exceed the cap by more
//               than one quantum per warp. q <= 0 -> no pacing code at all (plain unlimited stream).
//               Per-warp buckets only: no global atomic counter (that would add its own memory traffic).
//   yk_tprobe : 1 warp; out[0] = smallest nonzero %globaltimer delta seen over `iters` back-to-back reads (timer resolution),
//               out[1 + 2k] / out[2 + 2k] = requested / actual ns for __nanosleep(req_k), req_k = 250 * 2^k ns, k < 8.
// build: nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_rl_k.cu -o yld_rl_k.so
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ unsigned rl_smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ uint4 ld16p(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// ---- copied from yld_k.cu (unchanged semantics)
__global__ void k_probe(unsigned long long* buf, int idx) {
    if (threadIdx.x == 0) { buf[2 * idx] = gtimer(); buf[2 * idx + 1] = rl_smid(); }
}
extern "C" int yk_probe(void* s, unsigned long long* buf, int idx) {
    k_probe<<<1, 32, 0, (cudaStream_t)s>>>(buf, idx);
    return (int)cudaGetLastError();
}
template <int U>
__global__ void __launch_bounds__(256) k_stream_u(const uint4* __restrict__ a, size_t n16, unsigned* out) {
    unsigned acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (U - 1) * stride < n16; i += U * stride) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = ld16p(a + i + u * stride);
#pragma unroll
        for (int u = 0; u < U; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n16; i += stride) { uint4 v = ld16p(a + i); acc += v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) out[2] = acc;
}
extern "C" int yk_stream_u(void* s, int unroll, int blocks, const void* a, size_t bytes, unsigned* out) {
    size_t n16 = bytes / 16; cudaStream_t st = (cudaStream_t)s;
    if (unroll == 1) k_stream_u<1><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    else k_stream_u<4><<<blocks, 256, 0, st>>>((const uint4*)a, n16, out);
    return (int)cudaGetLastError();
}
__global__ void __launch_bounds__(128) k_spin(int iters, float* out) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f, d = blockIdx.x * 1e-3f;
    for (int i = 0; i < iters; ++i) { a = fmaf(a, b, c); d = fmaf(d, c, b); a = fmaf(a, c, d); d = fmaf(d, b, a); }
    if (a + d == 1234.5f) out[blockIdx.x] = a;
}
extern "C" int yk_spin(void* s, int blocks, int iters, float* out) {
    k_spin<<<blocks, 128, 0, (cudaStream_t)s>>>(iters, out);
    return (int)cudaGetLastError();
}
__global__ void k_clk(int iters, unsigned long long* out, int idx) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f;
    unsigned long long t0, t1; long long c0, c1;
    t0 = gtimer(); c0 = clock64();
    for (int i = 0; i < iters; ++i) a = fmaf(a, b, c);
    c1 = clock64(); t1 = gtimer();
    if (threadIdx.x == 0) { out[2 * idx] = t1 - t0; out[2 * idx + 1] = (unsigned long long)(c1 - c0); }
    if (a == 1234.5f) out[0] = 0;
}
extern "C" int yk_clk(void* s, int iters, unsigned long long* out, int idx) {
    k_clk<<<1, 32, 0, (cudaStream_t)s>>>(iters, out, idx);
    return (int)cudaGetLastError();
}
__global__ void k_smids(int* out) { if (threadIdx.x == 0) out[blockIdx.x] = (int)rl_smid(); }
extern "C" int yk_smids(void* s, int grid, int* out) {
    k_smids<<<grid, 32, 0, (cudaStream_t)s>>>(out);
    return (int)cudaGetLastError();
}

// ---- new: rate-limited streamer (per-warp token bucket)
template <int U, bool PACE>
__global__ void __launch_bounds__(256) k_rl(const uint4* __restrict__ a, size_t n16, float q_ns, unsigned* out) {
    unsigned acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    long long t_due = 0, q = (long long)q_ns;
    if (PACE && lane == 0) {
        unsigned w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
        unsigned h = w * 2654435761u;
        long long jit = (long long)((double)(h >> 8) * (1.0 / 16777216.0) * (double)q_ns);   // stagger in [0, q)
        t_due = (long long)gtimer() + jit;                                                  // no credit at launch
    }
    for (; i + (U - 1) * stride < n16; i += U * stride) {
        if (PACE) {
            if (lane == 0) {
                long long now = (long long)gtimer();
                if (now > t_due + q) t_due = now - q;                       // bound catch-up to one quantum
                while (now < t_due) {
                    long long d = t_due - now; __nanosleep((unsigned)(d < 20000 ? d : 20000));
                    now = (long long)gtimer();
                }
                t_due += q;
            }
            __syncwarp();
        }
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = ld16p(a + i + u * stride);
#pragma unroll
        for (int u = 0; u < U; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n16; i += stride) { uint4 v = ld16p(a + i); acc += v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) out[2] = acc;
}
// cap_gbps <= 0 -> plain (no pacing code). blocks = NP * blocks_per_SM, 256 threads, U = 4.
extern "C" int yk_rl(void* s, int blocks, const void* a, size_t bytes, float cap_gbps, unsigned* out) {
    size_t n16 = bytes / 16; cudaStream_t st = (cudaStream_t)s;
    if (cap_gbps <= 0.f) { k_rl<4, false><<<blocks, 256, 0, st>>>((const uint4*)a, n16, 0.f, out); }
    else {
        double nwarps = (double)blocks * 8.0, it_bytes = 32.0 * 16.0 * 4.0;
        float q = (float)(it_bytes * nwarps / (double)cap_gbps);
        k_rl<4, true><<<blocks, 256, 0, st>>>((const uint4*)a, n16, q, out);
    }
    return (int)cudaGetLastError();
}
extern "C" float yk_rl_q_ns(int blocks, float cap_gbps) { return (float)(32.0 * 16.0 * 4.0 * blocks * 8.0 / (double)cap_gbps); }

// ---- new: timer resolution and __nanosleep accuracy (smoke / provenance)
__global__ void k_tprobe(int iters, unsigned long long* out) {
    if (threadIdx.x != 0) return;
    unsigned long long best = ~0ull, prev = gtimer();
    for (int k = 0; k < iters; ++k) {
        unsigned long long t = gtimer();
        if (t != prev && t - prev < best) best = t - prev;
        prev = t;
    }
    out[0] = best;
    for (int k = 0; k < 8; ++k) {
        unsigned req = 250u << k; unsigned long long acc = 0;
        for (int r = 0; r < 16; ++r) { unsigned long long t0 = gtimer(); __nanosleep(req); acc += gtimer() - t0; }
        out[1 + 2 * k] = req; out[2 + 2 * k] = acc / 16;
    }
}
extern "C" int yk_tprobe(void* s, int iters, unsigned long long* out) {
    k_tprobe<<<1, 32, 0, (cudaStream_t)s>>>(iters, out);
    return (int)cudaGetLastError();
}
