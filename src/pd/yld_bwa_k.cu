// yld_bwa_k.cu -- kernels for BWA G1 (whole-card response curves, token-bucket overhead, overlap flag), 2026-12-04.
// Pre-registration: pd/MEASURE.md "BWA G1：整卡共用組態下的響應曲線、token bucket 開銷與重疊旗標". yld_k.cu / yld_rl_k.cu are NOT
// modified; the helpers below are copied from yld_rl_k.cu unchanged (probe, stream_u, spin, clk, smids, rl) so this file stands alone.
//   yk_rl     : as yld_rl_k.cu (per-warp token bucket, cap fixed at launch; cap <= 0 -> no pacing code)
//   yk_rlf    : NEW. Same streaming loop, but the bucket is gated by an overlap flag and the cap is read at run time
//               (layout revised after smoke 970627, see below: one replicated word v = q ns, 0 = do not limit).
//               Original description (v1 layout): Lane 0 of every warp, once per iteration (= one quantum of 2 KB / warp):
//                 now = %globaltimer; f = volatile load ctrl[0]
//                 f != last seen -> (sampled warps) obs[seq * NS + w / SAMP] = now (first observation of event seq); t_due = now
//                 f == 1 -> bounded catch-up (<= 1 quantum, as yk_rl), sleep (__nanosleep in chunks <= min(q/4, 20 us), re-reading
//                           the timer AND the flag, so a clear ends the sleep) until now >= t_due, then t_due += q
//               Per-warp stagger in [0, q) (same hash as yk_rl) at launch with the flag set and on every 0 -> 1 transition, so
//               the gated limiter is as smooth as yk_rl (no in-phase pulses).
//               With f == 0 the only extra work vs yk_rl<PACE=false> is one timer read + one L2-resident volatile load per warp
//               per 2 KB, which is what (c) "flag off" measures.
//   yk_flag   : NEW. 1-thread kernel: wlog[seq] = %globaltimer; ctrl[1] = seq; __threadfence(); ctrl[0] = v (volatile store).
//               This is the "other tenant starts / ends" signal; it runs on the other tenant's stream (needs one CTA slot).
// build: nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_bwa_k.cu -o yld_bwa_k.so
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
__device__ __forceinline__ unsigned ldvol(const unsigned* p) {
    unsigned v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}

// ---- copied from yld_rl_k.cu (unchanged semantics)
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
        long long jit = (long long)((double)(h >> 8) * (1.0 / 16777216.0) * (double)q_ns);
        t_due = (long long)gtimer() + jit;
    }
    for (; i + (U - 1) * stride < n16; i += U * stride) {
        if (PACE) {
            if (lane == 0) {
                long long now = (long long)gtimer();
                if (now > t_due + q) t_due = now - q;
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

// ---- new: flag-gated token bucket with run-time cap
// 2026-12-04 revision after smoke 970627: the first version had every warp volatile-load the SAME 4-byte flag (and q) once per
// 2 KB, i.e. ~2 G loads/s to one L2 line -> +11 % with the flag off and +54 % with it on (same-address hot spot). Now the
// control word is ONE 32-bit value v = q in ns (0 = do not limit), replicated NREP times on separate 128-byte lines; warp w reads
// copy w % NREP. The setter writes all copies. First-observation time is read AFTER the change is detected.
#define SAMP 64      // every 64th warp records first-observation times
#define MAXE 512     // events per observation buffer (seq is taken modulo MAXE)
#define NREP 64      // replicas of the control word, 128 B apart (ctrl[k * 32]); seq at ctrl[NREP * 32]
__global__ void __launch_bounds__(256) k_rlf(const uint4* __restrict__ a, size_t n16, const unsigned* ctrl, unsigned long long* obs,
                                             int ns, unsigned* out) {
    unsigned acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const bool samp = (w % SAMP) == 0 && (int)(w / SAMP) < ns;
    const unsigned* myc = ctrl + (w % NREP) * 32;
    const double jfrac = (double)((w * 2654435761u) >> 8) * (1.0 / 16777216.0);     // per-warp stagger in [0, 1) quantum (as yk_rl)
    long long t_due = 0; unsigned seen = 0;
    if (lane == 0) { seen = ldvol(myc); t_due = (long long)gtimer() + (long long)(jfrac * (double)seen); }
    const int U = 4;
    for (; i + (U - 1) * stride < n16; i += U * stride) {
        if (lane == 0) {
            unsigned v = ldvol(myc);
            long long now = (long long)gtimer();
            if ((v != 0) != (seen != 0)) {                                       // on <-> off transition
                if (samp) { unsigned sq = ldvol(ctrl + NREP * 32); obs[(size_t)(sq % MAXE) * ns + w / SAMP] = (unsigned long long)now; }
                t_due = now + (v ? (long long)(jfrac * (double)v) : 0);          // no credit; re-stagger on 0 -> 1
            }
            seen = v;
            if (v) {
                long long q = (long long)v;
                long long chunk = q / 4; if (chunk > 20000) chunk = 20000; if (chunk < 250) chunk = 250;
                if (now > t_due + q) t_due = now - q;
                while (now < t_due) {
                    long long d = t_due - now; __nanosleep((unsigned)(d < chunk ? d : chunk));   // <= q/4: a clear is seen within q/4
                    unsigned v2 = ldvol(myc);
                    now = (long long)gtimer();
                    if (v2 == 0) {                                               // cleared while asleep
                        if (samp) { unsigned sq = ldvol(ctrl + NREP * 32); obs[(size_t)(sq % MAXE) * ns + w / SAMP] = (unsigned long long)now; }
                        seen = 0; t_due = now; break;
                    }
                }
                t_due += q;
            }
        }
        __syncwarp();
        uint4 vv[U];
#pragma unroll
        for (int u = 0; u < U; ++u) vv[u] = ld16p(a + i + u * stride);
#pragma unroll
        for (int u = 0; u < U; ++u) acc += vv[u].x ^ vv[u].y ^ vv[u].z ^ vv[u].w;
    }
    for (; i < n16; i += stride) { uint4 v = ld16p(a + i); acc += v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) out[2] = acc;
}
extern "C" int yk_rlf(void* s, int blocks, const void* a, size_t bytes, const unsigned* ctrl, unsigned long long* obs, int ns, unsigned* out) {
    k_rlf<<<blocks, 256, 0, (cudaStream_t)s>>>((const uint4*)a, bytes / 16, ctrl, obs, ns, out);
    return (int)cudaGetLastError();
}
// setter: one warp; lane 0 logs the write time and the sequence number, then every lane writes 2 of the 64 replicas.
__global__ void k_flag(unsigned* ctrl, unsigned v, unsigned seq, unsigned long long* wlog) {
    if (threadIdx.x == 0) { wlog[seq % MAXE] = gtimer(); *(volatile unsigned*)(ctrl + NREP * 32) = seq; }
    __threadfence(); __syncwarp();
    for (int k = threadIdx.x; k < NREP; k += 32) *(volatile unsigned*)(ctrl + k * 32) = v;
    __threadfence();
}
extern "C" int yk_flag(void* s, unsigned* ctrl, unsigned v, unsigned seq, unsigned long long* wlog) {
    k_flag<<<1, 32, 0, (cudaStream_t)s>>>(ctrl, v, seq, wlog);
    return (int)cudaGetLastError();
}
extern "C" int yk_maxe() { return MAXE; }
extern "C" int yk_samp() { return SAMP; }
extern "C" int yk_nrep() { return NREP; }

// ---- G1b (2026-12-04 night): flag-gated token bucket with the flag read OFF the critical path ("k_rlb").
// 970667 measured +4.0 % (flag 0) for k_rlf. [inferred] k_rlf's per-iteration volatile read is a dependent L2 round trip
// in front of every iteration's loads. Here lane 0 issues the volatile read AFTER this iteration's data loads and only uses the
// value at the next check (latency overlapped), and only every `pmask + 1` iterations (pmask = 2^k - 1). While the word is 0 and
// was 0, the iteration does no timer read and no sleep logic. While it is non-zero the bucket logic is identical to k_rlf.
__global__ void __launch_bounds__(256) k_rlb(const uint4* __restrict__ a, size_t n16, const unsigned* ctrl, unsigned pmask,
                                             unsigned long long* obs, int ns, unsigned* out) {
    unsigned acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const bool samp = (w % SAMP) == 0 && (int)(w / SAMP) < ns;
    const unsigned* myc = ctrl + (w % NREP) * 32;
    const double jfrac = (double)((w * 2654435761u) >> 8) * (1.0 / 16777216.0);
    long long t_due = 0; unsigned seen = 0, v = 0, it = 0;
    if (lane == 0) { v = ldvol(myc); seen = v; t_due = (long long)gtimer() + (long long)(jfrac * (double)v); }
    const int U = 4;
    for (; i + (U - 1) * stride < n16; i += U * stride) {
        if (lane == 0 && (v | seen)) {
            long long now = (long long)gtimer();
            if ((v != 0) != (seen != 0)) {
                if (samp) { unsigned sq = ldvol(ctrl + NREP * 32); obs[(size_t)(sq % MAXE) * ns + w / SAMP] = (unsigned long long)now; }
                t_due = now + (v ? (long long)(jfrac * (double)v) : 0);
            }
            seen = v;
            if (v) {
                long long q = (long long)v;
                long long chunk = q / 4; if (chunk > 20000) chunk = 20000; if (chunk < 250) chunk = 250;
                if (now > t_due + q) t_due = now - q;
                while (now < t_due) {
                    long long d = t_due - now; __nanosleep((unsigned)(d < chunk ? d : chunk));
                    unsigned v2 = ldvol(myc);
                    now = (long long)gtimer();
                    if (v2 == 0) {
                        if (samp) { unsigned sq = ldvol(ctrl + NREP * 32); obs[(size_t)(sq % MAXE) * ns + w / SAMP] = (unsigned long long)now; }
                        seen = 0; v = 0; t_due = now; break;
                    }
                }
                if (v) t_due += q;
            }
        }
        __syncwarp();
        uint4 vv[U];
#pragma unroll
        for (int u = 0; u < U; ++u) vv[u] = ld16p(a + i + u * stride);
        if (lane == 0 && ((it++ & pmask) == 0)) v = ldvol(myc);        // issued after the data loads; consumed next iteration
#pragma unroll
        for (int u = 0; u < U; ++u) acc += vv[u].x ^ vv[u].y ^ vv[u].z ^ vv[u].w;
    }
    for (; i < n16; i += stride) { uint4 x = ld16p(a + i); acc += x.x ^ x.y ^ x.z ^ x.w; }
    if (acc == 0x9e3779b9u) out[2] = acc;
}
extern "C" int yk_rlb(void* s, int blocks, const void* a, size_t bytes, const unsigned* ctrl, unsigned pmask,
                      unsigned long long* obs, int ns, unsigned* out) {
    k_rlb<<<blocks, 256, 0, (cudaStream_t)s>>>((const uint4*)a, bytes / 16, ctrl, pmask, obs, ns, out);
    return (int)cudaGetLastError();
}
