// bwattr_k.cu -- kernels for the bandwidth-attribution microbench (2026-12-08; docs/bandwidth-attribution-and-direct-control.md).
// New file; vp_pace.cu / yld_rl_k.cu are not modified. Everything 1-thread except k_bt.
//   ring stamps : k_stamp(ring, ctr, tag)            i = atomicAdd(ctr, 1); ring[2i] = %globaltimer, ring[2i+1] = tag (capturable)
//   pacing      : k_mark_s(marks, slot, ring, ctr)    marks[slot] = now; stamp tag 100 (prefill layer start)
//                 k_pace_s(cfg, marks, slot, ring, ctr) stamp tag 101 (layer work end = sleep start), sleep, stamp tag 102
//                   cfg[2*slot]   = mode (0: relative duty, ns = (now - mark) * f >> 16; 1: period, ns = max(0, P - (now - mark)))
//                   cfg[2*slot+1] = f (mode 0) or P in ns (mode 1); 0 -> no sleep. cfg is host-mapped (rung switch without re-capture).
//                   mode 0 == vp_pace.cu k_pace_rel (the BWA pm rungs); mode 1 == byte-budget pacing (P = layer bytes / target GB/s).
//   byte twin   : k_bt(buf, n16, base16, mask16, q_ns, sink) 16-B streaming reads with a per-warp token bucket (as yld_rl_k.cu yk_rl):
//                   each warp round = 32 lanes x U=4 x 16 B = 2 KB; q_ns = 0 -> unpaced. Dynamic smem is reserved by the launcher
//                   (pmoe-like footprint, ~110 KB -> 2 blocks / SM) so that the SM carveout matches the real prefill kernels
//                   (pd/MEASURE.md carveout section: non-smem pressurers add 100-300 us scheduling waits to smem-heavy victims).
//   unit marker : k_marker<<<uid, 32>>> (ncu splits units by launch__grid_size)
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void put(unsigned long long* ring, unsigned long long* ctr, unsigned long long mask, unsigned long long t,
                                    unsigned long long tag) {
    unsigned long long i = atomicAdd(ctr, 1ull) & mask; ring[2 * i] = t; ring[2 * i + 1] = tag;
}
__global__ void k_stamp(unsigned long long* ring, unsigned long long* ctr, unsigned long long mask, unsigned long long tag) {
    if (threadIdx.x == 0) put(ring, ctr, mask, gt(), tag);
}
__global__ void k_mark_s(unsigned long long* marks, int slot, unsigned long long* ring, unsigned long long* ctr, unsigned long long mask) {
    if (threadIdx.x != 0) return;
    unsigned long long t = gt(); marks[slot] = t; put(ring, ctr, mask, t, 100ull);
}
__global__ void k_pace_s(const volatile unsigned long long* cfg, const unsigned long long* marks, int slot,
                         unsigned long long* ring, unsigned long long* ctr, unsigned long long mask) {
    if (threadIdx.x != 0) return;
    unsigned long long mode = cfg[2 * slot], v = cfg[2 * slot + 1], t0 = gt(), w = t0 - marks[slot], ns = 0;
    put(ring, ctr, mask, t0, 101ull);
    if (v != 0ull) ns = (mode == 0ull) ? ((w * v) >> 16) : (v > w ? v - w : 0ull);
    unsigned long long now = t0;
    while (now - t0 < ns) { unsigned long long d = ns - (now - t0); __nanosleep((unsigned)(d < 20000ull ? d : 20000ull)); now = gt(); }
    put(ring, ctr, mask, now, 102ull);
}
// 12-08 decode-side yield (Y rungs, docs section 5.5): a 1-thread sleep of ns on the decode stream between decode graphs
__global__ void k_sleep(unsigned long long ns) {
    if (threadIdx.x != 0) return;
    unsigned long long t0 = gt(), now = t0;
    while (now - t0 < ns) { unsigned long long d = ns - (now - t0); __nanosleep((unsigned)(d < 20000ull ? d : 20000ull)); now = gt(); }
}
__global__ void k_marker(int* sink) { if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] += 1; }
// byte twin: grid-stride over this launch's [base16, base16 + n16) (mod mask16+1) in 16-B units; each warp owns contiguous 2 KB rounds
__global__ void __launch_bounds__(512) k_bt(const uint4* __restrict__ buf, unsigned long long n16, unsigned long long base16,
                                           unsigned long long mask16, unsigned long long q_ns, unsigned* sink, int noload) {
    extern __shared__ unsigned char smem_reserved[];
    const int lane = threadIdx.x & 31;
    const unsigned long long warp = (unsigned long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const unsigned long long nwarp = (unsigned long long)gridDim.x * (blockDim.x >> 5);
    const unsigned long long rounds = n16 / 128ull;                 // 128 x 16 B = 2 KB per warp round
    unsigned long long due = 0;
    if (q_ns) { unsigned long long h = (warp * 0x9E3779B97F4A7C15ull) >> 40; due = gt() + (h % q_ns); }
    unsigned acc = 0;
    for (unsigned long long r = warp; r < rounds; r += nwarp) {
        if (q_ns) {
            unsigned long long now = gt();
            while (now < due) { unsigned long long d = due - now; __nanosleep((unsigned)(d < 20000ull ? d : 20000ull)); now = gt(); }
            due += q_ns; if (now > due + q_ns) due = now - q_ns;    // catch up at most one quantum
        }
        if (noload) { acc += (unsigned)r; continue; }      // 12-08 control: same grid / smem / pacing / block life, no memory traffic
        const unsigned long long b = base16 + r * 128ull + lane;
        uint4 v0 = __ldcg(buf + ((b) & mask16)), v1 = __ldcg(buf + ((b + 32) & mask16));
        uint4 v2 = __ldcg(buf + ((b + 64) & mask16)), v3 = __ldcg(buf + ((b + 96) & mask16));
        acc ^= v0.x ^ v1.y ^ v2.z ^ v3.w;
    }
    if (acc == 0x12345678u) { sink[1] = acc; smem_reserved[0] = 1; }
}
extern "C" {
int ba_stamp(void* s, void* ring, void* ctr, unsigned long long mask, unsigned long long tag) {
    k_stamp<<<1, 32, 0, (cudaStream_t)s>>>((unsigned long long*)ring, (unsigned long long*)ctr, mask, tag); return (int)cudaGetLastError();
}
int ba_mark(void* s, void* marks, int slot, void* ring, void* ctr, unsigned long long mask) {
    k_mark_s<<<1, 32, 0, (cudaStream_t)s>>>((unsigned long long*)marks, slot, (unsigned long long*)ring, (unsigned long long*)ctr, mask);
    return (int)cudaGetLastError();
}
int ba_pace(void* s, const void* cfg, const void* marks, int slot, void* ring, void* ctr, unsigned long long mask) {
    k_pace_s<<<1, 32, 0, (cudaStream_t)s>>>((const volatile unsigned long long*)cfg, (const unsigned long long*)marks, slot,
                                            (unsigned long long*)ring, (unsigned long long*)ctr, mask);
    return (int)cudaGetLastError();
}
int ba_sleep(void* s, unsigned long long ns) { k_sleep<<<1, 32, 0, (cudaStream_t)s>>>(ns); return (int)cudaGetLastError(); }
int ba_marker(void* s, int uid, void* sink) { k_marker<<<uid, 32, 0, (cudaStream_t)s>>>((int*)sink); return (int)cudaGetLastError(); }
int ba_bt_setup(int smem) { return (int)cudaFuncSetAttribute(k_bt, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); }
int ba_bt_occ(int threads, int smem) { int n = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_bt, threads, smem); return n; }
int ba_bt(void* s, int grid, int threads, int smem, const void* buf, unsigned long long n16, unsigned long long base16,
          unsigned long long mask16, unsigned long long q_ns, void* sink, int noload) {
    k_bt<<<grid, threads, smem, (cudaStream_t)s>>>((const uint4*)buf, n16, base16, mask16, q_ns, (unsigned*)sink, noload); return (int)cudaGetLastError();
}
int ba_hostmapped(int n, void** host, void** dev) {
    cudaError_t e = cudaHostAlloc(host, sizeof(unsigned long long) * n, cudaHostAllocMapped);
    if (e != cudaSuccess) return (int)e;
    for (int i = 0; i < n; ++i) ((volatile unsigned long long*)*host)[i] = 0ull;
    return (int)cudaHostGetDevicePointer(dev, *host, 0);
}
}
