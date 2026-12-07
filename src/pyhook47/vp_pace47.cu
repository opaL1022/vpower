// vp_pace47.cu -- pyhook47 "own" layer mark for BWA on TP2 (pd/MULTIGPU_P2_DESIGN.md 47; offline model src/pd/pace_tp2_sim.py,
// mark "own"). Superset of pyhook43/vp_pace.cu (included verbatim below, so pyhook43 pace.Pacer's symbols -- vpp_alloc,
// vpp_marks, vpp_mark, vpp_pace_rel, ... -- exist in this .so too and pace47.Pacer47 can subclass pace.Pacer).
//
// Problem (989646, 46.1): k_pace_rel sleeps f * (now - mark); under TP2 that interval contains the time this rank waits inside
// the all-reduces for its peer, so the inter-rank skew is multiplied by f every layer (f = 1.5 at duty 0.40 -> divergence).
// Fix (47): W = this rank's OWN GPU time since the previous pace, excluding the all-reduces. All timing points are GPU-side
// (%globaltimer), launched on the prefill stream (inside the captured prefill graph pieces for the stop / start pair):
//   k_wstop  (before each prefill-thread all-reduce)  acc[slot] += now - marks[slot]
//   k_wstart (after it)                                marks[slot] = now
//   k_pace_own (at the eager attention break)          W = acc[slot] + now - marks[slot]; acc[slot] = 0;
//                                                      sleep f * W / 65536 (f = slots[slot], read at run time; 0 -> no sleep);
//                                                      marks[slot] = now (AFTER the sleep: the sleep is not own work)
//   k_wreset (first paced break of a prefill)          acc[slot] = 0; marks[slot] = now
// acc is plain device memory (only the GPU touches it); marks is the pyhook43 device array (vpp_marks); slots the host-mapped one.
// All of these are 1-block / 1-active-thread kernels with no sync and no host access except the volatile read of slots: capturable.
// W > VPP47_WMAX_NS (1 s) is treated as invalid (garbage marks before the first reset) -> no sleep; counted in a device counter.
//
// build: nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC vp_pace47.cu -o vp_pace47.so
//        (run from src/pyhook47; the include below is relative to this file)
#include "../pyhook43/vp_pace.cu"

#define VPP47_WMAX_NS 1000000000ull

__global__ void k_wstop(const unsigned long long* marks, unsigned long long* acc, int slot) {
    if (threadIdx.x != 0) return;
    acc[slot] += gtimer() - marks[slot];
}
__global__ void k_wstart(unsigned long long* marks, int slot) {
    if (threadIdx.x != 0) return;
    marks[slot] = gtimer();
}
// acc layout: acc[0 .. nslots-1] = W accumulators; acc[nslots + slot] = number of paces that saw an invalid (> 1 s) W.
__global__ void k_pace_own(const volatile unsigned long long* slots, unsigned long long* marks, unsigned long long* acc, int slot,
                           int nslots) {
    if (threadIdx.x != 0) return;
    unsigned long long t0 = gtimer(), w = acc[slot] + (t0 - marks[slot]), f = slots[slot], now = t0;
    acc[slot] = 0ull;
    if (w > VPP47_WMAX_NS) { acc[nslots + slot] += 1ull; w = 0ull; }
    if (f != 0ull) {
        unsigned long long ns = (w * f) >> 16;
        while (now - t0 < ns) {
            unsigned long long d = ns - (now - t0); __nanosleep((unsigned)(d < 20000ull ? d : 20000ull)); now = gtimer();
        }
        now = gtimer();
    }
    marks[slot] = now;
}
__global__ void k_wreset(unsigned long long* marks, unsigned long long* acc, int slot) {
    if (threadIdx.x != 0) return;
    acc[slot] = 0ull;
    marks[slot] = gtimer();
}

// allocation: OUTSIDE any stream capture (pace47.Pacer47.__init__). acc = 2 * nslots u64, zeroed (synchronous memset).
extern "C" int vpp47_acc(int nslots, void** dev) {
    cudaError_t e = cudaMalloc(dev, sizeof(unsigned long long) * 2 * nslots);
    if (e != cudaSuccess) return (int)e;
    e = cudaMemset(*dev, 0, sizeof(unsigned long long) * 2 * nslots);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaDeviceSynchronize();
}
extern "C" int vpp47_wstop(void* s, const void* marks, void* acc, int slot) {
    k_wstop<<<1, 32, 0, (cudaStream_t)s>>>((const unsigned long long*)marks, (unsigned long long*)acc, slot); return (int)cudaGetLastError();
}
extern "C" int vpp47_wstart(void* s, void* marks, int slot) {
    k_wstart<<<1, 32, 0, (cudaStream_t)s>>>((unsigned long long*)marks, slot); return (int)cudaGetLastError();
}
extern "C" int vpp47_pace_own(void* s, const void* dev, void* marks, void* acc, int slot, int nslots) {
    k_pace_own<<<1, 32, 0, (cudaStream_t)s>>>((const volatile unsigned long long*)dev, (unsigned long long*)marks, (unsigned long long*)acc,
                                               slot, nslots);
    return (int)cudaGetLastError();
}
extern "C" int vpp47_wreset(void* s, void* marks, void* acc, int slot) {
    k_wreset<<<1, 32, 0, (cudaStream_t)s>>>((unsigned long long*)marks, (unsigned long long*)acc, slot); return (int)cudaGetLastError();
}
// diagnostics (host, synchronous; never call while capturing): copy the acc array (2 * nslots u64) to out.
extern "C" int vpp47_read_acc(const void* acc, int nslots, void* out) {
    return (int)cudaMemcpy(out, acc, sizeof(unsigned long long) * 2 * nslots, cudaMemcpyDeviceToHost);
}
