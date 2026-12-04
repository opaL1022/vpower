// vp_pace.cu -- G3 (BWA in serving) pacing kernel (2026-12-05; pd/BWA_PLAN.md 7a, pd/MEASURE.md "G3 M1").
// The bandwidth axis of the pmoe ladder (pm85 / pm70 / pm55 / pm40) is a duty cycle: a sleep after each fused_moe call
// (yld_g2b.gapped). Inside a CUDA graph the sleep length cannot be chosen at launch, so k_pace reads it from host-mapped
// (zero-copy) memory at run time: one thread, ns = volatile load slot; ns == 0 -> return at once (the "infinity" rung);
// otherwise sleep ns with %globaltimer + __nanosleep (chunks <= 20 us). The controller changes the rung by writing the slot from
// the host; the next replay sees it, no re-capture.
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void k_pace(const volatile unsigned long long* slots, int slot) {
    if (threadIdx.x != 0) return;
    unsigned long long ns = slots[slot];
    if (ns == 0ull) return;
    unsigned long long t0 = gtimer(), now = t0;
    while (now - t0 < ns) {
        unsigned long long d = ns - (now - t0); __nanosleep((unsigned)(d < 20000ull ? d : 20000ull)); now = gtimer();
    }
}
// Relative mode (size-independent duty): k_mark writes %globaltimer to marks[slot] before the paced kernel; k_pace_rel then
// sleeps (now - mark) * f / 65536 ns, f = slots[slot] = (1/duty - 1) * 65536 (0 -> return at once). The duty therefore holds
// for any prefill size without the host knowing the call's duration.
__global__ void k_mark(unsigned long long* marks, int slot) { if (threadIdx.x == 0) marks[slot] = gtimer(); }
__global__ void k_pace_rel(const volatile unsigned long long* slots, const unsigned long long* marks, int slot) {
    if (threadIdx.x != 0) return;
    unsigned long long f = slots[slot];
    if (f == 0ull) return;
    unsigned long long t0 = gtimer(), ns = ((t0 - marks[slot]) * f) >> 16, now = t0;
    while (now - t0 < ns) {
        unsigned long long d = ns - (now - t0); __nanosleep((unsigned)(d < 20000ull ? d : 20000ull)); now = gtimer();
    }
}
extern "C" int vpp_marks(int nslots, void** dev) { return (int)cudaMalloc(dev, sizeof(unsigned long long) * nslots); }
extern "C" int vpp_mark(void* s, void* marks, int slot) { k_mark<<<1, 32, 0, (cudaStream_t)s>>>((unsigned long long*)marks, slot); return (int)cudaGetLastError(); }
extern "C" int vpp_pace_rel(void* s, const void* dev, const void* marks, int slot) {
    k_pace_rel<<<1, 32, 0, (cudaStream_t)s>>>((const volatile unsigned long long*)dev, (const unsigned long long*)marks, slot); return (int)cudaGetLastError();
}
extern "C" int vpp_alloc(int nslots, void** host, void** dev) {
    cudaError_t e = cudaHostAlloc(host, sizeof(unsigned long long) * nslots, cudaHostAllocMapped);
    if (e != cudaSuccess) return (int)e;
    for (int i = 0; i < nslots; ++i) ((volatile unsigned long long*)*host)[i] = 0ull;
    return (int)cudaHostGetDevicePointer(dev, *host, 0);
}
extern "C" int vpp_pace(void* s, const void* dev, int slot) {
    k_pace<<<1, 32, 0, (cudaStream_t)s>>>((const volatile unsigned long long*)dev, slot); return (int)cudaGetLastError();
}
