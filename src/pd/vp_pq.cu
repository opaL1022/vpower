// vp_pq.cu — kernels and stream helpers for the PRIO deadlock H1/H2 microbench (pd/MULTIGPU_P2_DESIGN.md section 27).
//   pq_spin(stream, ns, grid, block)      : every thread spins until its own globaltimer start + ns (self-terminating
//                                            stand-in for the spinning custom all-reduce; no shared memory, few registers).
//   pq_tick(stream, counter)              : 1 block x 32 threads; thread 0 atomically increments a host-pinned counter
//                                            (the "is P making progress" signal, readable from the CPU while the GPU runs).
//   pq_stream(prio, out)                  : raw cudaStreamCreateWithPriority (non-blocking) for the creation-gap sweep.
//   pq_gc_full(prio_a, prio_b, out[2])    : two green contexts, each built from the WHOLE SM resource (no split), one
//                                            stream each at the given priority. Returns <0 if the driver refuses.
// Build: nvcc -O2 -arch=sm_90 -shared -Xcompiler -fPIC vp_pq.cu -lcuda -o vp_pq.so
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void k_spin(unsigned long long ns) {
  unsigned long long t0 = gtime();
  while (gtime() - t0 < ns) { }
}

__global__ void k_tick(unsigned long long* c) {
  if (threadIdx.x == 0) { atomicAdd(c, 1ULL); __threadfence_system(); }
}

extern "C" int pq_spin(unsigned long long stream, unsigned long long ns, int grid, int block) {
  k_spin<<<grid, block, 0, (cudaStream_t)stream>>>(ns);
  return (int)cudaGetLastError();
}

extern "C" int pq_tick(unsigned long long stream, unsigned long long counter) {
  k_tick<<<1, 32, 0, (cudaStream_t)stream>>>((unsigned long long*)counter);
  return (int)cudaGetLastError();
}

extern "C" int pq_stream(int prio, unsigned long long* out) {
  cudaStream_t s;
  int e = (int)cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, prio);
  *out = (unsigned long long)s;
  return e;
}

extern "C" int pq_gc_full(int prio_a, int prio_b, unsigned long long* out) {
  cudaFree(0);
  CUdevice dev;
  if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return -1;
  CUdevResource all;
  if (cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) return -2;
  CUdevResourceDesc d;
  if (cuDevResourceGenerateDesc(&d, &all, 1) != CUDA_SUCCESS) return -3;
  int pr[2] = {prio_a, prio_b};
  for (int i = 0; i < 2; ++i) {
    CUgreenCtx g;
    if (cuGreenCtxCreate(&g, d, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return -4 - 10 * i;
    CUstream s;
    if (cuGreenCtxStreamCreate(&s, g, CU_STREAM_NON_BLOCKING, pr[i]) != CUDA_SUCCESS) return -5 - 10 * i;
    out[i] = (unsigned long long)s;
  }
  return all.sm.smCount;
}

extern "C" int pq_query(unsigned long long stream) { return (int)cudaStreamQuery((cudaStream_t)stream); }
extern "C" int pq_sync(unsigned long long stream) { return (int)cudaStreamSynchronize((cudaStream_t)stream); }

// Launch one spinner on `stream` and busy-wait (in C, so ctypes releases the GIL) until the stream is idle.
// Returns launch -> idle in microseconds (CPU clock).
#include <chrono>
extern "C" double pq_probe_us(unsigned long long stream, unsigned long long ns, int grid, int block) {
  auto t0 = std::chrono::steady_clock::now();
  k_spin<<<grid, block, 0, (cudaStream_t)stream>>>(ns);
  while (cudaStreamQuery((cudaStream_t)stream) == cudaErrorNotReady) { }
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

// (h) section 31: two green contexts over the WHOLE SM set of device `ordinal` (explicit, not the current context), one
// stream each: out[0] = stream at prio_a in context A, out[1] = stream at prio_b in context B. Returns the SM count of the
// resource (both contexts span all of it) or <0 on a driver refusal. Called with the rank's own device index.
extern "C" int pq_gc_full_dev(int ordinal, int prio_a, int prio_b, unsigned long long* out) {
  cudaSetDevice(ordinal);
  cudaFree(0);
  CUdevice dev;
  if (cuDeviceGet(&dev, ordinal) != CUDA_SUCCESS) return -1;
  CUdevResource all;
  if (cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) return -2;
  CUdevResourceDesc d;
  if (cuDevResourceGenerateDesc(&d, &all, 1) != CUDA_SUCCESS) return -3;
  int pr[2] = {prio_a, prio_b};
  for (int i = 0; i < 2; ++i) {
    CUgreenCtx g;
    if (cuGreenCtxCreate(&g, d, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return -4 - 10 * i;
    CUstream s;
    if (cuGreenCtxStreamCreate(&s, g, CU_STREAM_NON_BLOCKING, pr[i]) != CUDA_SUCCESS) return -5 - 10 * i;
    out[i] = (unsigned long long)s;
  }
  return all.sm.smCount;
}
