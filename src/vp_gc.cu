// vp_gc.cu — tiny helper library for GPC-aware green-context streams from Python (ctypes).
//   vp_gc_streams(groups_a, na, groups_b, nb, out[2]) : two green contexts built from explicit 8-SM groups
//       (group id == number of groups means the remainder), one stream each; returns stream handles in out.
//   vp_gc_smids(stream, out_ids, max) : run a kernel that records %smid on `stream`; returns the distinct SM ids.
// Build: nvcc -O2 -arch=sm_90 -shared -Xcompiler -fPIC vp_gc.cu -lcuda -o vp_gc.so
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <set>
#include <vector>

static CUdevResource g_grp[32], g_rem;
static unsigned g_nb = 0;

static int split_once(CUdevice dev) {
  if (g_nb) return 0;
  CUdevResource all;
  if (cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) return -1;
  g_nb = 32;
  if (cuDevSmResourceSplitByCount(g_grp, &g_nb, &all, &g_rem, 0, 8) != CUDA_SUCCESS) { g_nb = 0; return -2; }
  return 0;
}

static int make_stream(CUdevice dev, const int* ids, int n, CUstream* out, int* sms) {
  std::vector<CUdevResource> rs; int tot = 0;
  for (int i = 0; i < n; ++i) {
    if (ids[i] < 0 || ids[i] > (int)g_nb) return -3;
    CUdevResource r = (ids[i] == (int)g_nb) ? g_rem : g_grp[ids[i]];
    rs.push_back(r); tot += r.sm.smCount;
  }
  CUdevResourceDesc d; CUgreenCtx g;
  if (cuDevResourceGenerateDesc(&d, rs.data(), rs.size()) != CUDA_SUCCESS) return -4;
  if (cuGreenCtxCreate(&g, d, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return -5;
  if (cuGreenCtxStreamCreate(out, g, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) return -6;
  *sms = tot;
  return 0;
}

extern "C" int vp_gc_streams(const int* ga, int na, const int* gb, int nb, unsigned long long* out, int* sms_out) {
  cudaFree(0);
  CUdevice dev; if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return -10;
  int rc = split_once(dev); if (rc) return rc;
  CUstream a, b;
  if ((rc = make_stream(dev, ga, na, &a, &sms_out[0]))) return rc;
  if ((rc = make_stream(dev, gb, nb, &b, &sms_out[1]))) return rc;
  out[0] = (unsigned long long)a; out[1] = (unsigned long long)b;
  return 0;
}

__global__ void k_smid(unsigned* out) {
  unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  if (threadIdx.x == 0) out[blockIdx.x] = id;
  unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while (true) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); if (t - t0 > 200000) break; __nanosleep(1000); }
}

extern "C" int vp_gc_smids(unsigned long long stream, int* ids, int maxn) {
  const int nb = 132 * 8; unsigned* d; if (cudaMalloc(&d, nb * 4) != cudaSuccess) return -1;
  k_smid<<<nb, 64, 0, (cudaStream_t)stream>>>(d);
  if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) return -2;
  std::vector<unsigned> h(nb); cudaMemcpy(h.data(), d, nb * 4, cudaMemcpyDeviceToHost); cudaFree(d);
  std::set<unsigned> s(h.begin(), h.end()); int n = 0;
  for (unsigned x : s) { if (n < maxn) ids[n] = (int)x; ++n; }
  return n;
}

// Grid-placement probe: launch `grid` blocks that each need ~200 KB of shared memory (so at most one block per SM)
// and record which SM each block runs on -> where does the hardware put a grid smaller than the SM count?
__global__ void k_smid_big(unsigned* out) {
  extern __shared__ unsigned char big[];
  unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  if (threadIdx.x == 0) { out[blockIdx.x] = id; big[0] = (unsigned char)id; }
  unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while (true) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); if (t - t0 > 200000) break; __nanosleep(1000); }
}

extern "C" int vp_gc_grid_smids(unsigned long long stream, int grid, int* ids) {
  const int smem = 200 * 1024;
  cudaFuncSetAttribute(k_smid_big, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  unsigned* d; if (cudaMalloc(&d, grid * 4) != cudaSuccess) return -1;
  k_smid_big<<<grid, 64, smem, (cudaStream_t)stream>>>(d);
  if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) return -2;
  std::vector<unsigned> h(grid); cudaMemcpy(h.data(), d, grid * 4, cudaMemcpyDeviceToHost); cudaFree(d);
  for (int i = 0; i < grid; ++i) ids[i] = (int)h[i];
  return grid;
}
