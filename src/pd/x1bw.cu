// x1bw.cu -- X1: HBM read bandwidth vs number of SMs, plain 128-bit LDG vs TMA bulk async copy (cp.async.bulk).
// SMs are limited with green contexts (cuDevSmResourceSplitByCount into 8-SM groups; N = 8..120 from groups, 132 = whole
// device without green context). For every N and kernel family a small parameter grid is searched; each config is
// timed REPS times (best config per N is chosen by median). Buffer >= 4 GB so L2 (50 MB) is irrelevant.
// Build: nvcc -O3 -arch=sm_90a -std=c++17 x1bw.cu -lcuda -o x1bw
// Run:   ./x1bw [GB=4] [REPS=3] [SEARCH_MB=512] -> CSV lines: phase,kind,nsm,cfg,rep,gbps
// Search phase: every config once on SEARCH_MB (>> L2); final phase: best config per (kind, N) on GB, REPS times.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define CD(x) do { CUresult e = (x); if (e != CUDA_SUCCESS) { const char* s; cuGetErrorString(e, &s); fprintf(stderr, "CU %s at %d: %s\n", #x, __LINE__, s); exit(1); } } while (0)

// ---------------- plain LDG: grid-stride, U independent 16-B loads per iteration per thread
template <int U>
__global__ void k_ldg(const uint4* __restrict__ p, size_t n16, unsigned* out) {
  unsigned acc = 0;
  size_t stride = (size_t)gridDim.x * blockDim.x * U;
  for (size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x); i < n16; i += stride) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      size_t j = i + (size_t)u * gridDim.x * blockDim.x;
      v[u] = j < n16 ? __ldcs(p + j) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x12345678u) out[blockIdx.x] = acc;  // practically never true; defeats DCE
}

// ---------------- TMA bulk: one elected thread issues cp.async.bulk global->shared chunks into S stages (mbarrier
// complete_tx); all threads wait, read one word each (minimal consume), then the stage is refilled.
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

__global__ void k_tma(const char* __restrict__ g, size_t nbytes, int chunk, int S, unsigned* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  unsigned long long* bars = (unsigned long long*)sm;                // S mbarriers
  unsigned char* buf = sm + 128;                                       // S * chunk bytes
  size_t nchunks = nbytes / chunk;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s)
      asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(smem_u32(&bars[s])));
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  auto issue = [&](int s, size_t c) {
    unsigned b = smem_u32(&bars[s]);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(chunk) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(buf + (size_t)s * chunk)), "l"(g + c * chunk), "r"(chunk), "r"(b) : "memory");
  };
  size_t first = blockIdx.x, step = gridDim.x;
  if (threadIdx.x == 0)
    for (int s = 0; s < S; ++s) { size_t c = first + (size_t)s * step; if (c < nchunks) issue(s, c); }
  unsigned acc = 0; int it = 0;
  for (size_t c = first; c < nchunks; c += step, ++it) {
    int s = it % S; unsigned phase = (it / S) & 1;
    unsigned b = smem_u32(&bars[s]);
    unsigned done = 0;
    while (!done)
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                   : "=r"(done) : "r"(b), "r"(phase) : "memory");
    acc ^= ((const unsigned*)(buf + (size_t)s * chunk))[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) { size_t nc = c + (size_t)S * step; if (nc < nchunks) issue(s, nc); }
  }
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}

struct Ctx { CUstream st; int nsm; CUgreenCtx g; };

int main(int argc, char** argv) {
  // single-run mode for ncu: ./x1bw one <nsm> <ldg|tma>  (best configs from job 847237; 512 MB)
  bool one = argc > 1 && std::string(argv[1]) == "one";
  int one_nsm = one ? atoi(argv[2]) : 0; bool one_tma = one && std::string(argv[3]) == "tma";
  double GB = one ? 0.5 : (argc > 1 ? atof(argv[1]) : 4.0); int REPS = (!one && argc > 2) ? atoi(argv[2]) : 3;
  size_t search_bytes = (size_t)((!one && argc > 3) ? atoi(argv[3]) : 512) << 20;
  CK(cudaFree(0));
  CUdevice dev; CD(cuCtxGetDevice(&dev));
  int total; CK(cudaDeviceGetAttribute(&total, cudaDevAttrMultiProcessorCount, 0));
  size_t nbytes = (size_t)(GB * (1ull << 30)); nbytes -= nbytes % (1 << 20);
  char* d; CK(cudaMalloc(&d, nbytes)); CK(cudaMemset(d, 1, nbytes));
  unsigned* out; CK(cudaMalloc(&out, 1 << 20));
  // green contexts
  CUdevResource all, grp[32], rem; unsigned ng = 32;
  CD(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  CD(cuDevSmResourceSplitByCount(grp, &ng, &all, &rem, 0, 8));
  fprintf(stderr, "device SMs %d, %u groups of %d, remainder %d SMs, buffer %.2f GB\n", total, ng, grp[0].sm.smCount, rem.sm.smCount, nbytes / 1e9);
  std::vector<int> want = {8, 16, 24, 32, 48, 64, 96, 120, 132};
  std::vector<Ctx> ctxs;
  for (int n : want) {
    Ctx c{}; c.nsm = n;
    if (n >= total) { CK(cudaStreamCreateWithFlags((cudaStream_t*)&c.st, cudaStreamNonBlocking)); c.nsm = total; ctxs.push_back(c); continue; }
    int k = n / 8; if (k > (int)ng) continue;
    CUdevResourceDesc desc; CD(cuDevResourceGenerateDesc(&desc, grp, k));
    CD(cuGreenCtxCreate(&c.g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CD(cuGreenCtxStreamCreate(&c.st, c.g, CU_STREAM_NON_BLOCKING, 0));
    ctxs.push_back(c);
  }
  int smem_max; CK(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  CK(cudaFuncSetAttribute(k_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max));
  printf("phase,kind,nsm,cfg,rep,gbps\n");
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  struct Cfg { int kind, bps, th, U, chunk, S; };
  auto launch = [&](const Cfg& f, int nsm, cudaStream_t s, size_t nb) {
    int grid = nsm * f.bps;
    if (f.kind == 0) {
      size_t n16 = nb / 16;
      switch (f.U) {
        case 1: k_ldg<1><<<grid, f.th, 0, s>>>((const uint4*)d, n16, out); break;
        case 2: k_ldg<2><<<grid, f.th, 0, s>>>((const uint4*)d, n16, out); break;
        case 4: k_ldg<4><<<grid, f.th, 0, s>>>((const uint4*)d, n16, out); break;
        default: k_ldg<8><<<grid, f.th, 0, s>>>((const uint4*)d, n16, out); break;
      }
    } else {
      k_tma<<<grid, 128, 128 + (size_t)f.S * f.chunk, s>>>(d, nb, f.chunk, f.S, out);
    }
  };
  auto timeit = [&](const Cfg& f, int nsm, cudaStream_t s, size_t nb) {
    launch(f, nsm, s, nb); CK(cudaStreamSynchronize(s));  // warmup
    CK(cudaEventRecord(e0, s)); launch(f, nsm, s, nb); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); CK(cudaGetLastError());
    return nb / (ms * 1e-3) / 1e9;
  };
  auto name = [](const Cfg& f) {
    char b[64];
    if (f.kind == 0) snprintf(b, sizeof b, "bps%d_th%d_U%d", f.bps, f.th, f.U);
    else snprintf(b, sizeof b, "bps%d_chunk%d_S%d", f.bps, f.chunk, f.S);
    return std::string(b);
  };
  std::vector<Cfg> cfgs;
  for (int bps : {1, 2, 4, 8}) for (int th : {256, 512, 1024}) for (int U : {1, 2, 4, 8})
    if (bps * th <= 2048) cfgs.push_back({0, bps, th, U, 0, 0});
  for (int bps : {1, 2}) for (int chunk : {8192, 16384, 32768}) for (int S : {2, 4, 6, 8}) {
    size_t sh = 128 + (size_t)S * chunk;
    if ((int)sh * bps <= 228 * 1024 && (int)sh <= smem_max) cfgs.push_back({1, bps, 128, 0, chunk, S});
  }
  if (one) {
    for (auto& c : ctxs) {
      if (c.nsm != one_nsm) continue;
      Cfg f = one_tma ? Cfg{1, 2, 128, 0, 16384, 6} : Cfg{0, 2, 1024, 4, 0, 0};
      launch(f, c.nsm, (cudaStream_t)c.st, nbytes); CK(cudaStreamSynchronize((cudaStream_t)c.st));
      printf("one,%s,%d,%s,0,%.1f\n", one_tma ? "tma" : "ldg", c.nsm, name(f).c_str(), timeit(f, c.nsm, (cudaStream_t)c.st, nbytes));
    }
    return 0;
  }
  for (auto& c : ctxs) {
    cudaStream_t s = (cudaStream_t)c.st;
    Cfg best[2]; double bg[2] = {0, 0};
    for (auto& f : cfgs) {
      double g = timeit(f, c.nsm, s, search_bytes);
      printf("search,%s,%d,%s,0,%.1f\n", f.kind ? "tma" : "ldg", c.nsm, name(f).c_str(), g);
      if (g > bg[f.kind]) { bg[f.kind] = g; best[f.kind] = f; }
    }
    for (int k = 0; k < 2; ++k)
      for (int r = 0; r < REPS; ++r)
        printf("final,%s,%d,%s,%d,%.1f\n", k ? "tma" : "ldg", c.nsm, name(best[k]).c_str(), r, timeit(best[k], c.nsm, s, nbytes));
    fflush(stdout);
  }
  return 0;
}
