// vp_probe.cu — vPower M0/M1 microbenchmark
//
// M0 (feasibility):
//   --mode=split     : split the SM resource with Green Contexts, verify (via %smid) that two concurrent
//                      kernels stay on disjoint SM sets, and time green-context create/destroy (re-partition cost).
//   --mode=mpscheck  : one process, one partition (--part=0|1), runs a fixed-length spin kernel and prints wall
//                      time. Two of these launched together tell whether processes overlap (MPS) or time-slice.
// M1 (RQ1/RQ2, power interference matrix):
//   --mode=matrix    : victim kernel on partition V, aggressor kernel looping on partition A (disjoint SMs).
//                      Every (victim, aggressor) cell runs CELL_S seconds, cells interleaved over ROUNDS rounds.
//                      Records victim per-iteration time, aggressor iterations, and NVML power / SM clock /
//                      sw-power-cap fraction / energy over the cell window.
//
// Build: nvcc -O3 -arch=sm_90 -std=c++17 vp_probe.cu -lcuda -lcublas -lnvidia-ml -lpthread -o vp_probe

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <nvml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); \
  fprintf(stderr, "CU error %s at %s:%d: %s\n", s_, __FILE__, __LINE__, #x); exit(1);} } while (0)
#define CR(x) do { cudaError_t r_ = (x); if (r_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(r_), __FILE__, __LINE__, #x); exit(1);} } while (0)
#define CB(x) do { cublasStatus_t r_ = (x); if (r_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d: %s\n", (int)r_, __FILE__, __LINE__, #x); exit(1);} } while (0)
#define CN(x) do { nvmlReturn_t r_ = (x); if (r_ != NVML_SUCCESS) { \
  fprintf(stderr, "NVML error %s at %s:%d: %s\n", nvmlErrorString(r_), __FILE__, __LINE__, #x); } } while (0)

using clk = std::chrono::steady_clock;
static double now_s() { return std::chrono::duration<double>(clk::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------- kernels

__device__ __forceinline__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

// Record which SM each block ran on, then spin for `cycles` clock cycles (low power, occupies the SM).
__global__ void k_smid_spin(unsigned* out, long long cycles) {
  if (threadIdx.x == 0) out[blockIdx.x] = smid();
  long long t0 = clock64();
  while (clock64() - t0 < cycles) { __nanosleep(1000); }
}

// Low-power occupier: spins on globaltimer with nanosleep for `ns` nanoseconds.
__global__ void k_sleep(long long ns) {
  unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while (true) {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if ((long long)(t - t0) >= ns) break;
    __nanosleep(2000);
  }
}

__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// tm (optional): block 0 / thread 0 writes {clock64 start, end, globaltimer start, end} -> effective SM MHz.
#define TM_BEGIN unsigned long long c0_ = 0, g0_ = 0; const bool tm_on_ = tm && blockIdx.x == 0 && threadIdx.x == 0; \
  if (tm_on_) { g0_ = gtimer(); c0_ = clock64(); }
#define TM_END if (tm_on_) { unsigned long long c1_ = clock64(), g1_ = gtimer(); tm[0] = c0_; tm[1] = c1_; tm[2] = g0_; tm[3] = g1_; }

// Clock-bound: 8 independent FMA chains per thread, `iters` iterations. No memory traffic.
__global__ void k_ffma(float* out, int iters, unsigned long long* tm = nullptr) {
  TM_BEGIN
  float a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
  const float m = 0.999999f, c = 1e-7f;
  for (int i = 0; i < iters; ++i) {
    a0 = fmaf(a0, m, c); a1 = fmaf(a1, m, c); a2 = fmaf(a2, m, c); a3 = fmaf(a3, m, c);
    a4 = fmaf(a4, m, c); a5 = fmaf(a5, m, c); a6 = fmaf(a6, m, c); a7 = fmaf(a7, m, c);
  }
  float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s == 12345.678f) out[blockIdx.x] = s;  // practically never; keeps the chains alive
  TM_END
}

// FFMA with a per-block record {smid, clock64 delta, globaltimer delta} -> which SMs got slowed.
__global__ void k_ffma_map(unsigned long long* rec, int iters) {
  unsigned long long g0 = gtimer(), c0 = clock64();
  float a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
  const float m = 0.999999f, c = 1e-7f;
  for (int i = 0; i < iters; ++i) {
    a0 = fmaf(a0, m, c); a1 = fmaf(a1, m, c); a2 = fmaf(a2, m, c); a3 = fmaf(a3, m, c);
    a4 = fmaf(a4, m, c); a5 = fmaf(a5, m, c); a6 = fmaf(a6, m, c); a7 = fmaf(a7, m, c);
  }
  float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  unsigned long long c1 = clock64(), g1 = gtimer();
  if (threadIdx.x == 0) { rec[blockIdx.x * 3] = smid(); rec[blockIdx.x * 3 + 1] = c1 - c0; rec[blockIdx.x * 3 + 2] = g1 - g0; }
  if (s == 12345.678f) rec[0] = 0;
}

// High-power, memory-free: bf16 tensor-core mma.sync on registers only, operands re-randomised every
// iteration (switching activity drives power). Records SM ids so confinement can be checked.
__global__ void k_hmma(unsigned* smout, float* out, int iters, unsigned long long* tm = nullptr) {
  TM_BEGIN
  if (smout && threadIdx.x == 0) smout[blockIdx.x] = smid();
  unsigned r = 0x9E3779B9u * (threadIdx.x + 1) + blockIdx.x;
  float c[4][4] = {};
  for (int i = 0; i < iters; ++i) {
    r = r * 1664525u + 1013904223u;
    unsigned a0 = (r & 0x007f007fu) | 0x3f803f80u, a1 = a0 ^ 0x00550055u, a2 = a0 ^ 0x002a002au, a3 = a0 ^ 0x007f007fu;
    unsigned b0 = ((r >> 7) & 0x007f007fu) | 0x3f003f00u, b1 = b0 ^ 0x00330033u;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float s = 0; for (int j = 0; j < 4; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
  if (s == 12345.678f) out[blockIdx.x] = s;
  TM_END
}

// DRAM-bound: STREAM triad a = b + s*c over n float4 elements, grid-stride.
__global__ void k_triad(float4* a, const float4* b, const float4* c, size_t n, float s, unsigned long long* tm = nullptr) {
  TM_BEGIN
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float4 x = b[i], y = c[i];
    a[i] = make_float4(x.x + s * y.x, x.y + s * y.y, x.z + s * y.z, x.w + s * y.w);
  }
  TM_END
}

// ---------------------------------------------------------------- green-context partitions

struct Part { CUgreenCtx g = nullptr; CUstream s = nullptr; unsigned sms = 0; };

// Split device SMs into partition 0 with `n0` SMs and partition 1 with the remainder.
static void make_parts(CUdevice dev, unsigned n0, Part& p0, Part& p1, bool quiet = false) {
  CUdevResource all; CK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  CUdevResource grp, rem; unsigned nb = 1;
  CK(cuDevSmResourceSplitByCount(&grp, &nb, &all, &rem, 0, n0));
  CUdevResourceDesc d0, d1;
  CK(cuDevResourceGenerateDesc(&d0, &grp, 1));
  CK(cuDevResourceGenerateDesc(&d1, &rem, 1));
  CK(cuGreenCtxCreate(&p0.g, d0, dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CK(cuGreenCtxCreate(&p1.g, d1, dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CK(cuGreenCtxStreamCreate(&p0.s, p0.g, CU_STREAM_NON_BLOCKING, 0));
  CK(cuGreenCtxStreamCreate(&p1.s, p1.g, CU_STREAM_NON_BLOCKING, 0));
  p0.sms = grp.sm.smCount; p1.sms = rem.sm.smCount;
  if (!quiet)
    printf("[split] total=%u requested=%u -> part0=%u part1=%u (minPartition=%u coschedAlign=%u)\n",
           all.sm.smCount, n0, p0.sms, p1.sms, all.sm.minSmPartitionSize, all.sm.smCoscheduledAlignment);
}

// Victim nv SMs + aggressor na SMs (rest idle), built the supported way: split the device into 8-SM groups,
// then combine whole groups into each partition's descriptor. na==0 -> aggressor = whole remainder.
static unsigned g_aoff = 0;  // aggressor starts this many 8-SM groups after the victim's groups (placement test)
static void make_parts2(CUdevice dev, unsigned nv, unsigned na, Part& pv, Part& pa) {
  if (na == 0) { make_parts(dev, nv, pv, pa); return; }
  CUdevResource all; CK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  CUdevResource g[32], rem; unsigned nb = 32;
  CK(cuDevSmResourceSplitByCount(g, &nb, &all, &rem, 0, 8));
  unsigned per = g[0].sm.smCount, kv = (nv + per - 1) / per, ka = (na + per - 1) / per;
  if (kv + g_aoff + ka > nb) { fprintf(stderr, "make_parts2: need %u+%u groups of %u SMs, have %u\n", kv, ka, per, nb); exit(1); }
  CUdevResourceDesc dv, da;
  CK(cuDevResourceGenerateDesc(&dv, g, kv)); CK(cuDevResourceGenerateDesc(&da, g + kv + g_aoff, ka));
  CK(cuGreenCtxCreate(&pv.g, dv, dev, CU_GREEN_CTX_DEFAULT_STREAM)); CK(cuGreenCtxCreate(&pa.g, da, dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CK(cuGreenCtxStreamCreate(&pv.s, pv.g, CU_STREAM_NON_BLOCKING, 0)); CK(cuGreenCtxStreamCreate(&pa.s, pa.g, CU_STREAM_NON_BLOCKING, 0));
  pv.sms = kv * per; pa.sms = ka * per;
  printf("[split] groups=%u x %u SMs (+%u rem): victim=%u aggressor=%u (groups %u..%u) idle=%u\n", nb, per, rem.sm.smCount, pv.sms,
         pa.sms, kv + g_aoff, kv + g_aoff + ka - 1, all.sm.smCount - pv.sms - pa.sms);
}

static void free_parts(Part& p0, Part& p1) {
  cuStreamDestroy(p0.s); cuStreamDestroy(p1.s);
  cuGreenCtxDestroy(p0.g); cuGreenCtxDestroy(p1.g);
  p0 = Part{}; p1 = Part{};
}

// ---------------------------------------------------------------- NVML sampler

struct Sample { double t; unsigned mw; unsigned mhz; bool capped; };

struct Sampler {
  nvmlDevice_t dev{};
  std::atomic<bool> stop{false};
  std::vector<Sample> buf;
  std::thread th;
  void start(int period_ms) {
    stop = false; buf.clear(); buf.reserve(20000);
    th = std::thread([this, period_ms] {
      while (!stop) {
        Sample s{now_s(), 0, 0, false};
        nvmlFieldValue_t fv{}; fv.fieldId = NVML_FI_DEV_POWER_INSTANT;
        if (nvmlDeviceGetFieldValues(dev, 1, &fv) == NVML_SUCCESS && fv.nvmlReturn == NVML_SUCCESS)
          s.mw = (unsigned)fv.value.uiVal;
        else nvmlDeviceGetPowerUsage(dev, &s.mw);
        nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &s.mhz);
        unsigned long long reasons = 0;
        nvmlDeviceGetCurrentClocksEventReasons(dev, &reasons);
        s.capped = (reasons & nvmlClocksEventReasonSwPowerCap) != 0;
        buf.push_back(s);
        std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
      }
    });
  }
  void finish() { stop = true; th.join(); }
  void summarize(double t0, double t1, double& w, double& mhz, double& capfrac) const {
    double sw = 0, sm = 0, sc = 0; int n = 0;
    for (auto& s : buf) if (s.t >= t0 && s.t <= t1) { sw += s.mw / 1000.0; sm += s.mhz; sc += s.capped; ++n; }
    w = n ? sw / n : 0; mhz = n ? sm / n : 0; capfrac = n ? sc / n : 0;
  }
};

static unsigned long long energy_mj(nvmlDevice_t d) { unsigned long long e = 0; nvmlDeviceGetTotalEnergyConsumption(d, &e); return e; }

// ---------------------------------------------------------------- workloads

struct Bufs {
  float* scratch = nullptr;
  unsigned long long* tm = nullptr;                                   // victim timing record (4 x u64)
  float4 *a = nullptr, *b = nullptr, *c = nullptr; size_t n4 = 0;     // triad arrays (victim)
  float4 *a2 = nullptr, *b2 = nullptr, *c2 = nullptr;                 // triad arrays (aggressor)
  __nv_bfloat16 *gA = nullptr, *gB = nullptr, *gC = nullptr;          // big GEMM (aggressor)
  __nv_bfloat16 *vA = nullptr, *vB = nullptr, *vC = nullptr;          // small GEMM (victim)
};

static const int GEMM_BIG = 8192, GEMM_SMALL = 4096;

// One unit of work of kind `k` on stream `s`, sized for partition with `sms` SMs.
// Kinds: none, sleep, ffma, triad, gemm (big for aggressor, small for victim).
static void launch(const std::string& k, CUstream s, unsigned sms, Bufs& B, cublasHandle_t h, bool victim) {
  cudaStream_t st = (cudaStream_t)s;
  if (k == "sleep") { k_sleep<<<sms, 128, 0, st>>>(2000000LL); return; }                    // 2 ms
  unsigned long long* tm = victim ? B.tm : nullptr;
  if (k == "ffma")  { k_ffma<<<sms * 4, 256, 0, st>>>(B.scratch, victim ? 20000 : 40000, tm); return; }
  if (k == "hmma")  { k_hmma<<<sms * 4, 128, 0, st>>>(nullptr, B.scratch, victim ? 4000 : 8000, tm); return; }
  if (k == "triad") {
    if (victim) k_triad<<<sms * 8, 256, 0, st>>>(B.a, B.b, B.c, B.n4, 1.5f, tm);
    else        k_triad<<<sms * 8, 256, 0, st>>>(B.a2, B.b2, B.c2, B.n4, 1.5f);
    return;
  }
  if (k == "gemm" || k == "gemmL2") {
    const float one = 1.f, zero = 0.f;
    CB(cublasSetStream(h, st));
    int n = (k == "gemmL2") ? 2048 : (victim ? GEMM_SMALL : GEMM_BIG);
    auto *A = victim ? B.vA : B.gA, *Bm = victim ? B.vB : B.gB, *C = victim ? B.vC : B.gC;
    CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, CUDA_R_16BF, n, Bm, CUDA_R_16BF, n, &zero,
                    C, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return;
  }
}

__global__ void k_fill_bf16(__nv_bfloat16* p, size_t n, unsigned seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    unsigned x = (unsigned)i * 2654435761u ^ seed; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
    p[i] = __float2bfloat16(((x & 0xffff) / 65535.f - 0.5f));  // random-ish, non-zero -> realistic toggle power
  }
}
__global__ void k_fill_f4(float4* p, size_t n, float v) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = make_float4(v, v + 1, v + 2, v + 3);
}

static void alloc_bufs(Bufs& B) {
  CR(cudaMalloc(&B.scratch, 1 << 20)); CR(cudaMalloc(&B.tm, 64)); CR(cudaMemset(B.tm, 0, 64));
  B.n4 = (512ull << 20) / sizeof(float4);  // 512 MB per array, far above the 50 MB L2
  for (float4** p : {&B.a, &B.b, &B.c, &B.a2, &B.b2, &B.c2}) { CR(cudaMalloc(p, B.n4 * sizeof(float4))); k_fill_f4<<<1024, 256>>>(*p, B.n4, 1.f); }
  size_t nb = (size_t)GEMM_BIG * GEMM_BIG, ns = (size_t)GEMM_SMALL * GEMM_SMALL;
  for (auto* p : {&B.gA, &B.gB, &B.gC}) { CR(cudaMalloc(p, nb * 2)); k_fill_bf16<<<1024, 256>>>(*p, nb, 7u + (unsigned)(size_t)p); }
  for (auto* p : {&B.vA, &B.vB, &B.vC}) { CR(cudaMalloc(p, ns * 2)); k_fill_bf16<<<1024, 256>>>(*p, ns, 11u + (unsigned)(size_t)p); }
  CR(cudaDeviceSynchronize());
}

// ---------------------------------------------------------------- modes

static int arg_int(int argc, char** argv, const char* key, int def) {
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], key, strlen(key))) return atoi(argv[i] + strlen(key));
  return def;
}
static std::string arg_str(int argc, char** argv, const char* key, const char* def) {
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], key, strlen(key))) return std::string(argv[i] + strlen(key));
  return def;
}

static void mode_split(CUdevice dev, unsigned n0) {
  Part p0, p1; make_parts(dev, n0, p0, p1);
  // Disjointness check: launch many blocks per partition concurrently, collect SM ids.
  const int nb = 132 * 8;
  unsigned *d0, *d1; CR(cudaMalloc(&d0, nb * 4)); CR(cudaMalloc(&d1, nb * 4));
  k_smid_spin<<<nb, 64, 0, (cudaStream_t)p0.s>>>(d0, 2000000);
  k_smid_spin<<<nb, 64, 0, (cudaStream_t)p1.s>>>(d1, 2000000);
  CR(cudaDeviceSynchronize());
  std::vector<unsigned> h0(nb), h1(nb);
  CR(cudaMemcpy(h0.data(), d0, nb * 4, cudaMemcpyDeviceToHost)); CR(cudaMemcpy(h1.data(), d1, nb * 4, cudaMemcpyDeviceToHost));
  std::set<unsigned> s0(h0.begin(), h0.end()), s1(h1.begin(), h1.end());
  int inter = 0; for (unsigned x : s0) inter += s1.count(x);
  printf("[split] distinct SMs used: part0=%zu part1=%zu overlap=%d -> %s\n", s0.size(), s1.size(), inter,
         (inter == 0 && s0.size() == p0.sms && s1.size() == p1.sms) ? "PASS" : "CHECK");
  free_parts(p0, p1);
  // Re-partition cost: create+destroy both green contexts and their streams.
  std::vector<double> ts;
  for (int i = 0; i < 20; ++i) {
    double t0 = now_s(); Part a, b; make_parts(dev, n0, a, b, true); free_parts(a, b); ts.push_back((now_s() - t0) * 1e3);
  }
  std::sort(ts.begin(), ts.end());
  printf("[split] repartition (create+destroy 2 green ctx + streams): median %.3f ms, p90 %.3f ms\n", ts[10], ts[18]);
}

static void mode_mpscheck(CUdevice dev, unsigned n0, int part, double secs) {
  Part p0, p1; make_parts(dev, n0, p0, p1, true);
  Part& p = part ? p1 : p0;
  // Fixed amount of WORK (not a wall-clock wait): under time-slicing two of these take ~2x as long
  // as one alone; with true concurrency on disjoint SMs they take ~1x. `secs` scales the work.
  float* scratch; CR(cudaMalloc(&scratch, 1 << 20));
  k_ffma<<<p.sms * 4, 256, 0, (cudaStream_t)p.s>>>(scratch, 1000); CR(cudaDeviceSynchronize());  // warm-up
  int iters = (int)(secs * 3.0e7);  // ~64 SM-cycles per iter -> ~secs s alone near 1.9 GHz; the alone run is the real calibration
  double t0 = now_s();
  k_ffma<<<p.sms * 4, 256, 0, (cudaStream_t)p.s>>>(scratch, iters);
  CR(cudaStreamSynchronize((cudaStream_t)p.s));
  double t1 = now_s();
  printf("[mpscheck] part=%d sms=%u work=%d wall=%.3fs start=%.3f end=%.3f\n", part, p.sms, iters, t1 - t0, t0, t1);
  free_parts(p0, p1);
}

// SM sets of each partition (via smid probe), then check hmma blocks stay inside their partition.
static std::set<unsigned> sm_set(Part& p) {
  const int nb = 132 * 8; unsigned* d; CR(cudaMalloc(&d, nb * 4));
  k_smid_spin<<<nb, 64, 0, (cudaStream_t)p.s>>>(d, 200000); CR(cudaStreamSynchronize((cudaStream_t)p.s));
  std::vector<unsigned> h(nb); CR(cudaMemcpy(h.data(), d, nb * 4, cudaMemcpyDeviceToHost)); cudaFree(d);
  return std::set<unsigned>(h.begin(), h.end());
}
static void confine_check(Part& pv, Part& pa, Bufs& B) {
  auto sv = sm_set(pv), sa = sm_set(pa);
  const int nb = 132 * 8; unsigned *dv, *da; CR(cudaMalloc(&dv, nb * 4)); CR(cudaMalloc(&da, nb * 4));
  k_hmma<<<pv.sms * 4, 128, 0, (cudaStream_t)pv.s>>>(dv, B.scratch, 2000);
  k_hmma<<<pa.sms * 4, 128, 0, (cudaStream_t)pa.s>>>(da, B.scratch, 2000);
  CR(cudaDeviceSynchronize());
  std::vector<unsigned> hv(pv.sms * 4), ha(pa.sms * 4);
  CR(cudaMemcpy(hv.data(), dv, hv.size() * 4, cudaMemcpyDeviceToHost)); CR(cudaMemcpy(ha.data(), da, ha.size() * 4, cudaMemcpyDeviceToHost));
  int bad = 0; for (unsigned x : hv) bad += !sv.count(x); for (unsigned x : ha) bad += !sa.count(x);
  printf("[confine] victim set=%zu aggr set=%zu hmma blocks outside own partition=%d -> %s\n", sv.size(), sa.size(), bad, bad ? "FAIL" : "PASS");
  cudaFree(dv); cudaFree(da);
}

// Is cuBLAS confined by the green context? GEMM time should scale ~1/SMs if it is.
static void mode_gemmscale(CUdevice dev, unsigned n0) {
  Part p0, p1; make_parts(dev, n0, p0, p1);
  Bufs B; alloc_bufs(B); cublasHandle_t h; CB(cublasCreate(&h));
  auto timeit = [&](CUstream s, const char* tag, unsigned sms) {
    for (int i = 0; i < 3; ++i) launch("gemm", s, sms, B, h, false);
    CR(cudaStreamSynchronize((cudaStream_t)s));
    cudaEvent_t a, b; CR(cudaEventCreate(&a)); CR(cudaEventCreate(&b));
    CR(cudaEventRecord(a, (cudaStream_t)s)); for (int i = 0; i < 20; ++i) launch("gemm", s, sms, B, h, false);
    CR(cudaEventRecord(b, (cudaStream_t)s)); CR(cudaEventSynchronize(b));
    float ms; CR(cudaEventElapsedTime(&ms, a, b));
    printf("[gemmscale] %-6s sms=%3u  %.3f ms/gemm  (x SMs = %.0f)\n", tag, sms, ms / 20, ms / 20 * sms);
  };
  cudaStream_t full; CR(cudaStreamCreate(&full));
  timeit((CUstream)full, "full", 132); timeit(p0.s, "part0", p0.sms); timeit(p1.s, "part1", p1.sms);
}

static std::vector<std::string> split_list(const std::string& x);
static std::vector<int> int_list(const std::string& x) { std::vector<int> v; for (auto& t : split_list(x)) v.push_back(atoi(t.c_str())); return v; }

// Partition from an explicit list of 8-SM groups (index nb = the leftover "remainder" resource).
static Part part_from_groups(CUdevice dev, CUdevResource* g, unsigned nb, CUdevResource& rem, const std::vector<int>& ids) {
  std::vector<CUdevResource> rs; unsigned sms = 0;
  for (int i : ids) { CUdevResource& r = (i == (int)nb) ? rem : g[i]; rs.push_back(r); sms += r.sm.smCount; }
  CUdevResourceDesc d; CK(cuDevResourceGenerateDesc(&d, rs.data(), rs.size()));
  Part p; CK(cuGreenCtxCreate(&p.g, d, dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CK(cuGreenCtxStreamCreate(&p.s, p.g, CU_STREAM_NON_BLOCKING, 0)); p.sms = sms; return p;
}

// blockmap: aggressor hmma on one 8-SM group h (h = 0..nb-1, then -1 = none), victim ffma on all other groups (+remainder).
// Prints per-SM effective clock of the victim -> SMs slowed by tensor work on group h share something (GPC?) with h.
static void mode_blockmap(CUdevice dev, double secs, const std::string& only) {
  CUdevResource all; CK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  CUdevResource g[32], rem; unsigned nb = 32;
  CK(cuDevSmResourceSplitByCount(g, &nb, &all, &rem, 0, 8));
  float* scratch; CR(cudaMalloc(&scratch, 1 << 20));
  // group -> SM ids (probe each group alone)
  for (unsigned i = 0; i <= nb; ++i) {
    if (i == nb && rem.sm.smCount == 0) break;
    Part p = part_from_groups(dev, g, nb, rem, {(int)i});
    const int nbk = 132 * 4; unsigned* d; CR(cudaMalloc(&d, nbk * 4));
    k_smid_spin<<<nbk, 64, 0, (cudaStream_t)p.s>>>(d, 200000); CR(cudaStreamSynchronize((cudaStream_t)p.s));
    std::vector<unsigned> h(nbk); CR(cudaMemcpy(h.data(), d, nbk * 4, cudaMemcpyDeviceToHost)); cudaFree(d);
    std::set<unsigned> st(h.begin(), h.end());
    printf("GROUP,%u", i); for (unsigned x : st) printf(",%u", x); printf("\n");
    cuStreamDestroy(p.s); cuGreenCtxDestroy(p.g);
  }
  std::vector<int> hs = only.empty() ? std::vector<int>() : int_list(only);
  if (hs.empty()) { hs.push_back(-1); for (unsigned i = 0; i < nb; ++i) hs.push_back(i); }
  unsigned long long* rec; CR(cudaMalloc(&rec, 132 * 4 * 3 * 8));
  for (int h : hs) {
    std::vector<int> vid; for (unsigned i = 0; i <= nb; ++i) if ((int)i != h && !(i == nb && rem.sm.smCount == 0)) vid.push_back(i);
    Part pv = part_from_groups(dev, g, nb, rem, vid), pa;
    if (h >= 0) pa = part_from_groups(dev, g, nb, rem, {h});
    std::atomic<bool> stop{false};
    std::thread at([&] { if (h < 0) return; while (!stop) { k_hmma<<<pa.sms * 4, 128, 0, (cudaStream_t)pa.s>>>(nullptr, scratch, 8000); CR(cudaStreamSynchronize((cudaStream_t)pa.s)); } });
    double t0 = now_s(); int nl = 0;
    std::map<unsigned, std::pair<double, int>> acc;  // smid -> (sum MHz, n)
    const int nbk = pv.sms * 4;
    while (now_s() - t0 < secs) {
      k_ffma_map<<<nbk, 256, 0, (cudaStream_t)pv.s>>>(rec, 20000); CR(cudaStreamSynchronize((cudaStream_t)pv.s)); ++nl;
      if (now_s() - t0 < 1.0) continue;  // warm-up
      std::vector<unsigned long long> hr(nbk * 3); CR(cudaMemcpy(hr.data(), rec, nbk * 3 * 8, cudaMemcpyDeviceToHost));
      for (int b = 0; b < nbk; ++b) if (hr[b * 3 + 2]) { auto& a = acc[(unsigned)hr[b * 3]]; a.first += (double)hr[b * 3 + 1] / hr[b * 3 + 2] * 1e3; a.second++; }
    }
    stop = true; at.join(); CR(cudaDeviceSynchronize());
    printf("MAP,%d", h); for (auto& kv : acc) printf(",%u:%.0f", kv.first, kv.second.first / kv.second.second); printf("\n");
    cuStreamDestroy(pv.s); cuGreenCtxDestroy(pv.g); if (h >= 0) { cuStreamDestroy(pa.s); cuGreenCtxDestroy(pa.g); }
  }
}

static std::vector<std::string> split_list(const std::string& x) {
  std::vector<std::string> v; size_t i = 0;
  while (i <= x.size()) { size_t j = x.find(',', i); if (j == std::string::npos) j = x.size(); if (j > i) v.push_back(x.substr(i, j - i)); i = j + 1; }
  return v;
}

static std::string g_vgroups, g_agroups;  // explicit 8-SM group lists (GPC-aligned vs interleaved tests)
static void make_parts_groups(CUdevice dev, Part& pv, Part& pa) {
  CUdevResource all; CK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  CUdevResource g[32], rem; unsigned nb = 32;
  CK(cuDevSmResourceSplitByCount(g, &nb, &all, &rem, 0, 8));
  pv = part_from_groups(dev, g, nb, rem, int_list(g_vgroups));
  pa = part_from_groups(dev, g, nb, rem, int_list(g_agroups));
  printf("[split] explicit groups: victim {%s}=%u SMs, aggressor {%s}=%u SMs\n", g_vgroups.c_str(), pv.sms, g_agroups.c_str(), pa.sms);
}

static void mode_matrix(CUdevice dev, nvmlDevice_t nd, unsigned n0, unsigned na, std::vector<std::string> victims,
                        std::vector<std::string> aggrs, int rounds, double cell_s, const std::string& tag) {
  Part pv, pa;
  const bool full = n0 >= 132;  // solo on the whole GPU: plain stream, no aggressor partition
  if (full) { cudaStream_t st; CR(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); pv.s = (CUstream)st; pv.sms = 132; }
  else if (!g_vgroups.empty()) make_parts_groups(dev, pv, pa);
  else make_parts2(dev, n0, na, pv, pa);
  Bufs B; alloc_bufs(B);
  cublasHandle_t hv, ha; CB(cublasCreate(&hv)); CB(cublasCreate(&ha));
  if (!full) confine_check(pv, pa, B);
  struct Cell { std::string v, a; };
  std::vector<Cell> cells;
  for (auto& v : victims) for (auto& a : aggrs) if (!(v == "none" && a == "none")) cells.push_back({v, a});
  Sampler smp; smp.dev = nd; smp.start(10);
  printf("CSV,tag,nv,na,round,victim,aggr,v_iters,v_med_ms,v_p10_ms,v_p90_ms,a_iters_per_s,W_mean,MHz_mean,capfrac,J_window,v_effMHz\n");
  std::mt19937 rng(20261029);
  for (int r = 0; r < rounds; ++r) {
    std::vector<Cell> order = cells; std::shuffle(order.begin(), order.end(), rng);
    for (auto& c : order) {
      std::atomic<bool> stop{false}; std::atomic<long> a_it{0};
      std::thread at([&] {
        if (c.a == "none") return;
        while (!stop) { launch(c.a, pa.s, pa.sms, B, ha, false); CR(cudaStreamSynchronize((cudaStream_t)pa.s)); ++a_it; }
      });
      // warm-up 2 s so the power controller settles
      double tw = now_s() + 2.0;
      if (c.v != "none") while (now_s() < tw) { launch(c.v, pv.s, pv.sms, B, hv, true); CR(cudaStreamSynchronize((cudaStream_t)pv.s)); }
      else std::this_thread::sleep_for(std::chrono::seconds(2));
      long a0 = a_it; double t0 = now_s(); unsigned long long e0 = energy_mj(nd);
      std::vector<float> it; double eff_sum = 0; int eff_n = 0;
      cudaEvent_t e1, e2; CR(cudaEventCreate(&e1)); CR(cudaEventCreate(&e2));
      if (c.v != "none") {
        while (now_s() - t0 < cell_s) {
          CR(cudaEventRecord(e1, (cudaStream_t)pv.s)); launch(c.v, pv.s, pv.sms, B, hv, true);
          CR(cudaEventRecord(e2, (cudaStream_t)pv.s)); CR(cudaEventSynchronize(e2));
          float ms; CR(cudaEventElapsedTime(&ms, e1, e2)); it.push_back(ms);
          if (it.size() % 50 == 0 && c.v != "gemm") {  // in-kernel effective clock of the victim
            unsigned long long h[4]; CR(cudaMemcpy(h, B.tm, 32, cudaMemcpyDeviceToHost));
            if (h[3] > h[2]) { eff_sum += (double)(h[1] - h[0]) / (double)(h[3] - h[2]) * 1e3; ++eff_n; }
          }
        }
      } else std::this_thread::sleep_for(std::chrono::duration<double>(cell_s));
      double t1 = now_s(); unsigned long long e1j = energy_mj(nd); long a1 = a_it;
      stop = true; at.join(); CR(cudaDeviceSynchronize());
      cudaEventDestroy(e1); cudaEventDestroy(e2);
      double w, mhz, cf; smp.summarize(t0, t1, w, mhz, cf);
      double med = 0, p10 = 0, p90 = 0;
      if (!it.empty()) { std::sort(it.begin(), it.end()); med = it[it.size() / 2]; p10 = it[it.size() / 10]; p90 = it[it.size() * 9 / 10]; }
      printf("CSV,%s,%u,%u,%d,%s,%s,%zu,%.4f,%.4f,%.4f,%.2f,%.1f,%.0f,%.3f,%.1f,%.0f\n", tag.c_str(), pv.sms, pa.sms, r, c.v.c_str(), c.a.c_str(), it.size(), med, p10, p90,
             (a1 - a0) / (t1 - t0), w, mhz, cf, (e1j - e0) / 1000.0, eff_n ? eff_sum / eff_n : 0.0);
      fflush(stdout);
    }
  }
  smp.finish();
  printf("[matrix] victim part sms=%u aggressor part sms=%u\n", pv.sms, pa.sms);
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // line-buffered: a crash must not swallow the lines before it
  std::string mode = arg_str(argc, argv, "--mode=", "split");
  unsigned n0 = arg_int(argc, argv, "--n0=", 64);
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0));
  CR(cudaSetDevice(0)); CR(cudaFree(0));  // create the primary context (allocations live here)
  char name[128]; CK(cuDeviceGetName(name, sizeof name, dev));
  int drv; cuDriverGetVersion(&drv);
  printf("[info] device=%s driver_api=%d mode=%s\n", name, drv, mode.c_str());
  if (mode == "split") { mode_split(dev, n0); return 0; }
  if (mode == "blockmap") { mode_blockmap(dev, arg_int(argc, argv, "--secs=", 4), arg_str(argc, argv, "--only=", "")); return 0; }
  if (mode == "gemmscale") { mode_gemmscale(dev, n0); return 0; }
  if (mode == "mpscheck") { mode_mpscheck(dev, n0, arg_int(argc, argv, "--part=", 0), arg_int(argc, argv, "--secs=", 4)); return 0; }
  g_aoff = arg_int(argc, argv, "--aoff=", 0);
  g_vgroups = arg_str(argc, argv, "--vgroups=", ""); g_agroups = arg_str(argc, argv, "--agroups=", "");
  if (mode == "matrix") {
    CN(nvmlInit_v2()); nvmlDevice_t nd;
    // CUDA_VISIBLE_DEVICES remaps indices; match NVML device by PCI bus id.
    char bus[64]; CR(cudaDeviceGetPCIBusId(bus, sizeof bus, 0)); CN(nvmlDeviceGetHandleByPciBusId_v2(bus, &nd));
    unsigned lim = 0; nvmlDeviceGetEnforcedPowerLimit(nd, &lim);
    printf("[info] pci=%s enforced_power_limit=%.1f W\n", bus, lim / 1000.0);
    mode_matrix(dev, nd, n0, arg_int(argc, argv, "--na=", 0),
                split_list(arg_str(argc, argv, "--victims=", "none,ffma,hmma,gemm,triad")),
                split_list(arg_str(argc, argv, "--aggrs=", "none,sleep,ffma,hmma,gemm,triad")),
                arg_int(argc, argv, "--rounds=", 2), arg_int(argc, argv, "--cell=", 8), arg_str(argc, argv, "--tag=", "m"));
    nvmlShutdown(); return 0;
  }
  fprintf(stderr, "unknown mode\n"); return 1;
}
