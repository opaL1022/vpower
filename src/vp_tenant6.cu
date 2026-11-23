// vp_tenant.cu — a tenant process for vPower experiments.
// Runs one workload kind back-to-back on a green context built from explicit 8-SM groups and reports
// per-iteration latency. Knows nothing about vPower: metering/gating come from the LD_PRELOAD shim.
//
//   vp_tenant --groups=1,8,2,9 --kind=ffma|hmma|triad|gemm|gemmL2 --secs=6 [--tag=A]
//
// Build: nvcc -O3 -arch=sm_90 -std=c++17 vp_tenant.cu -lcuda -lcublas -o vp_tenant

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); \
  fprintf(stderr, "CU error %s at %s:%d: %s\n", s_, __FILE__, __LINE__, #x); exit(1);} } while (0)
#define CR(x) do { cudaError_t r_ = (x); if (r_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(r_), __FILE__, __LINE__, #x); exit(1);} } while (0)

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// kt (optional, mapped host memory): block 0 / thread 0 writes {globaltimer start, end} of this launch.
__global__ void k_ffma(float* out, int iters, unsigned long long* kt = nullptr) {
  unsigned long long g0 = 0, c0 = 0;
  if (kt && blockIdx.x == 0 && threadIdx.x == 0) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0)); c0 = clock64(); }
  float a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
  const float m = 0.999999f, c = 1e-7f;
  for (int i = 0; i < iters; ++i) {
    a0 = fmaf(a0, m, c); a1 = fmaf(a1, m, c); a2 = fmaf(a2, m, c); a3 = fmaf(a3, m, c);
    a4 = fmaf(a4, m, c); a5 = fmaf(a5, m, c); a6 = fmaf(a6, m, c); a7 = fmaf(a7, m, c);
  }
  float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s == 12345.678f) out[blockIdx.x] = s;
  if (kt && blockIdx.x == 0 && threadIdx.x == 0) {
    unsigned long long c1 = clock64(), g1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
    kt[0] = g0; kt[1] = g1; kt[2] = c1 - c0;
  }
}

__global__ void k_hmma(float* out, int iters) {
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
}

__global__ void k_triad(float4* a, const float4* b, const float4* c, size_t n, float s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float4 x = b[i], y = c[i];
    a[i] = make_float4(x.x + s * y.x, x.y + s * y.y, x.z + s * y.z, x.w + s * y.w);
  }
}

// Decode attention proxy: one query per (sequence, kv-head), head dim 128, KV cache length L (bf16).
// Block = 4 warps; warp w handles tokens w, w+4, ...; each lane owns 4 dims; online softmax per warp, merged at the end.
__global__ void k_attn(const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, float* out, int L) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const size_t base = (size_t)blockIdx.x * L * 128;
  float q[4]; for (int i = 0; i < 4; ++i) q[i] = 0.01f * (lane * 4 + i + 1);
  float m = -1e30f, ssum = 0.f, acc[4] = {0, 0, 0, 0};
  for (int t = w; t < L; t += 4) {
    const __nv_bfloat16* kp = K + base + (size_t)t * 128 + lane * 4;
    const __nv_bfloat16* vp = V + base + (size_t)t * 128 + lane * 4;
    float d = 0.f; for (int i = 0; i < 4; ++i) d += __bfloat162float(kp[i]) * q[i];
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    float mn = fmaxf(m, d), sc = __expf(m - mn), p = __expf(d - mn);
    ssum = ssum * sc + p;
    for (int i = 0; i < 4; ++i) acc[i] = acc[i] * sc + p * __bfloat162float(vp[i]);
    m = mn;
  }
  __shared__ float sm_m[4], sm_s[4], sm_acc[4][128];
  if (lane == 0) { sm_m[w] = m; sm_s[w] = ssum; }
  for (int i = 0; i < 4; ++i) sm_acc[w][lane * 4 + i] = acc[i];
  __syncthreads();
  if (w == 0) {
    float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3])), S = 0.f, o[4] = {0, 0, 0, 0};
    for (int j = 0; j < 4; ++j) { float c = __expf(sm_m[j] - M); S += sm_s[j] * c; for (int i = 0; i < 4; ++i) o[i] += sm_acc[j][lane * 4 + i] * c; }
    for (int i = 0; i < 4; ++i) out[(size_t)blockIdx.x * 128 + lane * 4 + i] = o[i] / S;
  }
}

// Records which SM each block ran on (into mapped host memory) -> confinement check for transparent vGPU.
__global__ void k_smid(unsigned* out) {
  unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  if (threadIdx.x == 0) out[blockIdx.x] = id;
  unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while (true) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); if (t - t0 > 200000) break; __nanosleep(1000); }
}

// Near-zero-power occupier: keeps the GPU "active" without SM work (measures the shared active baseline).
__global__ void k_sleep(long long ns) {
  unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while (true) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); if ((long long)(t - t0) >= ns) break; __nanosleep(2000); }
}

__global__ void k_fill_bf16(__nv_bfloat16* p, size_t n, unsigned seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    unsigned x = (unsigned)i * 2654435761u ^ seed; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
    p[i] = __float2bfloat16(((x & 0xffff) / 65535.f - 0.5f));
  }
}

static std::string arg(int argc, char** argv, const char* k, const char* d) {
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], k, strlen(k))) return argv[i] + strlen(k);
  return d;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  std::string groups = arg(argc, argv, "--groups=", "1,8"), kind = arg(argc, argv, "--kind=", "ffma"), tag = arg(argc, argv, "--tag=", "T");
  double secs = atof(arg(argc, argv, "--secs=", "6").c_str());
  std::string dump = arg(argc, argv, "--dump=", "");
  const int gap_us = atoi(arg(argc, argv, "--gap_us=", "0").c_str());  // idle gap between iterations (tunes bandwidth demand)
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CR(cudaSetDevice(0)); CR(cudaFree(0));

  // --groups=native: behave like an unmodified app (plain stream, size grids by the SM count the device reports);
  // otherwise build a green context from explicit 8-SM groups (index = nb means the remainder).
  cudaStream_t st; unsigned sms = 0;
  if (groups == "native") {
    int n = 0; CR(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0)); sms = n;
    CR(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  } else {
    CUdevResource all; CK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
    CUdevResource g[32], rem; unsigned nb = 32;
    CK(cuDevSmResourceSplitByCount(g, &nb, &all, &rem, 0, 8));
    std::vector<CUdevResource> rs;
    for (size_t i = 0; i <= groups.size();) {
      size_t j = groups.find(',', i); if (j == std::string::npos) j = groups.size();
      int id = atoi(groups.substr(i, j - i).c_str()); CUdevResource& r = (id == (int)nb) ? rem : g[id];
      rs.push_back(r); sms += r.sm.smCount; i = j + 1;
    }
    CUdevResourceDesc d; CK(cuDevResourceGenerateDesc(&d, rs.data(), rs.size()));
    CUgreenCtx gc; CK(cuGreenCtxCreate(&gc, d, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream cs; CK(cuGreenCtxStreamCreate(&cs, gc, CU_STREAM_NON_BLOCKING, 0));
    st = (cudaStream_t)cs;
  }
  printf("[tenant] %s groups=%s sms_seen=%u\n", tag.c_str(), groups.c_str(), sms);

  float* scratch; CR(cudaMalloc(&scratch, 1 << 20));
  unsigned long long* kt = nullptr; CR(cudaHostAlloc((void**)&kt, 64, cudaHostAllocMapped | cudaHostAllocPortable)); kt[0] = kt[1] = 0;
  unsigned* smids = nullptr; CR(cudaHostAlloc((void**)&smids, 132 * 8 * 4, cudaHostAllocMapped | cudaHostAllocPortable));
  std::vector<int> seen(256, 0);
  size_t n4 = (512ull << 20) / sizeof(float4); float4 *ta = nullptr, *tb = nullptr, *tc = nullptr;
  __nv_bfloat16 *A = nullptr, *B = nullptr, *C = nullptr; int gn = 0;
  cublasHandle_t h = nullptr;
  if (kind == "triad" || kind == "mix") { CR(cudaMalloc(&ta, n4 * 16)); CR(cudaMalloc(&tb, n4 * 16)); CR(cudaMalloc(&tc, n4 * 16)); CR(cudaMemset(tb, 0, n4 * 16)); CR(cudaMemset(tc, 0, n4 * 16)); }
  // attention / MoE decode proxies
  const int AB = 64, AH = 8, AL = 4096;                       // sequences, kv heads, context
  const int EE = 32, EK = 4096, EN = 1536, ET = 8;            // experts, hidden, expert width, tokens per expert
  __nv_bfloat16 *Kc = nullptr, *Vc = nullptr, *EW = nullptr, *EX = nullptr, *EY = nullptr; float* aout = nullptr;
  if (kind == "attn" || kind == "decstep") {
    size_t e = (size_t)AB * AH * AL * 128;
    CR(cudaMalloc(&Kc, e * 2)); CR(cudaMalloc(&Vc, e * 2)); k_fill_bf16<<<1024, 256>>>(Kc, e, 11u); k_fill_bf16<<<1024, 256>>>(Vc, e, 13u);
    CR(cudaMalloc(&aout, (size_t)AB * AH * 128 * 4));
  }
  if (kind == "moe" || kind == "decstep") {
    size_t ew = (size_t)EE * EN * EK, ex = (size_t)EE * EK * ET, ey = (size_t)EE * EN * ET;
    CR(cudaMalloc(&EW, ew * 2)); CR(cudaMalloc(&EX, ex * 2)); CR(cudaMalloc(&EY, ey * 2));
    k_fill_bf16<<<1024, 256>>>(EW, ew, 17u); k_fill_bf16<<<1024, 256>>>(EX, ex, 19u);
    if (!h) { if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; } cublasSetStream(h, st); }
  }
  int gb = 0;  // decode-like GEMV batch: weights gn x gn (128 MB bf16, far above L2), activations gn x gb
  if (kind == "gemv32" || kind == "gemv128") {
    gn = 8192; gb = kind == "gemv32" ? 32 : 128;
    size_t ew = (size_t)gn * gn, ea = (size_t)gn * gb;
    CR(cudaMalloc(&A, ew * 2)); k_fill_bf16<<<1024, 256>>>(A, ew, 3u);
    CR(cudaMalloc(&B, ea * 2)); k_fill_bf16<<<1024, 256>>>(B, ea, 5u);
    CR(cudaMalloc(&C, ea * 2));
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; }
    cublasSetStream(h, st);
  }
  if (kind == "gemm" || kind == "gemmL2" || kind == "mix") {
    gn = kind == "gemmL2" ? 2048 : 8192; size_t e = (size_t)gn * gn;
    for (auto** p : {&A, &B, &C}) { CR(cudaMalloc(p, e * 2)); k_fill_bf16<<<1024, 256>>>(*p, e, 7u + (unsigned)(size_t)p); }
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; }
    cublasSetStream(h, st);
  }
  CR(cudaDeviceSynchronize());
  auto step = [&]() {
    if (kind == "ffma") k_ffma<<<sms * 4, 256, 0, st>>>(scratch, 20000, dump.empty() ? nullptr : kt);
    else if (kind == "hmma") k_hmma<<<sms * 4, 128, 0, st>>>(scratch, 4000);
    else if (kind == "attn" || kind == "moe" || kind == "decstep") {
      if (kind != "moe") k_attn<<<AB * AH, 128, 0, st>>>(Kc, Vc, aout, AL);
      if (kind != "attn") { const float one = 1.f, zero = 0.f;  // per expert: Y[EN x ET] = W[EN x EK] * X[EK x ET]
        cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, EN, ET, EK, &one, EW, CUDA_R_16BF, EN, (long long)EN * EK,
                                   EX, CUDA_R_16BF, EK, (long long)EK * ET, &zero, EY, CUDA_R_16BF, EN, (long long)EN * ET, EE,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); }
    }
    else if (kind == "smid") { k_smid<<<132 * 4, 64, 0, st>>>(smids); }
    else if (kind == "sleep") k_sleep<<<sms, 64, 0, st>>>(2000000LL);
    else if (kind == "triad") k_triad<<<sms * 8, 256, 0, st>>>(ta, tb, tc, n4, 1.5f);
    else if (kind == "mix") {  // one bandwidth kernel + one compute/power kernel per iteration (channel-aware gate test)
      for (int r = 0; r < 4; ++r) k_triad<<<sms * 8, 256, 0, st>>>(ta, tb, tc, n4, 1.5f);
      const float one = 1.f, zero = 0.f;
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, gn, gn, gn, &one, A, CUDA_R_16BF, gn, B, CUDA_R_16BF, gn, &zero, C, CUDA_R_16BF, gn,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); }
    else if (gb) { const float one = 1.f, zero = 0.f;  // C[gn x gb] = W[gn x gn] * X[gn x gb]
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, gn, gb, gn, &one, A, CUDA_R_16BF, gn, B, CUDA_R_16BF, gn, &zero, C, CUDA_R_16BF, gn,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); }
    else { const float one = 1.f, zero = 0.f;
      cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, gn, gn, gn, &one, A, CUDA_R_16BF, gn, B, CUDA_R_16BF, gn, &zero, C, CUDA_R_16BF, gn,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); }
  };
  // graphsmid: capture the smid kernel into a CUDA graph, replay it (does a graph launched into the vGPU stay confined?)
  cudaGraphExec_t gexec = nullptr;
  if (kind == "graphsmid") {
    cudaGraph_t g; CR(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    k_smid<<<132 * 4, 64, 0, st>>>(smids); k_smid<<<132 * 4, 64, 0, st>>>(smids);
    CR(cudaStreamEndCapture(st, &g)); CR(cudaGraphInstantiate(&gexec, g, 0));
  }
  for (int i = 0; i < 5; ++i) { if (gexec) CR(cudaGraphLaunch(gexec, st)); else step(); }
  CR(cudaStreamSynchronize(st));

  cudaEvent_t e1, e2; CR(cudaEventCreate(&e1)); CR(cudaEventCreate(&e2));
  std::vector<float> lat, krun, gap, kmhz; std::vector<double> tend; double t0 = now_s(); unsigned long long prev_end = 0;
  while (now_s() - t0 < secs) {
    if (gap_us) { double tg = now_s() + gap_us * 1e-6; while (now_s() < tg) {} }  // spin: precise sub-ms gap
    CR(cudaEventRecord(e1, st)); if (gexec) CR(cudaGraphLaunch(gexec, st)); else step(); CR(cudaEventRecord(e2, st)); CR(cudaEventSynchronize(e2));
    float ms; CR(cudaEventElapsedTime(&ms, e1, e2)); lat.push_back(ms);
    if (kind == "smid" || kind == "graphsmid") for (int b = 0; b < 132 * 4; ++b) seen[smids[b] & 255] = 1;
    if (!dump.empty()) {
      tend.push_back(now_s());
      unsigned long long a = kt[0], b = kt[1];
      krun.push_back(b > a ? (b - a) / 1e6f : 0.f);                       // block 0 run time
      kmhz.push_back(b > a ? (float)kt[2] / (float)(b - a) * 1e3f : 0.f);  // block 0 real SM clock
      gap.push_back(prev_end && a > prev_end ? (a - prev_end) / 1e6f : 0.f);  // previous end -> this start
      prev_end = b;
    }
  }
  if (!dump.empty()) {  // steady-clock seconds (same clock as vp_ctl's abs column) + latency
    if (FILE* f = fopen(dump.c_str(), "w")) {
      fprintf(f, "abs,lat_ms,krun0_ms,gap_ms,k_mhz\n");
      for (size_t i = 0; i < lat.size(); ++i)
        fprintf(f, "%.6f,%.4f,%.4f,%.4f,%.0f\n", tend[i], lat[i], krun.empty() ? 0.f : krun[i], gap.empty() ? 0.f : gap[i], kmhz.empty() ? 0.f : kmhz[i]);
      fclose(f);
    }
  }
  double wall = now_s() - t0;
  std::vector<float> s = lat; std::sort(s.begin(), s.end());
  if (kind == "smid" || kind == "graphsmid") {
    int n = 0, lo = 999, hi = -1; for (int i = 0; i < 256; ++i) if (seen[i]) { ++n; lo = std::min(lo, i); hi = std::max(hi, i); }
    printf("SMIDS,%s,distinct=%d,min=%d,max=%d,list=", tag.c_str(), n, lo, hi);
    for (int i = 0; i < 256; ++i) if (seen[i]) printf("%d;", i); printf("\n");
  }
  printf("TENANT,%s,%s,%u,%zu,%.3f,%.4f,%.4f,%.4f\n", tag.c_str(), kind.c_str(), sms, lat.size(), wall,
         s[s.size() / 2], s[s.size() * 99 / 100], lat.size() / wall);
  return 0;
}
