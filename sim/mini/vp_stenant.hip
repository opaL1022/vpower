// vp_stenant.hip -- vp_htenant plus host-side idle gaps, for the partition-DVFS simulator's calibration (mini APU).
// --gap-us=N sleeps N us between kernels, so the GPU really idles (this is the idle-insertion throttle).
// ./vp_htenant --kind=ffma|triad|gemm --secs=10 --tag=A    (CU partition via env HSA_CU_MASK, e.g. "0:0-19")
// Prints: TENANT,<tag>,<kind>,<iters>,<secs>,<p50_ms>,<p99_ms>,<it/s>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

__global__ void k_ffma(float* o, int iters) {
  float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f;
  for (int i = 0; i < iters; ++i) { a = fmaf(a, b, c); b = fmaf(b, c, a); }
  if (a == 12345.f) o[0] = a + b;
}
__global__ void k_triad(float* a, const float* b, const float* c, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a[i] = b[i] + 1.5f * c[i];
}

static std::string arg(int argc, char** argv, const char* k, const char* d) {
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], k, strlen(k))) return argv[i] + strlen(k);
  return d;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  std::string kind = arg(argc, argv, "--kind=", "ffma"), tag = arg(argc, argv, "--tag=", "T");
  double secs = atof(arg(argc, argv, "--secs=", "10").c_str());
  int gap_us = atoi(arg(argc, argv, "--gap-us=", "0").c_str());
  hipStream_t st; hipStreamCreate(&st);
  float *o = nullptr, *a = nullptr, *b = nullptr, *c = nullptr;
  size_t n = 32ull << 20;
  hipMalloc(&o, 4);
  hipblasHandle_t h = nullptr;
  int gn = 4096;
  if (kind == "triad") { hipMalloc(&a, n * 4); hipMalloc(&b, n * 4); hipMalloc(&c, n * 4); hipMemset(b, 0, n * 4); hipMemset(c, 0, n * 4); }
  if (kind == "gemm") {
    size_t e = (size_t)gn * gn;
    hipMalloc(&a, e * 2); hipMalloc(&b, e * 2); hipMalloc(&c, e * 2);
    hipMemset(a, 0, e * 2); hipMemset(b, 0, e * 2);
    hipblasCreate(&h); hipblasSetStream(h, st);
  }
  auto step = [&]() {
    if (kind == "ffma") k_ffma<<<40 * 8, 256, 0, st>>>(o, 4000);
    else if (kind == "triad") k_triad<<<40 * 16, 256, 0, st>>>(a, b, c, n);
    else {
      const float one = 1.f, zero = 0.f;
      hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, gn, gn, gn, &one, a, HIP_R_16F, gn, b, HIP_R_16F, gn, &zero, c, HIP_R_16F, gn,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    }
  };
  for (int w = 0; w < 5; ++w) step();
  hipStreamSynchronize(st);
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
  std::vector<float> lat;
  double t0 = now();
  while (now() - t0 < secs) {
    hipEventRecord(e0, st); step(); hipEventRecord(e1, st); hipEventSynchronize(e1);
    float ms; hipEventElapsedTime(&ms, e0, e1); lat.push_back(ms);
    if (gap_us > 0) usleep(gap_us);
  }
  double wall = now() - t0;
  std::sort(lat.begin(), lat.end());
  printf("TENANT,%s,%s,%zu,%.2f,%.4f,%.4f,%.2f\n", tag.c_str(), kind.c_str(), lat.size(), wall, lat[lat.size() / 2],
         lat[lat.size() * 99 / 100], lat.size() / wall);
  return 0;
}
