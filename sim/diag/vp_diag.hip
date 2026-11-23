// vp_diag.hip -- interference diagnostics on the mini APU. Same kernels as vp_stenant, plus knobs:
//   --kind=ffma|triad|gemm --secs=S --gap-us=N --tag=T
//   --gemm-n=4096      matrix order
//   --triad-mb=128     per-array footprint (MB)
//   --ffma-iters=4000  kernel length
//   --kind=stride --stride=B  read-only strided load over --triad-mb
//   --threads=2 --mask0=0-19 --mask1=20-39   two streams in ONE process, CU masks via hipExtStreamCreateWithCUMask.
//   Otherwise one stream, CU partition from env HSA_CU_MASK.
// Prints per stream: TENANT,<tag>,<kind>,<iters>,<secs>,<p50_ms>,<p99_ms>,<it/s>
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <hipblas/hipblas.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

__global__ void k_ffma(float* o, int iters) {
  float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f;
  for (int i = 0; i < iters; ++i) { a = fmaf(a, b, c); b = fmaf(b, c, a); }
  if (a == 12345.f) o[0] = a + b;
}
__global__ void k_triad(float* a, const float* b, const float* c, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a[i] = b[i] + 1.5f * c[i];
}
// Read-only, one read per line index i at address i*step (wraps): --kind=stride --stride=<bytes> --triad-mb=<footprint per array>
__global__ void k_stride(const unsigned* a, size_t lines, size_t step, size_t words, unsigned* o) {
  unsigned s = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < lines; i += (size_t)gridDim.x * blockDim.x) s ^= a[(i * step) % words];
  if (s == 0x12345u) o[0] = s;
}
static std::string arg(int argc, char** argv, const char* k, const char* d) {
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], k, strlen(k))) return argv[i] + strlen(k);
  return d;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Opt { std::string kind, tag; double secs; int gap, gn, iters; size_t tn, stride; };
static void worker(const Opt& p, hipStream_t st) {
  float *o = nullptr, *a = nullptr, *b = nullptr, *c = nullptr;
  hipMalloc(&o, 4);
  hipblasHandle_t h = nullptr;
  if (p.kind == "triad") { hipMalloc(&a, p.tn * 4); hipMalloc(&b, p.tn * 4); hipMalloc(&c, p.tn * 4); hipMemset(b, 0, p.tn * 4); hipMemset(c, 0, p.tn * 4); }
  unsigned* sa = nullptr;
  if (p.kind == "stride") { hipMalloc(&sa, p.tn * 4); hipMemset(sa, 1, p.tn * 4); }
  if (p.kind == "gemm") {
    size_t e = (size_t)p.gn * p.gn;
    hipMalloc(&a, e * 2); hipMalloc(&b, e * 2); hipMalloc(&c, e * 2);
    hipMemset(a, 0, e * 2); hipMemset(b, 0, e * 2);
    hipblasCreate(&h); hipblasSetStream(h, st);
  }
  auto step = [&]() {
    if (p.kind == "ffma") k_ffma<<<40 * 8, 256, 0, st>>>(o, p.iters);
    else if (p.kind == "stride") k_stride<<<40 * 16, 256, 0, st>>>(sa, p.tn * 4 / p.stride, p.stride / 4, p.tn, (unsigned*)o);
    else if (p.kind == "triad") k_triad<<<40 * 16, 256, 0, st>>>(a, b, c, p.tn);
    else {
      const float one = 1.f, zero = 0.f;
      hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, p.gn, p.gn, p.gn, &one, a, HIP_R_16F, p.gn, b, HIP_R_16F, p.gn, &zero, c, HIP_R_16F, p.gn,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    }
  };
  for (int w = 0; w < 5; ++w) step();
  hipStreamSynchronize(st);
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
  std::vector<float> lat;
  double t0 = now();
  while (now() - t0 < p.secs) {
    hipEventRecord(e0, st); step(); hipEventRecord(e1, st); hipEventSynchronize(e1);
    float ms; hipEventElapsedTime(&ms, e0, e1); lat.push_back(ms);
    if (p.gap > 0) usleep(p.gap);
  }
  double wall = now() - t0;
  std::sort(lat.begin(), lat.end());
  printf("TENANT,%s,%s,%zu,%.2f,%.4f,%.4f,%.2f\n", p.tag.c_str(), p.kind.c_str(), lat.size(), wall, lat[lat.size() / 2], lat[lat.size() * 99 / 100], lat.size() / wall);
  fflush(stdout);
}
static hipStream_t mk(const std::string& m) {
  int lo = 0, hi = 39; sscanf(m.c_str(), "%d-%d", &lo, &hi);
  std::vector<uint32_t> bits(2, 0);
  for (int i = lo; i <= hi; ++i) bits[i / 32] |= 1u << (i % 32);
  hipStream_t s; hipError_t e = hipExtStreamCreateWithCUMask(&s, 2, bits.data());
  if (e != hipSuccess) { fprintf(stderr, "mask stream failed %d\n", e); exit(3); }
  return s;
}
int main(int argc, char** argv) {
  Opt p;
  p.kind = arg(argc, argv, "--kind=", "ffma"); p.tag = arg(argc, argv, "--tag=", "T");
  p.secs = atof(arg(argc, argv, "--secs=", "10").c_str()); p.gap = atoi(arg(argc, argv, "--gap-us=", "0").c_str());
  p.gn = atoi(arg(argc, argv, "--gemm-n=", "4096").c_str()); p.iters = atoi(arg(argc, argv, "--ffma-iters=", "4000").c_str());
  p.tn = (size_t)atoi(arg(argc, argv, "--triad-mb=", "128").c_str()) * (1u << 18);
  p.stride = (size_t)atoi(arg(argc, argv, "--stride=", "128").c_str());
  int th = atoi(arg(argc, argv, "--threads=", "1").c_str());
  if (th == 1) { hipStream_t st; hipStreamCreate(&st); worker(p, st); return 0; }
  std::string k1 = arg(argc, argv, "--kind1=", p.kind.c_str());
  hipStream_t s0 = mk(arg(argc, argv, "--mask0=", "0-19")), s1 = mk(arg(argc, argv, "--mask1=", "20-39"));
  Opt p0 = p, p1 = p; p0.tag = p.tag + "a"; p1.tag = p.tag + "b"; p1.kind = k1;
  std::thread a(worker, std::cref(p0), s0), b(worker, std::cref(p1), s1);
  a.join(); b.join();
  return 0;
}
