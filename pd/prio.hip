// prio.hip -- does HIP stream priority work on gfx1151?  A background stream keeps the GPU full of long
// "GEMM-like" (ALU-bound, many long workgroups) or bandwidth-bound kernels; a probe stream launches a small kernel
// every ~2 ms; we measure the probe's host-observed latency (launch -> hipStreamSynchronize returns) and its
// GPU-side event time.  Cases: probe alone; bg + probe at the same priority; bg low / probe high; bg normal / probe high.
// build: hipcc --rocm-path=/opt/rocm/core-7.11 -O2 -D__AMDGCN_WAVEFRONT_SIZE=32 --offload-arch=gfx1151 prio.hip -o prio
// usage: ./prio [bg=alu|bw] [n_probe=300] [bg_wg_us≈target per-WG runtime, alu only]
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x) do { hipError_t ck_e_ = (x); if (ck_e_ != hipSuccess) { printf("HIP %s @%d: %s\n", #x, __LINE__, hipGetErrorString(ck_e_)); exit(1); } } while (0)

__global__ void k_alu(float* o, int iters) {
  float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f, d = 0.5f;
  for (int i = 0; i < iters; i++) { a = fmaf(a, b, c); d = fmaf(d, c, b); b = fmaf(b, d, a) * 1e-9f + 1.0f; }
  if (a == 123.f) o[blockIdx.x] = a + b + d;
}
__global__ void k_bw(const float4* __restrict__ x, float4* __restrict__ y, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float4 v = x[i]; v.x *= 1.0001f; y[i] = v;
  }
}
__global__ void k_probe(float* o, int iters) {
  float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f;
  for (int i = 0; i < iters; i++) a = fmaf(a, b, c);
  if (a == 123.f) o[blockIdx.x] = a;
}

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double pct(std::vector<double> v, double p) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1)))]; }

int main(int argc, char** argv) {
  const char* bg = argc > 1 ? argv[1] : "alu";
  int nprobe = argc > 2 ? atoi(argv[2]) : 300;
  int lo, hi;
  CK(hipDeviceGetStreamPriorityRange(&lo, &hi));
  printf("stream priority range: least=%d greatest=%d\n", lo, hi);
  float* o; CK(hipMalloc(&o, 1 << 20));
  size_t nbw = (size_t)64 << 20;  // 64M float4 = 1 GiB each
  float4 *x, *y; CK(hipMalloc(&x, nbw * 16)); CK(hipMalloc(&y, nbw * 16)); CK(hipMemset(x, 0, nbw * 16));
  const int BG_WG = 40 * 32, BG_IT = 200000;   // 1280 WGs x 256 thr; each WG ~ hundreds of us
  const int PR_WG = 4, PR_IT = 2000;
  hipStream_t s0; CK(hipStreamCreate(&s0));
  // calibrate
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  auto time_k = [&](int which) {
    CK(hipEventRecord(e0, s0));
    if (which == 0) k_alu<<<BG_WG, 256, 0, s0>>>(o, BG_IT);
    else if (which == 1) k_bw<<<40 * 16, 256, 0, s0>>>(x, y, nbw);
    else k_probe<<<PR_WG, 256, 0, s0>>>(o, PR_IT);
    CK(hipEventRecord(e1, s0)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); return ms;
  };
  for (int w = 0; w < 3; w++) { time_k(0); time_k(1); time_k(2); }
  printf("solo kernel times: bg_alu %.2f ms, bg_bw %.2f ms (%.0f GB/s), probe %.1f us\n", time_k(0), time_k(1),
         2.0 * nbw * 16 / (time_k(1) * 1e-3) / 1e9, time_k(2) * 1e3);
  int bgk = strcmp(bg, "bw") == 0 ? 1 : 0;

  struct Case { const char* name; bool use_bg; int bg_prio; int pr_prio; };
  std::vector<Case> cases = {{"probe alone", false, 0, 0},
                             {"bg+probe same prio (0,0)", true, 0, 0},
                             {"bg low / probe high", true, lo, hi},
                             {"bg normal / probe high", true, 0, hi},
                             {"bg high / probe low (control)", true, hi, lo},
                             {"bg normal / probe low", true, 0, lo},
                             {"bg low / probe normal", true, lo, 0},
                             {"bg high / probe normal", true, hi, 0}};
  for (auto& c : cases) {
    hipStream_t sb, sp;
    CK(hipStreamCreateWithPriority(&sb, hipStreamNonBlocking, c.bg_prio));
    CK(hipStreamCreateWithPriority(&sp, hipStreamNonBlocking, c.pr_prio));
    int qb, qp; CK(hipStreamGetPriority(sb, &qb)); CK(hipStreamGetPriority(sp, &qp));
    std::atomic<bool> stop{false};
    std::atomic<long> nbg{0};
    std::thread th;
    if (c.use_bg) th = std::thread([&] {
      hipEvent_t ev[4]; for (auto& e : ev) CK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
      long k = 0;
      while (!stop) {   // keep up to 4 bg kernels queued
        if (k >= 4) CK(hipEventSynchronize(ev[k % 4]));
        if (bgk == 0) k_alu<<<BG_WG, 256, 0, sb>>>(o, BG_IT); else k_bw<<<40 * 16, 256, 0, sb>>>(x, y, nbw);
        CK(hipEventRecord(ev[k % 4], sb)); k++; nbg = k;
      }
      CK(hipStreamSynchronize(sb));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    std::vector<double> host, gpu;
    hipEvent_t p0, p1; CK(hipEventCreate(&p0)); CK(hipEventCreate(&p1));
    srand(7);
    double t_start = now_us();
    for (int i = 0; i < nprobe; i++) {
      std::this_thread::sleep_for(std::chrono::microseconds(1000 + rand() % 2000));
      double t0 = now_us();
      CK(hipEventRecord(p0, sp));
      k_probe<<<PR_WG, 256, 0, sp>>>(o, PR_IT);
      CK(hipEventRecord(p1, sp));
      CK(hipStreamSynchronize(sp));
      host.push_back(now_us() - t0);
      float ms; CK(hipEventElapsedTime(&ms, p0, p1)); gpu.push_back(ms * 1e3);
    }
    double t_el = (now_us() - t_start) / 1e6;
    stop = true; if (th.joinable()) th.join();
    printf("%-32s prio(bg,probe)=(%d,%d) probe host us p50/p90/p99=%8.1f/%8.1f/%8.1f  gpu-event us p50/p99=%8.1f/%8.1f  bg kernels/s=%.1f\n",
           c.name, c.use_bg ? qb : 0, qp, pct(host, .5), pct(host, .9), pct(host, .99), pct(gpu, .5), pct(gpu, .99),
           nbg / t_el);
    CK(hipStreamDestroy(sb)); CK(hipStreamDestroy(sp));
  }
  return 0;
}
