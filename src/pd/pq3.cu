// pq3.cu -- PRIO deadlock microbench v3 (pd/MULTIGPU_P2_DESIGN.md section 35). Standalone, one GPU.
// Build: nvcc -O2 -arch=sm_90 -std=c++17 pq3.cu -lcuda -o pq3
// Modes (one JSON line per sub-run on stdout):
//   pq3 map K REPS                    -- GPC map: cluster-K kernel, 1 CTA/SM (big dyn smem), log smid per cluster
//   pq3 shape FREE PK SPIN_MS TAG REP -- CA-like spinner (132x256) occupies every SM except the FREE set
//                                        (comma list or "none"); then P kernel PK (nccl4 | nccl1 | small) is launched
//                                        on another stream; did P start before the spinner ended?
//   pq3 lock SPIN_MS NK TAG REP       -- stream S blocked behind a SPIN_MS kernel; thread P keeps cuGraphLaunch-ing
//                                        an NK-kernel graph onto S; thread E does cuEventCreate/Destroy every 1 ms.
//                                        Does cuGraphLaunch block, and does cuEventCreate block with it?
#include <cuda.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("{\"error\":\"%s\",\"line\":%d}\n", cudaGetErrorString(e_), __LINE__); fflush(stdout); exit(2); } } while (0)

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ unsigned smid() { unsigned s; asm volatile("mov.u32 %0, %smid;" : "=r"(s)); return s; }

// ---------------- map ----------------
__global__ void k_map(int* out) {
  extern __shared__ char dyn[];
  if (threadIdx.x == 0) { dyn[0] = 1; out[blockIdx.x] = (int)smid() + dyn[0] - 1; }
  // hold the SM a little so the whole cluster wave is resident together
  unsigned long long t0 = gtime(); while (gtime() - t0 < 200000ULL) {}
}

static int do_map(int K, int reps) {
  int dsm = 200 * 1024;
  CK(cudaFuncSetAttribute(k_map, cudaFuncAttributeMaxDynamicSharedMemorySize, dsm));
  if (K > 8) CK(cudaFuncSetAttribute(k_map, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchConfig_t cfg = {}; cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = K; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.blockDim = dim3(32); cfg.dynamicSmemBytes = dsm; cfg.attrs = at; cfg.numAttrs = 1;
  cfg.gridDim = dim3(K);
  int ncl = 0; CK(cudaOccupancyMaxActiveClusters(&ncl, (void*)k_map, &cfg));
  cfg.gridDim = dim3(K * ncl);
  int* d; CK(cudaMalloc(&d, sizeof(int) * K * ncl));
  std::vector<int> h(K * ncl);
  for (int r = 0; r < reps; r++) {
    CK(cudaMemset(d, 0xff, sizeof(int) * K * ncl));
    CK(cudaLaunchKernelEx(&cfg, k_map, d)); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), d, sizeof(int) * K * ncl, cudaMemcpyDeviceToHost));
    printf("{\"mode\":\"map\",\"K\":%d,\"rep\":%d,\"max_active_clusters\":%d,\"clusters\":[", K, r, ncl);
    for (int c = 0; c < ncl; c++) {
      printf("%s[", c ? "," : "");
      for (int i = 0; i < K; i++) printf("%s%d", i ? "," : "", h[c * K + i]);
      printf("]");
    }
    printf("]}\n"); fflush(stdout);
  }
  return 0;
}

// ---------------- shape ----------------
struct Shared {           // device-global bookkeeping
  unsigned long long deadline;  // set by the first spinner CTA
  unsigned long long p_start_min, p_start_max, p_end_max;
  unsigned p_ctas;
  int occ[1024];          // smid of each spinner CTA that stayed (-1 = exited: was on a FREE SM)
};
__device__ Shared g;

// CA-like: 256 threads, ~35 regs, no smem. CTAs on a FREE SM exit at once; the rest spin until the deadline.
__global__ void __launch_bounds__(256) k_spin_sel(unsigned long long ns, const unsigned char* freemask, volatile unsigned* started) {
  unsigned s = smid();
  __shared__ int stay;
  if (threadIdx.x == 0) {
    stay = freemask[s] ? 0 : 1;
    g.occ[blockIdx.x] = stay ? (int)s : -1;
    unsigned long long t = gtime() + ns;
    atomicCAS(&g.deadline, 0ULL, t);
    __threadfence_system();
    atomicAdd((unsigned*)started, 1u);
  }
  __syncthreads();
  if (!stay) return;
  // a few live values so the register count lands near the real CA kernel (35)
  float a[28];
#pragma unroll
  for (int i = 0; i < 28; i++) a[i] = (float)(threadIdx.x + i);
  unsigned long long dl = *(volatile unsigned long long*)&g.deadline;
  while (gtime() < dl) {
#pragma unroll
    for (int i = 0; i < 28; i++) a[i] = a[i] * 0.999f + a[(i + 1) % 28];
  }
  float sacc = 0.f;
#pragma unroll
  for (int i = 0; i < 28; i++) sacc += a[i];
  if (sacc == 12345.f) g.occ[1023] = 1;
}

// NCCL-like: 544 threads, register count capped at 96 with enough pressure to use them, 14144 B static smem.
template <int NV>
__device__ __forceinline__ void p_body() {
  __shared__ float sbuf[14144 / 4];
  unsigned long long t0 = gtime();
  if (threadIdx.x == 0) { atomicMin(&g.p_start_min, t0); atomicMax(&g.p_start_max, t0); atomicAdd(&g.p_ctas, 1u); }
  float v[NV];
#pragma unroll
  for (int i = 0; i < NV; i++) v[i] = (float)(threadIdx.x * NV + i);
  for (int it = 0; it < 64; it++) {
#pragma unroll
    for (int i = 0; i < NV; i++) v[i] = v[i] * 1.0001f + v[(i + 3) % NV];
  }
  float sacc = 0.f;
#pragma unroll
  for (int i = 0; i < NV; i++) sacc += v[i];
  sbuf[threadIdx.x % (14144 / 4)] = sacc;
  __syncthreads();
  if (sbuf[(threadIdx.x + 1) % (14144 / 4)] == 12345.f) g.occ[1022] = 1;
  if (threadIdx.x == 0) atomicMax(&g.p_end_max, gtime());
}
__global__ void __maxnreg__(96) k_ncclish() { p_body<88>(); }
__global__ void k_small() {
  unsigned long long t0 = gtime();
  if (threadIdx.x == 0) { atomicMin(&g.p_start_min, t0); atomicMax(&g.p_start_max, t0); atomicAdd(&g.p_ctas, 1u); atomicMax(&g.p_end_max, gtime()); }
}

static int do_shape(const char* freestr, const char* pk, double spin_ms, const char* tag, int rep) {
  int nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
  std::vector<unsigned char> fm(1024, 0); std::vector<int> fl;
  if (strcmp(freestr, "none")) {
    std::string s(freestr); size_t p = 0;
    while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); int x = atoi(s.substr(p, q - p).c_str()); fm[x] = 1; fl.push_back(x); p = q + 1; }
  }
  unsigned char* dfm; CK(cudaMalloc(&dfm, 1024)); CK(cudaMemcpy(dfm, fm.data(), 1024, cudaMemcpyHostToDevice));
  unsigned* hstart; CK(cudaHostAlloc(&hstart, 64, cudaHostAllocMapped)); *hstart = 0;
  unsigned* dstart; CK(cudaHostGetDevicePointer((void**)&dstart, hstart, 0));
  Shared z; memset(&z, 0, sizeof(z)); z.p_start_min = ~0ULL; for (int i = 0; i < 1024; i++) z.occ[i] = -2;
  CK(cudaMemcpyToSymbol(g, &z, sizeof(z)));
  int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  cudaStream_t sD, sP;
  CK(cudaStreamCreateWithPriority(&sD, cudaStreamNonBlocking, hi));   // D: highest priority (like decode -3)
  CK(cudaStreamCreateWithPriority(&sP, cudaStreamNonBlocking, lo));   // P: priority 0
  CK(cudaDeviceSynchronize());
  {  // v3b warm-up (section 37): launch every kernel once, idle GPU, so no first-launch module load happens later
    k_spin_sel<<<nsm, 256, 0, sD>>>(1000ULL, dfm, dstart); CK(cudaGetLastError());
    cudaLaunchConfig_t w = {}; cudaLaunchAttribute wa[1]; w.stream = sP;
    w.gridDim = dim3(1); w.blockDim = dim3(128); w.numAttrs = 0; CK(cudaLaunchKernelEx(&w, k_small));
    for (int cl = 1; cl <= 4; cl *= 4) {
      wa[0].id = cudaLaunchAttributeClusterDimension; wa[0].val.clusterDim.x = cl; wa[0].val.clusterDim.y = 1; wa[0].val.clusterDim.z = 1;
      w.gridDim = dim3(24); w.blockDim = dim3(544); w.attrs = wa; w.numAttrs = 1; CK(cudaLaunchKernelEx(&w, k_ncclish));
    }
    CK(cudaDeviceSynchronize());
    *hstart = 0; CK(cudaMemcpyToSymbol(g, &z, sizeof(z))); CK(cudaDeviceSynchronize());
  }
  int grid = nsm;  // like the real CA: grid = #SMs
  unsigned long long ns = (unsigned long long)(spin_ms * 1e6);
  double t0 = now_ms();
  k_spin_sel<<<grid, 256, 0, sD>>>(ns, dfm, dstart);
  CK(cudaGetLastError());
  bool resident = false;
  while (now_ms() - t0 < 1000) { if (*(volatile unsigned*)hstart >= (unsigned)grid) { resident = true; break; } }
  double t_res = now_ms() - t0;
  while (now_ms() - t0 < t_res + 20) {}
  // P launch
  cudaLaunchConfig_t cfg = {}; cudaLaunchAttribute at[1]; cfg.stream = sP;
  cudaError_t le;
  if (!strcmp(pk, "small")) {
    cfg.gridDim = dim3(1); cfg.blockDim = dim3(128); cfg.numAttrs = 0;
    le = cudaLaunchKernelEx(&cfg, k_small);
  } else {
    int cl = !strcmp(pk, "nccl4") ? 4 : 1;
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(24); cfg.blockDim = dim3(544); cfg.attrs = at; cfg.numAttrs = 1;
    le = cudaLaunchKernelEx(&cfg, k_ncclish);
  }
  double t_launch = now_ms() - t0;
  CK(le);
  CK(cudaStreamSynchronize(sP));
  double t_pdone = now_ms() - t0;
  CK(cudaDeviceSynchronize());
  double t_all = now_ms() - t0;
  CK(cudaMemcpyFromSymbol(&z, g, sizeof(z)));
  // free SMs actually observed: SMs with no staying spinner CTA
  std::vector<int> cnt(nsm, 0); int exited = 0;
  for (int i = 0; i < grid; i++) { if (z.occ[i] >= 0 && z.occ[i] < nsm) cnt[z.occ[i]]++; else if (z.occ[i] == -1) exited++; }
  std::vector<int> freeact; int dbl = 0;
  for (int i = 0; i < nsm; i++) { if (!cnt[i]) freeact.push_back(i); if (cnt[i] > 1) dbl++; }
  double lead_ms = ((double)z.deadline - (double)z.p_start_min) / 1e6;     // >0: P started before spinner end
  double lead_last_ms = ((double)z.deadline - (double)z.p_start_max) / 1e6;
  const char* cls = lead_ms > 100 ? (lead_last_ms > 100 ? "progress" : "partial") : (lead_ms < 1 ? "stall" : "partial");
  printf("{\"mode\":\"shape\",\"tag\":\"%s\",\"rep\":%d,\"pk\":\"%s\",\"free_req\":\"%s\",\"spin_ms\":%.0f,\"resident\":%s,\"t_resident_ms\":%.2f,"
         "\"t_launch_ms\":%.2f,\"t_pdone_ms\":%.2f,\"t_all_ms\":%.2f,\"p_ctas\":%u,\"lead_first_ms\":%.2f,\"lead_last_ms\":%.2f,"
         "\"p_dur_ms\":%.3f,\"exited\":%d,\"sm_with_2\":%d,\"free_actual\":[",
         tag, rep, pk, freestr, spin_ms, resident ? "true" : "false", t_res, t_launch, t_pdone, t_all, z.p_ctas, lead_ms, lead_last_ms,
         ((double)z.p_end_max - (double)z.p_start_min) / 1e6, exited, dbl);
  for (size_t i = 0; i < freeact.size(); i++) printf("%s%d", i ? "," : "", freeact[i]);
  printf("],\"class\":\"%s\"}\n", cls); fflush(stdout);
  return 0;
}

// ---------------- lock ----------------
__global__ void k_tiny(int* x) { if (threadIdx.x == 0) atomicAdd(x, 1); }
__global__ void k_spin1(unsigned long long ns) { unsigned long long t0 = gtime(); while (gtime() - t0 < ns) {} }

static int do_lock(double spin_ms, int nk, const char* tag, int rep) {
  CUcontext ctx; CK(cudaFree(0)); cuCtxGetCurrent(&ctx);
  int* dx; CK(cudaMalloc(&dx, 4));
  cudaStream_t sS, sC; CK(cudaStreamCreateWithFlags(&sS, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&sC, cudaStreamNonBlocking));
  cudaGraph_t gr; cudaGraphExec_t ge;
  CK(cudaStreamBeginCapture(sC, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < nk; i++) k_tiny<<<1, 32, 0, sC>>>(dx);
  CK(cudaStreamEndCapture(sC, &gr)); CK(cudaGraphInstantiate(&ge, gr, 0));
  CK(cudaGraphUpload(ge, sS)); CK(cudaDeviceSynchronize());
  double t0 = now_ms();
  k_spin1<<<1, 32, 0, sS>>>((unsigned long long)(spin_ms * 1e6));
  std::atomic<bool> stop{false};
  std::vector<double> lt; lt.reserve(1 << 20); std::vector<double> lstart; lstart.reserve(1 << 20);
  std::vector<double> et, estart;
  std::thread P([&] {
    cuCtxSetCurrent(ctx);
    while (!stop.load() && now_ms() - t0 < spin_ms + 2000) {
      double a = now_ms(); cudaGraphLaunch(ge, sS); double b = now_ms();
      lstart.push_back(a - t0); lt.push_back(b - a);
      if (lt.size() >= 100000) break;
    }
  });
  std::thread E([&] {
    cuCtxSetCurrent(ctx);
    while (now_ms() - t0 < spin_ms + 1000) {
      double a = now_ms(); cudaEvent_t ev; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming); cudaEventDestroy(ev); double b = now_ms();
      estart.push_back(a - t0); et.push_back(b - a);
      double nx = b + 1.0; while (now_ms() < nx) {}
    }
  });
  E.join(); stop = true; P.join();
  CK(cudaDeviceSynchronize());
  double t_end = now_ms() - t0;
  // summarize
  double maxl = 0, maxl_at = 0; int first_blk = -1; double first_blk_at = -1;
  for (size_t i = 0; i < lt.size(); i++) { if (lt[i] > maxl) { maxl = lt[i]; maxl_at = lstart[i]; } if (first_blk < 0 && lt[i] > 10) { first_blk = (int)i; first_blk_at = lstart[i]; } }
  double maxe = 0, maxe_at = 0; int ne10 = 0;
  for (size_t i = 0; i < et.size(); i++) { if (et[i] > maxe) { maxe = et[i]; maxe_at = estart[i]; } if (et[i] > 10) ne10++; }
  printf("{\"mode\":\"lock\",\"tag\":\"%s\",\"rep\":%d,\"spin_ms\":%.0f,\"nk\":%d,\"n_launch\":%zu,\"max_launch_ms\":%.2f,\"max_launch_at_ms\":%.1f,"
         "\"first_launch_gt10ms_idx\":%d,\"first_launch_gt10ms_at\":%.1f,\"n_ev\":%zu,\"max_ev_ms\":%.2f,\"max_ev_at_ms\":%.1f,\"n_ev_gt10ms\":%d,\"t_end_ms\":%.1f}\n",
         tag, rep, spin_ms, nk, lt.size(), maxl, maxl_at, first_blk, first_blk_at, et.size(), maxe, maxe_at, ne10, t_end);
  fflush(stdout);
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: see header\n"); return 1; }
  CK(cudaSetDevice(0));
  if (!strcmp(argv[1], "map") && argc >= 4) return do_map(atoi(argv[2]), atoi(argv[3]));
  if (!strcmp(argv[1], "shape") && argc >= 7) return do_shape(argv[2], argv[3], atof(argv[4]), argv[5], atoi(argv[6]));
  if (!strcmp(argv[1], "lock") && argc >= 6) return do_lock(atof(argv[2]), atoi(argv[3]), argv[4], atoi(argv[5]));
  fprintf(stderr, "bad args\n"); return 1;
}
