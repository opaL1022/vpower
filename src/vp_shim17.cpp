// vp_shim.cpp — vPower LD_PRELOAD shim (the per-tenant half of the virtualization layer).
//
// Transparent to the application: cudart/cuBLAS obtain driver entry points with dlsym("cuGetProcAddress_v2")
// on a dlopen'ed libcuda, so we hook dlsym itself, wrap cuGetProcAddress(_v2), and hand back wrappers for
// cuLaunchKernel / cuLaunchKernelEx (default-stream and per-thread variants kept apart).
//
// Per tenant (env VP_TENANT=<name>; shim is a pass-through when unset):
//   S1 metering : per-kernel launch counts (by kernel name) in a shared-memory page /dev/shm/vp_<name>
//   canary      : every VP_PROBE_MS (default 100) a tiny probe kernel is launched on the tenant's own stream;
//                 each of its blocks measures the real SM clock (clock64 / globaltimer) -> eff_mhz
//   S2 gate     : before forwarding a launch, honour `pause` and `pace_us` written by the controller
//   vGPU        : env VP_GROUPS=<8-SM group ids> (assigned by the operator): the shim builds a green context
//                 from those groups, redirects every launch of the app into it (stream order preserved with
//                 event chaining) and reports the slice's SM count from cuDeviceGetAttribute. The app is
//                 unmodified and unaware.
//
// Build: g++ -O2 -shared -fPIC -std=c++17 vp_shim.cpp -I/usr/local/cuda/include -Wl,--version-script=vp_shim.map -ldl -lrt -o vp_shim.so

#include <cuda.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "vp_shm14.h"

// ------------------------------------------------------------------ real entry points

typedef void* (*dlsym_t)(void*, const char*);
typedef CUresult (*gpa2_t)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
typedef CUresult (*gpa1_t)(const char*, void**, int, cuuint64_t);
typedef CUresult (*launch_t)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);
typedef CUresult (*launchex_t)(const CUlaunchConfig*, CUfunction, void**, void**);

static dlsym_t real_dlsym = nullptr;
static gpa2_t real_gpa2 = nullptr;
static gpa1_t real_gpa1 = nullptr;
static launch_t real_launch[2] = {nullptr, nullptr};      // [0] default stream semantics, [1] per-thread (ptsz)
static launchex_t real_launchex[2] = {nullptr, nullptr};

static void init_real_dlsym() {
  if (real_dlsym) return;
  real_dlsym = (dlsym_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
  if (!real_dlsym) real_dlsym = (dlsym_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
}

// ------------------------------------------------------------------ tenant state

static VpShm* g_shm = nullptr;
static std::mutex g_mu;
static std::unordered_map<void*, int> g_kidx;  // CUfunction -> slot in g_shm->k
static bool g_on = false;
static int g_probe_ms = 100;
static double g_last_probe = 0;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void shm_init() {
  static bool done = false;
  if (done) return;
  done = true;
  const char* t = getenv("VP_TENANT");
  if (!t || !*t) return;
  if (const char* p = getenv("VP_PROBE_MS")) g_probe_ms = atoi(p);
  std::string path = std::string("/vp_") + t;
  int fd = shm_open(path.c_str(), O_CREAT | O_RDWR, 0600);
  if (fd < 0) { perror("vp_shim shm_open"); return; }
  if (ftruncate(fd, sizeof(VpShm)) != 0) { perror("vp_shim ftruncate"); close(fd); return; }
  void* m = mmap(nullptr, sizeof(VpShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (m == MAP_FAILED) { perror("vp_shim mmap"); return; }
  g_shm = (VpShm*)m;
  if (g_shm->magic != VP_MAGIC) { memset(g_shm, 0, sizeof(VpShm)); g_shm->magic = VP_MAGIC; }
  g_shm->pid = getpid();
  g_on = true;
  fprintf(stderr, "[vp_shim] tenant=%s shm=/dev/shm%s probe=%d ms\n", t, path.c_str(), g_probe_ms);
}

// ------------------------------------------------------------------ canary probe

// Each block's thread 0 spins 30 us on globaltimer, then writes {seq, dclk, dns, smid} (seq last, after membar.sys).
static const char* kProbePtx = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry vp_canary(.param .u64 out, .param .u64 seq)
{
  .reg .pred %p<2>; .reg .b32 %r<4>; .reg .b64 %rd<16>;
  ld.param.u64 %rd1, [out];
  ld.param.u64 %rd9, [seq];
  mov.u32 %r1, %ctaid.x;
  mul.wide.u32 %rd10, %r1, 32;
  add.u64 %rd1, %rd1, %rd10;
  mov.u32 %r2, %tid.x;
  setp.ne.u32 %p1, %r2, 0;
  @%p1 bra DONE;
  mov.u64 %rd2, %globaltimer;
  mov.u64 %rd3, %clock64;
LOOP:
  mov.u64 %rd4, %globaltimer;
  sub.u64 %rd5, %rd4, %rd2;
  setp.lt.u64 %p1, %rd5, 30000;
  @%p1 bra LOOP;
  mov.u64 %rd6, %clock64;
  sub.u64 %rd7, %rd6, %rd3;
  mov.u32 %r3, %smid;
  cvt.u64.u32 %rd8, %r3;
  st.volatile.global.u64 [%rd1+8], %rd7;
  st.volatile.global.u64 [%rd1+16], %rd5;
  st.volatile.global.u64 [%rd1+24], %rd8;
  membar.sys;
  st.volatile.global.u64 [%rd1], %rd9;
DONE:
  ret;
}
)";

static const int kProbeBlocks = 8;
static CUkernel g_probe = nullptr, g_bwprobe = nullptr;
static volatile uint64_t* g_probe_buf = nullptr;  // mapped host memory: [0,32) clock records, [32,64) bw records
static uint64_t g_probe_seq = 0;
static CUdeviceptr g_bwbuf = 0;                    // 256 MB streamed by the bandwidth canary
static const size_t kBwBytes = 256ull << 20, kBwPerBlock = 1ull << 20;
static size_t g_bw_off = 0;
static bool g_bw_on = false;

static void probe_init() {
  static bool tried = false;
  if (tried) return;
  tried = true;
  typedef CUresult (*libload_t)(CUlibrary*, const void*, CUjit_option*, void**, unsigned, CUlibraryOption*, void**, unsigned);
  typedef CUresult (*libget_t)(CUkernel*, CUlibrary, const char*);
  typedef CUresult (*hostalloc_t)(void**, size_t, unsigned);
  libload_t f_load = nullptr; libget_t f_get = nullptr; hostalloc_t f_ha = nullptr;
  CUdriverProcAddressQueryResult st;
  real_gpa2("cuLibraryLoadData", (void**)&f_load, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  real_gpa2("cuLibraryGetKernel", (void**)&f_get, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  real_gpa2("cuMemHostAlloc", (void**)&f_ha, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  if (!f_load || !f_get || !f_ha) { fprintf(stderr, "[vp_shim] probe: entry points missing\n"); return; }
  // Prefer the PTX file (both probes); fall back to the embedded clock probe.
  std::string ptx;
  if (const char* path = getenv("VP_PROBE_PTX")) {
    if (FILE* fp = fopen(path, "rb")) { char b[4096]; size_t n; while ((n = fread(b, 1, sizeof b, fp)) > 0) ptx.append(b, n); fclose(fp); }
  }
  CUlibrary lib;
  if (f_load(&lib, ptx.empty() ? kProbePtx : ptx.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0) != CUDA_SUCCESS) { fprintf(stderr, "[vp_shim] probe: library load failed\n"); return; }
  if (f_get(&g_probe, lib, "vp_canary") != CUDA_SUCCESS) { fprintf(stderr, "[vp_shim] probe: get kernel failed\n"); g_probe = nullptr; return; }
  void* p = nullptr;
  if (f_ha(&p, kProbeBlocks * 64, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
    fprintf(stderr, "[vp_shim] probe: host alloc failed\n"); g_probe = nullptr; return;
  }
  memset(p, 0, kProbeBlocks * 64);
  g_probe_buf = (volatile uint64_t*)p;
  if (!ptx.empty() && getenv("VP_BWPROBE")) {
    typedef CUresult (*malloc_t)(CUdeviceptr*, size_t);
    malloc_t f_ma = nullptr; real_gpa2("cuMemAlloc", (void**)&f_ma, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
    if (f_ma && f_get(&g_bwprobe, lib, "vp_bwprobe") == CUDA_SUCCESS && f_ma(&g_bwbuf, kBwBytes) == CUDA_SUCCESS) g_bw_on = true;
    else fprintf(stderr, "[vp_shim] bw probe unavailable\n");
  }
}

// Probes run on a side stream in the same (green) context as the tenant's stream, so they never sit in the
// tenant's critical path (an in-stream bandwidth probe inflated tenant p99 in M6).
static std::unordered_map<void*, CUstream> g_side;  // tenant stream -> side stream
static CUstream side_stream(CUstream s) {
  auto it = g_side.find((void*)s);
  if (it != g_side.end()) return it->second;
  typedef CUresult (*getctx2_t)(CUstream, CUcontext*, CUgreenCtx*);
  typedef CUresult (*gstream_t)(CUstream*, CUgreenCtx, unsigned, int);
  static getctx2_t f_gc = nullptr; static gstream_t f_gs = nullptr;
  if (!f_gc) {
    CUdriverProcAddressQueryResult st;
    real_gpa2("cuStreamGetCtx", (void**)&f_gc, CUDA_VERSION, CU_GET_PROC_ADDRESS_DEFAULT, &st);  // _v2 needs >= 12.5
    real_gpa2("cuGreenCtxStreamCreate", (void**)&f_gs, CUDA_VERSION, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  }
  CUstream side = s;  // fallback: in-stream
  CUcontext c = nullptr; CUgreenCtx g = nullptr;
  if (f_gc && f_gs && s && f_gc(s, &c, &g) == CUDA_SUCCESS && g) {
    CUstream n = nullptr;
    if (f_gs(&n, g, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS) side = n;
  }
  if (side == s) fprintf(stderr, "[vp_shim] probes stay in the tenant stream (no green ctx side stream)\n");
  return g_side[(void*)s] = side;
}

// Harvest the previous probe if all blocks have reported, then launch a new one on the side stream.
static void probe_tick(CUstream s0, int variant) {
  if (!g_probe || !g_probe_buf) return;
  CUstream s = side_stream(s0);
  if (g_probe_seq > 0) {
    double sum = 0; int n = 0;
    for (int b = 0; b < kProbeBlocks; ++b) {
      volatile uint64_t* r = g_probe_buf + b * 4;
      if (r[0] == g_probe_seq && r[2] > 0) { sum += (double)r[1] / (double)r[2] * 1e3; ++n; }
    }
    if (n == 0) return;  // previous probe still queued behind tenant work: do not stack probes
    double mhz = sum / n;
    g_shm->eff_mhz_last = mhz;
    g_shm->eff_mhz_sum += mhz;
    g_shm->probe_count += 1;
    if (g_bw_on) {
      double bs = 0; int bn = 0;
      for (int b = 0; b < kProbeBlocks; ++b) {
        volatile uint64_t* r = g_probe_buf + 32 + b * 4;
        if (r[0] == g_probe_seq && r[2] > 0) { bs += (double)r[1] / (double)r[2]; ++bn; }  // bytes/ns = GB/s
      }
      if (bn) { g_shm->bw_gbs_last = bs / bn; g_shm->bw_gbs_sum += bs / bn; g_shm->bw_count += 1; }
    }
  }
  uint64_t seq = ++g_probe_seq;
  void* out = (void*)g_probe_buf;
  void* args[] = {&out, &seq};
  real_launch[variant]((CUfunction)g_probe, kProbeBlocks, 1, 1, 32, 1, 1, 0, s, args, nullptr);
  if (g_bw_on) {
    CUdeviceptr b = g_bwbuf + g_bw_off;
    g_bw_off += kProbeBlocks * kBwPerBlock; if (g_bw_off + kProbeBlocks * kBwPerBlock > kBwBytes) g_bw_off = 0;
    unsigned long long n4 = kBwPerBlock / 16;
    void* bargs[] = {&b, &n4, &out, &seq};
    real_launch[variant]((CUfunction)g_bwprobe, kProbeBlocks, 1, 1, 256, 1, 1, 0, s, bargs, nullptr);
  }
}

// ------------------------------------------------------------------ accounting + gate

static int kernel_slot(CUfunction f) {
  auto it = g_kidx.find((void*)f);
  if (it != g_kidx.end()) return it->second;
  const char* name = nullptr;
  typedef CUresult (*getname_t)(const char**, CUfunction);
  static getname_t f_fn = nullptr, f_kn = nullptr;
  if (!f_fn) {
    CUdriverProcAddressQueryResult st;
    real_gpa2("cuFuncGetName", (void**)&f_fn, 12030, CU_GET_PROC_ADDRESS_DEFAULT, &st);
    real_gpa2("cuKernelGetName", (void**)&f_kn, 12030, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  }
  if (f_fn && f_fn(&name, f) != CUDA_SUCCESS) name = nullptr;
  if (!name && f_kn && f_kn(&name, (CUfunction)f) != CUDA_SUCCESS) name = nullptr;
  char buf[VP_NAME];
  if (name) snprintf(buf, sizeof buf, "%s", name); else snprintf(buf, sizeof buf, "fn_%p", (void*)f);
  // same name already present (different handle) -> share the slot
  for (unsigned i = 0; i < g_shm->nk; ++i) if (!strncmp(g_shm->k[i].name, buf, VP_NAME)) return g_kidx[(void*)f] = i;
  if (g_shm->nk >= VP_MAXK) return g_kidx[(void*)f] = VP_MAXK - 1;
  int i = g_shm->nk;
  snprintf(g_shm->k[i].name, VP_NAME, "%s", buf);
  g_shm->nk = i + 1;
  return g_kidx[(void*)f] = i;
}

// Channel-aware gate (shim7): each kernel slot gets a class from its name: 1 = bandwidth (VP_CLS1, comma-separated
// substrings, default "triad,gemv,moe,copy,elementwise"), 2 = compute/power (VP_CLS2, default "gemm,nvjet,hmma,cutlass,sm90"),
// 0 = other. The controller may set pace_cls[c]; a non-zero class pace overrides the global pace_us.
static int g_cls[VP_MAXK];
static bool g_cls_init[VP_MAXK];
static bool name_has(const char* name, const char* list) {
  std::string l(list);
  size_t a = 0;
  while (a <= l.size()) {
    size_t b = l.find(',', a); if (b == std::string::npos) b = l.size();
    std::string tok = l.substr(a, b - a);
    if (!tok.empty() && strstr(name, tok.c_str())) return true;
    a = b + 1;
  }
  return false;
}
static int kernel_class(int i) {
  if (g_cls_init[i]) return g_cls[i];
  const char* c1 = getenv("VP_CLS1"); const char* c2 = getenv("VP_CLS2");
  const char* n = (const char*)g_shm->k[i].name;
  int c = name_has(n, c1 ? c1 : "triad,gemv,moe,copy,elementwise") ? 1 : name_has(n, c2 ? c2 : "gemm,nvjet,hmma,cutlass,sm90") ? 2 : 0;
  g_cls[i] = c; g_cls_init[i] = true;
  return c;
}

static void duty_gate() {
  unsigned d = g_shm->duty_pct;
  if (d == 0 || d >= 100) return;
  unsigned P = g_shm->duty_period_us ? g_shm->duty_period_us : 10000;
  uint64_t now = (uint64_t)(now_s() * 1e6);
  uint64_t pos = now % P, on = (uint64_t)P * d / 100;
  if (pos >= on) usleep((useconds_t)(P - pos));
}

static void before_launch(CUfunction f) {
  // S2 gate (controller-written): pause until released, then pace (per kernel class when set).
  int i, c;
  { std::lock_guard<std::mutex> lk(g_mu); i = kernel_slot(f); c = kernel_class(i); }
  while (g_shm->pause) usleep(50);
  duty_gate();
  unsigned pace = g_shm->pace_cls[c] ? g_shm->pace_cls[c] : g_shm->pace_us;
  if (pace) usleep(pace);
  std::lock_guard<std::mutex> lk(g_mu);
  g_shm->k[i].count += 1;
  g_shm->launches += 1;
}

static void after_launch(CUstream s, int variant) {
  if (!g_probe && !g_probe_buf) { std::lock_guard<std::mutex> lk(g_mu); probe_init(); }
  double t = now_s();
  if (t - g_last_probe >= g_probe_ms * 1e-3) { std::lock_guard<std::mutex> lk(g_mu); g_last_probe = t; probe_tick(s, variant); }
}

// ------------------------------------------------------------------ shim8: black-box GPU time of graph launches
// VP_GTIME=1: every cuGraphLaunch is bracketed by two events on its stream; completed pairs are written to the shm ring
// (key = graph exec handle, ms = GPU time, t = host time). Lets the hypervisor see a tenant's step time without any
// application metric.
typedef CUresult (*glaunch_t)(CUgraphExec, CUstream);
static glaunch_t real_glaunch[2] = {nullptr, nullptr};
static bool g_gtime = getenv("VP_GTIME") != nullptr;
typedef CUresult (*evc_t)(CUevent*, unsigned);
typedef CUresult (*evr_t)(CUevent, CUstream);
typedef CUresult (*evq_t)(CUevent);
typedef CUresult (*eve_t)(float*, CUevent, CUevent);
static evc_t f_evc; static evr_t f_evr; static evq_t f_evq; static eve_t f_eve;
struct GtPend { uint64_t key; CUevent e0, e1; };
static std::vector<GtPend> g_gt_pend;
static std::vector<std::pair<CUevent, CUevent>> g_gt_free;
static bool gt_init() {
  if (f_eve) return true;
  CUdriverProcAddressQueryResult st;
  real_gpa2("cuEventCreate", (void**)&f_evc, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  real_gpa2("cuEventRecord", (void**)&f_evr, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  real_gpa2("cuEventQuery", (void**)&f_evq, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  real_gpa2("cuEventElapsedTime", (void**)&f_eve, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  return f_evc && f_evr && f_evq && f_eve;
}
static void gt_drain() {
  size_t k = 0;
  for (; k < g_gt_pend.size(); ++k) {
    GtPend& p = g_gt_pend[k];
    if (f_evq(p.e1) != CUDA_SUCCESS) break;
    float ms = 0.f; f_eve(&ms, p.e0, p.e1);
    uint64_t h = g_shm->gt_head; auto& e = g_shm->gt[h % VP_GT];
    e.key = p.key; e.ms = ms; e.t = now_s(); __sync_synchronize(); g_shm->gt_head = h + 1;
    g_gt_free.push_back({p.e0, p.e1});
  }
  g_gt_pend.erase(g_gt_pend.begin(), g_gt_pend.begin() + k);
}

// ------------------------------------------------------------------ shim11: virtual DVFS (sensitivity-aware stretch)
// For every kernel (CUfunction) and graph (CUgraphExec) the shim keeps an EWMA of its GPU time (1 of 8 launches is
// bracketed by events) and a runtime estimate of its clock sensitivity s: a linear fit of time vs f0/f, where f is the
// NVML SM clock sampled by a background thread when the launch was issued (power-cap / thermal throttling makes the
// clock move naturally on a busy GPU). s = slope / (intercept + slope) at f = f0; until a kernel has enough spread it
// uses VP_SENS_DEFAULT (default 0.6). When the controller sets vf_milli < 1000, each launch adds
// est * s * (1000/vf_milli - 1) of "debt" on its stream; when the debt reaches VP_VDV_MIN_US (default 300) a spin
// kernel of that length is enqueued on the same stream, so the stream's next work starts later -- as if the kernel
// had run at the lower clock. Memory-bound kernels (s ~ 0) are barely stretched, like under real DVFS.
static const char* kSpinPtx = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry vp_spin(.param .u64 ns)
{
  .reg .pred %p<2>; .reg .b32 %r<2>; .reg .b64 %rd<6>;
  mov.u32 %r1, %tid.x;
  setp.ne.u32 %p1, %r1, 0;
  @%p1 bra DONE;
  ld.param.u64 %rd1, [ns];
  mov.u64 %rd2, %globaltimer;
LOOP:
  nanosleep.u32 2000;
  mov.u64 %rd3, %globaltimer;
  sub.u64 %rd4, %rd3, %rd2;
  setp.lt.u64 %p1, %rd4, %rd1;
  @%p1 bra LOOP;
DONE:
  ret;
}
)";
static CUkernel g_spin = nullptr;
static bool g_vdv_tried = false;
static double g_sdef = getenv("VP_SENS_DEFAULT") ? atof(getenv("VP_SENS_DEFAULT")) : 0.6;
// shim16: lower bound on the fitted s. S35b: the clock sampled at issue is a noisy proxy of the clock during the kernel, the
// fit is attenuated (GEMM s ~ 0.15 instead of ~ 0.8) and vf loses most of its authority. Default 0 = shim14 behaviour.
static double g_smin = getenv("VP_SENS_MIN") ? atof(getenv("VP_SENS_MIN")) : 0.0;
static double g_vdv_min_us = getenv("VP_VDV_MIN_US") ? atof(getenv("VP_VDV_MIN_US")) : 300.0;
static const double kF0 = getenv("VP_F0") ? atof(getenv("VP_F0")) : 1980.0;
static std::atomic<unsigned> g_mhz{0};
struct VStat { double ms = 0; unsigned long long n = 0, nt = 0; double sx = 0, sy = 0, sxx = 0, sxy = 0; double cnt = 0; double s = -1; int cls = -1; };
static std::unordered_map<void*, VStat> g_vs;
struct VPend { void* key; CUevent e0, e1; unsigned mhz; };
static std::vector<VPend> g_vpend;
static std::unordered_map<void*, double> g_debt;
typedef CUresult (*iscap_t)(CUstream, CUstreamCaptureStatus*);
static iscap_t f_iscap = nullptr;

static void nvml_thread() {
  void* h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!h) return;
  typedef int (*init_t)(); typedef int (*byidx_t)(unsigned, void**); typedef int (*clk_t)(void*, int, unsigned*);
  init_t fi = (init_t)real_dlsym(h, "nvmlInit_v2"); byidx_t fb = (byidx_t)real_dlsym(h, "nvmlDeviceGetHandleByIndex_v2");
  clk_t fc = (clk_t)real_dlsym(h, "nvmlDeviceGetClockInfo");
  void* dev = nullptr;
  if (!fi || !fb || !fc || fi() != 0 || fb(0, &dev) != 0) return;
  for (;;) { unsigned m = 0; if (fc(dev, 1 /* NVML_CLOCK_SM */, &m) == 0) g_mhz = m; usleep(2000); }
}

static bool vdv_init() {  // called with g_mu held, never during capture
  if (g_vdv_tried) return g_spin != nullptr;
  g_vdv_tried = true;
  if (!gt_init()) return false;
  typedef CUresult (*libload_t)(CUlibrary*, const void*, CUjit_option*, void**, unsigned, CUlibraryOption*, void**, unsigned);
  typedef CUresult (*libget_t)(CUkernel*, CUlibrary, const char*);
  libload_t f_load = nullptr; libget_t f_get = nullptr;
  CUdriverProcAddressQueryResult st;
  real_gpa2("cuLibraryLoadData", (void**)&f_load, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  real_gpa2("cuLibraryGetKernel", (void**)&f_get, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  real_gpa2("cuStreamIsCapturing", (void**)&f_iscap, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
  CUlibrary lib;
  if (!f_load || !f_get || f_load(&lib, kSpinPtx, nullptr, nullptr, 0, nullptr, nullptr, 0) != CUDA_SUCCESS ||
      f_get(&g_spin, lib, "vp_spin") != CUDA_SUCCESS) { fprintf(stderr, "[vp_shim] vdvfs: spin kernel unavailable\n"); g_spin = nullptr; return false; }
  std::thread(nvml_thread).detach();
  return true;
}

static void vdv_drain() {
  size_t k = 0;
  for (; k < g_vpend.size(); ++k) {
    VPend& p = g_vpend[k];
    if (f_evq(p.e1) != CUDA_SUCCESS) break;
    float ms = 0; f_eve(&ms, p.e0, p.e1);
    VStat& v = g_vs[p.key];
    v.ms = v.nt == 0 ? ms : 0.85 * v.ms + 0.15 * ms;
    v.nt++;
    if (p.mhz > 0) {
      double x = kF0 / p.mhz, y = ms;
      v.sx += x; v.sy += y; v.sxx += x * x; v.sxy += x * y; v.cnt += 1;
      double var = v.sxx / v.cnt - (v.sx / v.cnt) * (v.sx / v.cnt);
      if (v.cnt >= 16 && var > 4e-4) {
        double b = (v.sxy / v.cnt - (v.sx / v.cnt) * (v.sy / v.cnt)) / var, a = v.sy / v.cnt - b * (v.sx / v.cnt);
        double s = (a + b) > 0 ? b / (a + b) : 0;
        v.s = s < 0 ? 0 : (s > 1.2 ? 1.2 : s);
      }
    }
    g_gt_free.push_back({p.e0, p.e1});
  }
  g_vpend.erase(g_vpend.begin(), g_vpend.begin() + k);
}

// before the real launch: decide sampling, record e0. after: record e1, add stretch debt, maybe spin.
struct VTok { void* key = nullptr; CUevent e0 = nullptr, e1 = nullptr; bool on = false; int cls = -1; };
// shim12: kernels are keyed by function x grid shape (one average time for prefill- and decode-sized launches of the
// same kernel over-stretched the small ones in the mini serving test).
static void* vdv_key(void* f, unsigned gx, unsigned gy, unsigned gz) {
  uint64_t h = (uint64_t)(size_t)f;
  h ^= (uint64_t)gx * 0x9E3779B97F4A7C15ull; h ^= (uint64_t)gy * 0xC2B2AE3D27D4EB4Full; h ^= (uint64_t)gz * 0x165667B19E3779F9ull;
  return (void*)(size_t)h;
}
static VTok vdv_pre(void* key, CUstream s) {
  VTok t;
  if (!g_on || !g_shm) return t;
  if (getenv("VP_VDVFS") == nullptr) return t;
  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_vdv_tried) {
    CUstreamCaptureStatus cs = CU_STREAM_CAPTURE_STATUS_NONE;
    if (!f_iscap) { CUdriverProcAddressQueryResult st; real_gpa2("cuStreamIsCapturing", (void**)&f_iscap, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st); }
    if (f_iscap && f_iscap(s, &cs) == CUDA_SUCCESS && cs != CU_STREAM_CAPTURE_STATUS_NONE) return t;
    vdv_init();
  }
  if (!g_spin) return t;
  if (f_iscap) { CUstreamCaptureStatus cs = CU_STREAM_CAPTURE_STATUS_NONE; if (f_iscap(s, &cs) == CUDA_SUCCESS && cs != CU_STREAM_CAPTURE_STATUS_NONE) return t; }
  t.on = true; t.key = key;
  VStat& v = g_vs[key];
  v.n++;
  if ((v.n % 8) == 1) {
    vdv_drain();
    if (!g_gt_free.empty()) { t.e0 = g_gt_free.back().first; t.e1 = g_gt_free.back().second; g_gt_free.pop_back(); }
    else { f_evc(&t.e0, CU_EVENT_DEFAULT); f_evc(&t.e1, CU_EVENT_DEFAULT); }
    f_evr(t.e0, s);
  }
  return t;
}
template <int V>
static void vdv_post(VTok& t, CUstream s) {
  if (!t.on) return;
  std::lock_guard<std::mutex> lk(g_mu);
  if (t.e0) { f_evr(t.e1, s); if (g_vpend.size() < 8192) g_vpend.push_back({t.key, t.e0, t.e1, g_mhz.load()}); }
  { VStat& vb = g_vs[t.key];
    if (vb.cls < 0) vb.cls = t.cls >= 0 ? t.cls : (getenv("VP_GRAPH_CLS") ? atoi(getenv("VP_GRAPH_CLS")) : 2);
    if (vb.nt > 0) { uint64_t us = (uint64_t)(vb.ms * 1000.0); g_shm->busy_us += us; g_shm->busy_cls_us[vb.cls < 3 && vb.cls >= 0 ? vb.cls : 0] += us; } }
  unsigned vf = g_shm->vf_milli;
  if (vf == 0 || vf >= 1000) return;
  VStat& v = g_vs[t.key];
  if (v.nt == 0) return;
  double sens = v.s >= 0 ? (v.s < g_smin ? g_smin : v.s) : g_sdef;
  double& d = g_debt[(void*)s];
  d += v.ms * 1000.0 * sens * (1000.0 / vf - 1.0);
  if (d >= g_vdv_min_us) {
    unsigned long long ns = (unsigned long long)(d * 1000.0);
    d = 0;
    void* args[] = {&ns};
    if (real_launch[V]) real_launch[V]((CUfunction)g_spin, 1, 1, 1, 32, 1, 1, 0, s, args, nullptr);
    else if (real_launch[0]) real_launch[0]((CUfunction)g_spin, 1, 1, 1, 32, 1, 1, 0, s, args, nullptr);
    g_shm->vdv_spins += 1;
  }
}


// ------------------------------------------------------------------ shim17: VRAM trace (S37), VP_MLOG=<prefix>
// One CSV per process: allocations, and per launch the device pointers found in its parameters (8-byte aligned scan of
// each parameter, up to 256 bytes). Pointers stored in memory behind a parameter, and copies, are not seen, so what a launch
// touches is a lower bound. Graph replays only give the exec handle; its buffers come from the launches seen during capture.
#include <map>
#include <string>
#include <set>
#include <vector>
static const char* g_mlog_path = getenv("VP_MLOG");
static FILE* g_mlog = nullptr;
static std::mutex g_mlog_mu;
static std::map<uint64_t, size_t> g_allocs;
static std::set<std::string> g_mlog_syms;
static std::set<void*> g_mlog_funcs;
static double g_mlog_flush = 0;
typedef CUresult (*mem_alloc_t)(CUdeviceptr*, size_t);
typedef CUresult (*mem_alloca_t)(CUdeviceptr*, size_t, CUstream);
typedef CUresult (*mem_free_t)(CUdeviceptr);
typedef CUresult (*mem_freea_t)(CUdeviceptr, CUstream);
typedef CUresult (*endcap_t)(CUstream, CUgraph*);
typedef CUresult (*ginst_t)(CUgraphExec*, CUgraph, unsigned long long);
static mem_alloc_t real_malloc_ = nullptr;
static mem_alloca_t real_malloca[2] = {nullptr, nullptr};
static mem_free_t real_mfree = nullptr;
static mem_freea_t real_mfreea[2] = {nullptr, nullptr};
static endcap_t real_endcap[2] = {nullptr, nullptr};
static ginst_t real_ginst = nullptr;
static double mlog_now() { timespec ts; clock_gettime(CLOCK_REALTIME, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static FILE* mlog() {
  if (!g_mlog && g_mlog_path) { std::string p = std::string(g_mlog_path) + "." + std::to_string(getpid()) + ".csv"; g_mlog = fopen(p.c_str(), "w"); }
  return g_mlog;
}
static void mlog_flush(double t) { if (t - g_mlog_flush > 1.0) { g_mlog_flush = t; fflush(g_mlog); } }
static void mlog_add(uint64_t p, size_t n) {
  std::lock_guard<std::mutex> lk(g_mlog_mu); g_allocs[p] = n;
  if (mlog()) { double t = mlog_now(); fprintf(g_mlog, "A,%.6f,%llx,%zu\n", t, (unsigned long long)p, n); mlog_flush(t); }
}
static void mlog_del(uint64_t p) {
  std::lock_guard<std::mutex> lk(g_mlog_mu); g_allocs.erase(p);
  if (mlog()) { double t = mlog_now(); fprintf(g_mlog, "D,%.6f,%llx\n", t, (unsigned long long)p); mlog_flush(t); }
}
static CUresult my_malloc_(CUdeviceptr* d, size_t n) { CUresult r = real_malloc_(d, n); if (r == CUDA_SUCCESS) mlog_add(*d, n); return r; }
template <int V> static CUresult my_malloca(CUdeviceptr* d, size_t n, CUstream s) { CUresult r = real_malloca[V](d, n, s); if (r == CUDA_SUCCESS) mlog_add(*d, n); return r; }
static CUresult my_mfree(CUdeviceptr d) { mlog_del(d); return real_mfree(d); }
template <int V> static CUresult my_mfreea(CUdeviceptr d, CUstream s) { mlog_del(d); return real_mfreea[V](d, s); }
template <int V> static CUresult my_endcap(CUstream s, CUgraph* g) {
  CUresult r = real_endcap[V](s, g);
  if (r == CUDA_SUCCESS) { std::lock_guard<std::mutex> lk(g_mlog_mu); if (mlog()) fprintf(g_mlog, "E,%.6f,%p,%p\n", mlog_now(), (void*)s, (void*)*g); }
  return r;
}
static CUresult my_ginst(CUgraphExec* e, CUgraph g, unsigned long long fl) {
  CUresult r = real_ginst(e, g, fl);
  if (r == CUDA_SUCCESS) { std::lock_guard<std::mutex> lk(g_mlog_mu); if (mlog()) fprintf(g_mlog, "I,%.6f,%p,%p\n", mlog_now(), (void*)*e, (void*)g); }
  return r;
}
static void mlog_launch(CUfunction f, CUstream s, void** p, void** e) {
  if (!g_mlog_path) return;
  typedef CUresult (*pinfo_t)(CUfunction, size_t, size_t*, size_t*);
  typedef CUresult (*fname_t)(const char**, CUfunction);
  typedef CUresult (*iscap_t)(CUstream, int*);
  static pinfo_t fp = nullptr; static fname_t fn = nullptr; static iscap_t fc = nullptr;
  std::lock_guard<std::mutex> lk(g_mlog_mu);
  if (!mlog()) return;
  if (!fp) {
    CUdriverProcAddressQueryResult st;
    // cudart hands launches a CUkernel, not a CUfunction (S37 first run: the Func queries found 1 % of the pointers)
    real_gpa2("cuKernelGetParamInfo", (void**)&fp, CUDA_VERSION, CU_GET_PROC_ADDRESS_DEFAULT, &st);
    if (!fp) { fprintf(g_mlog, "S,no cuKernelGetParamInfo\n"); real_gpa2("cuFuncGetParamInfo", (void**)&fp, CUDA_VERSION, CU_GET_PROC_ADDRESS_DEFAULT, &st); }
    real_gpa2("cuKernelGetName", (void**)&fn, 12030, CU_GET_PROC_ADDRESS_DEFAULT, &st);
    real_gpa2("cuStreamIsCapturing", (void**)&fc, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
    if (!fp) return;
  }
  double t = mlog_now();
  if (g_mlog_funcs.insert((void*)f).second) {
    const char* nm = nullptr; if (fn) fn(&nm, f);
    fprintf(g_mlog, "F,%.6f,%p,%s\n", t, (void*)f, nm ? nm : "?");
  }
  int cap = 0; if (fc) fc(s, &cap);
  fprintf(g_mlog, "L,%.6f,%p,%d,%p,%d,", t, (void*)f, cap, (void*)s, p ? 0 : e ? 2 : 1);
  auto scan = [&](const char* b, size_t n) {
    for (size_t j = 0; j + 8 <= n && j < 512; j += 8) {
      uint64_t v; memcpy(&v, b + j, 8);
      auto it = g_allocs.upper_bound(v);
      if (it == g_allocs.begin()) continue;
      --it;
      if (v < it->first + it->second) fprintf(g_mlog, "%llx+%llx;", (unsigned long long)it->first, (unsigned long long)(v - it->first));
    }
  };
  if (!p && e) {  // CU_LAUNCH_PARAM_BUFFER_POINTER(1) / SIZE(2) pairs, 0-terminated
    const char* b = nullptr; size_t n = 0;
    for (int i = 0; i < 16 && e[i]; i += 2) {
      if ((uintptr_t)e[i] == 1) b = (const char*)e[i + 1];
      else if ((uintptr_t)e[i] == 2) n = *(size_t*)e[i + 1];
    }
    if (b) scan(b, n);
  }
  if (p) for (size_t i = 0; i < 64; ++i) {
    size_t off = 0, sz = 0;
    if (fp(f, i, &off, &sz) != CUDA_SUCCESS) break;
    if (!p[i] || sz < 8) continue;
    scan((const char*)p[i], sz);
  }
  fputc('\n', g_mlog);
  mlog_flush(t);
}
static void mlog_glaunch(void* g) {
  if (!g_mlog_path) return;
  std::lock_guard<std::mutex> lk(g_mlog_mu);
  if (mlog()) { double t = mlog_now(); fprintf(g_mlog, "G,%.6f,%p\n", t, g); mlog_flush(t); }
}
static bool mlog_wrap(const char* sym, void** pfn, cuuint64_t flags) {
  if (!g_mlog_path || !pfn || !*pfn) return false;
  { std::lock_guard<std::mutex> lk(g_mlog_mu);
    if (strstr(sym, "Mem") && g_mlog_syms.insert(sym).second && mlog()) fprintf(g_mlog, "S,%s\n", sym); }
  int v = (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) || strstr(sym, "_ptsz") ? 1 : 0;
  std::string n(sym); size_t q = n.find("_ptsz"); if (q != std::string::npos) n.resize(q);
  if (n == "cuMemAlloc" || n == "cuMemAlloc_v2") { if (*pfn != (void*)&my_malloc_) { real_malloc_ = (mem_alloc_t)*pfn; *pfn = (void*)&my_malloc_; } return true; }
  if (n == "cuMemFree" || n == "cuMemFree_v2") { if (*pfn != (void*)&my_mfree) { real_mfree = (mem_free_t)*pfn; *pfn = (void*)&my_mfree; } return true; }
  if (n == "cuMemAllocAsync") { real_malloca[v] = (mem_alloca_t)*pfn; *pfn = v ? (void*)&my_malloca<1> : (void*)&my_malloca<0>; return true; }
  if (n == "cuMemFreeAsync") { real_mfreea[v] = (mem_freea_t)*pfn; *pfn = v ? (void*)&my_mfreea<1> : (void*)&my_mfreea<0>; return true; }
  if (n == "cuStreamEndCapture") { real_endcap[v] = (endcap_t)*pfn; *pfn = v ? (void*)&my_endcap<1> : (void*)&my_endcap<0>; return true; }
  if (n == "cuGraphInstantiateWithFlags") { if (*pfn != (void*)&my_ginst) { real_ginst = (ginst_t)*pfn; *pfn = (void*)&my_ginst; } return true; }
  return false;
}

template <int V>
static CUresult my_glaunch(CUgraphExec g, CUstream s) {
  mlog_glaunch((void*)g);
  // shim9: graph launches honour the controller gate too (pause / global pace), so a tenant that runs mostly through
  // CUDA graphs (LLM decode) can be paced like any other.
  if (g_on && g_shm) {
    while (g_shm->pause) usleep(50);
    duty_gate();
    if (g_shm->pace_us) usleep(g_shm->pace_us);
  }
  if (!g_gtime || !g_shm || !g_on) {
    VTok vt = vdv_pre((void*)g, s);
    CUresult rr = real_glaunch[V](g, s);
    if (rr == CUDA_SUCCESS) vdv_post<V>(vt, s);
    return rr;
  }
  std::lock_guard<std::mutex> lk(g_mu);
  if (!gt_init()) return real_glaunch[V](g, s);
  gt_drain();
  CUevent e0, e1;
  if (!g_gt_free.empty()) { e0 = g_gt_free.back().first; e1 = g_gt_free.back().second; g_gt_free.pop_back(); }
  else { f_evc(&e0, CU_EVENT_DEFAULT); f_evc(&e1, CU_EVENT_DEFAULT); }
  f_evr(e0, s);
  CUresult r = real_glaunch[V](g, s);
  f_evr(e1, s);
  if (g_gt_pend.size() < 4096) g_gt_pend.push_back({(uint64_t)(size_t)g, e0, e1});
  return r;
}

// ------------------------------------------------------------------ transparent vGPU (S5 placement)

typedef CUresult (*attr_t)(int*, CUdevice_attribute, CUdevice);
static attr_t real_attr = nullptr;
static std::string g_groups = getenv("VP_GROUPS") ? getenv("VP_GROUPS") : "";
static bool g_vgpu_tried = false;
static CUgreenCtx g_gctx = nullptr;
static CUcontext g_gctx_as_ctx = nullptr;
static int g_slice_sms = 0;
static std::unordered_map<void*, CUstream> g_redirect;  // app stream -> stream in the vGPU green context
static const int kEv = 256;
static CUevent g_ev_app[kEv], g_ev_v[kEv];
static unsigned g_ev_i = 0;
// Entry points are resolved per ABI version: asking with CUDA_VERSION (13000) returns the newest variant, e.g.
// cuCtxGetDevice -> cuCtxGetDevice_v2(CUdevice*, CUcontext) (crashed with the 1-arg typedef); green-context APIs
// need >= 12.5 (asking with 12040 returned NULL). So each lookup names the version whose signature we typedef.
#define VPFV(name, T, ver) static T name = nullptr; if (!name) { CUdriverProcAddressQueryResult st_; real_gpa2(#name + 1, (void**)&name, ver, CU_GET_PROC_ADDRESS_DEFAULT, &st_); }
#define VPF(name, T) VPFV(name, T, CUDA_VERSION)

// Build the green context from VP_GROUPS (8-SM groups; id == ngroups means the remainder). Returns SM count.
static bool vgpu_resources(CUdevice dev, CUdevResource* out, unsigned* nout, int* sms) {
  typedef CUresult (*getres_t)(CUdevice, CUdevResource*, CUdevResourceType);
  typedef CUresult (*split_t)(CUdevResource*, unsigned*, const CUdevResource*, CUdevResource*, unsigned, unsigned);
  VPF(_cuDeviceGetDevResource, getres_t); VPF(_cuDevSmResourceSplitByCount, split_t);
  if (!_cuDeviceGetDevResource || !_cuDevSmResourceSplitByCount) return false;
  CUdevResource all, g[32], rem; unsigned nb = 32;
  if (_cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) return false;
  if (_cuDevSmResourceSplitByCount(g, &nb, &all, &rem, 0, 8) != CUDA_SUCCESS) return false;
  unsigned n = 0; int tot = 0; size_t i = 0;
  while (i < g_groups.size()) {
    size_t j = g_groups.find(',', i); if (j == std::string::npos) j = g_groups.size();
    int id = atoi(g_groups.substr(i, j - i).c_str());
    if (id >= 0 && id <= (int)nb && n < 32) { out[n] = (id == (int)nb) ? rem : g[id]; tot += out[n].sm.smCount; ++n; }
    i = j + 1;
  }
  *nout = n; *sms = tot; return n > 0;
}

static void vgpu_init() {
  if (g_vgpu_tried || g_groups.empty()) return;
  g_vgpu_tried = true;
  typedef CUresult (*ctxdev_t)(CUdevice*);
  typedef CUresult (*gen_t)(CUdevResourceDesc*, CUdevResource*, unsigned);
  typedef CUresult (*gcreate_t)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned);
  typedef CUresult (*fromg_t)(CUcontext*, CUgreenCtx);
  typedef CUresult (*evc_t)(CUevent*, unsigned);
  typedef CUresult (*push_t)(CUcontext);
  typedef CUresult (*pop_t)(CUcontext*);
  VPFV(_cuCtxGetDevice, ctxdev_t, 12000); VPF(_cuDevResourceGenerateDesc, gen_t); VPF(_cuGreenCtxCreate, gcreate_t);
  VPF(_cuCtxFromGreenCtx, fromg_t); VPF(_cuEventCreate, evc_t); VPF(_cuCtxPushCurrent, push_t); VPF(_cuCtxPopCurrent, pop_t);
  if (!_cuCtxGetDevice || !_cuDevResourceGenerateDesc || !_cuGreenCtxCreate || !_cuCtxFromGreenCtx || !_cuEventCreate ||
      !_cuCtxPushCurrent || !_cuCtxPopCurrent) { fprintf(stderr, "[vp_shim] vGPU: driver entry points missing\n"); return; }
  CUdevice dev; CUdevResource rs[32]; unsigned n = 0;
  if (!_cuCtxGetDevice || _cuCtxGetDevice(&dev) != CUDA_SUCCESS || !vgpu_resources(dev, rs, &n, &g_slice_sms)) {
    fprintf(stderr, "[vp_shim] vGPU: cannot build resources for VP_GROUPS=%s\n", g_groups.c_str()); return;
  }
  CUdevResourceDesc d;
  if (_cuDevResourceGenerateDesc(&d, rs, n) != CUDA_SUCCESS || _cuGreenCtxCreate(&g_gctx, d, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
    fprintf(stderr, "[vp_shim] vGPU: green context creation failed\n"); g_gctx = nullptr; return;
  }
  _cuCtxFromGreenCtx(&g_gctx_as_ctx, g_gctx);
  for (int i = 0; i < kEv; ++i) _cuEventCreate(&g_ev_app[i], CU_EVENT_DISABLE_TIMING);  // in the app's current context
  _cuCtxPushCurrent(g_gctx_as_ctx);
  for (int i = 0; i < kEv; ++i) _cuEventCreate(&g_ev_v[i], CU_EVENT_DISABLE_TIMING);    // in the vGPU context
  CUcontext dummy; _cuCtxPopCurrent(&dummy);
  fprintf(stderr, "[vp_shim] vGPU: groups=%s -> %d SMs, launches redirected into a green context\n", g_groups.c_str(), g_slice_sms);
}

// The vGPU stream standing in for app stream s; before the kernel: vs waits for s; after: s waits for vs.
static CUstream vgpu_enter(CUstream s) {
  typedef CUresult (*gstream_t)(CUstream*, CUgreenCtx, unsigned, int);
  typedef CUresult (*rec_t)(CUevent, CUstream);
  typedef CUresult (*wait_t)(CUstream, CUevent, unsigned);
  VPF(_cuGreenCtxStreamCreate, gstream_t); VPF(_cuEventRecord, rec_t); VPF(_cuStreamWaitEvent, wait_t);
  if (!_cuGreenCtxStreamCreate || !_cuEventRecord || !_cuStreamWaitEvent) return s;
  CUstream vs;
  auto it = g_redirect.find((void*)s);
  if (it != g_redirect.end()) vs = it->second;
  else {
    if (_cuGreenCtxStreamCreate(&vs, g_gctx, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) return s;
    g_redirect[(void*)s] = vs;
  }
  CUevent e = g_ev_app[g_ev_i % kEv];
  _cuEventRecord(e, s); _cuStreamWaitEvent(vs, e, 0);
  return vs;
}
static void vgpu_leave(CUstream s, CUstream vs) {
  typedef CUresult (*rec_t)(CUevent, CUstream);
  typedef CUresult (*wait_t)(CUstream, CUevent, unsigned);
  VPF(_cuEventRecord, rec_t); VPF(_cuStreamWaitEvent, wait_t);
  if (!_cuEventRecord || !_cuStreamWaitEvent) return;
  CUevent e = g_ev_v[g_ev_i % kEv]; ++g_ev_i;
  _cuEventRecord(e, vs); _cuStreamWaitEvent(s, e, 0);
}

// cuDeviceGetAttribute: report the slice, not the whole GPU.
static CUresult my_attr(int* v, CUdevice_attribute a, CUdevice dev) {
  CUresult r = real_attr(v, a, dev);
  if (r == CUDA_SUCCESS && a == CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT && !g_groups.empty()) {
    if (!g_slice_sms) { CUdevResource rs[32]; unsigned n; int sms; if (vgpu_resources(dev, rs, &n, &sms)) g_slice_sms = sms; }
    if (g_slice_sms) *v = g_slice_sms;
  }
  return r;
}

template <int V>
static CUresult my_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                          unsigned shm, CUstream s, void** p, void** e) {
  mlog_launch(f, s, p, e);
  if (g_on) before_launch(f);
  if (!g_groups.empty() && !g_vgpu_tried) { std::lock_guard<std::mutex> lk(g_mu); vgpu_init(); }
  CUstream vs = s;
  if (g_gctx) { std::lock_guard<std::mutex> lk(g_mu); vs = vgpu_enter(s); }
  VTok vt = vdv_pre(vdv_key((void*)f, gx, gy, gz), vs);
  if (vt.on) { std::lock_guard<std::mutex> lk(g_mu); vt.cls = kernel_class(kernel_slot(f)); }
  CUresult r = real_launch[V](f, gx, gy, gz, bx, by, bz, shm, vs, p, e);
  if (r == CUDA_SUCCESS) vdv_post<V>(vt, vs);
  if (g_gctx && vs != s) { std::lock_guard<std::mutex> lk(g_mu); vgpu_leave(s, vs); }
  if (g_on && r == CUDA_SUCCESS) after_launch(vs, V);
  return r;
}
template <int V>
static CUresult my_launchex(const CUlaunchConfig* c, CUfunction f, void** p, void** e) {
  mlog_launch(f, c->hStream, p, e);
  if (g_on) before_launch(f);
  if (!g_groups.empty() && !g_vgpu_tried) { std::lock_guard<std::mutex> lk(g_mu); vgpu_init(); }
  CUlaunchConfig cc = *c;
  if (g_gctx) { std::lock_guard<std::mutex> lk(g_mu); cc.hStream = vgpu_enter(c->hStream); }
  VTok vt = vdv_pre(vdv_key((void*)f, c->gridDimX, c->gridDimY, c->gridDimZ), cc.hStream);
  if (vt.on) { std::lock_guard<std::mutex> lk(g_mu); vt.cls = kernel_class(kernel_slot(f)); }
  CUresult r = real_launchex[V](&cc, f, p, e);
  if (r == CUDA_SUCCESS) vdv_post<V>(vt, cc.hStream);
  if (g_gctx && cc.hStream != c->hStream) { std::lock_guard<std::mutex> lk(g_mu); vgpu_leave(c->hStream, cc.hStream); }
  if (g_on && r == CUDA_SUCCESS && real_launch[V]) after_launch(cc.hStream, V);
  return r;
}

static CUresult my_gpa2(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
static CUresult my_gpa1(const char*, void**, int, cuuint64_t);

// Swap in our wrapper for the symbols we meter. cudart first asks cuGetProcAddress for *cuGetProcAddress
// itself* (ver 11030 -> v1 signature, >= 12000 -> v2) and then uses that pointer for everything else,
// so that request must be answered with our wrapper too.
static void wrap(const char* sym, void** pfn, int ver, cuuint64_t flags) {
  if (mlog_wrap(sym, pfn, flags)) return;
  if ((g_gtime || getenv("VP_GGATE")) && (!strcmp(sym, "cuGraphLaunch") || !strcmp(sym, "cuGraphLaunch_ptsz"))) {
    const int pt = strstr(sym, "_ptsz") != nullptr;
    if (*pfn && *pfn != (void*)&my_glaunch<0> && *pfn != (void*)&my_glaunch<1>) {
      real_glaunch[pt] = (glaunch_t)*pfn; *pfn = pt ? (void*)&my_glaunch<1> : (void*)&my_glaunch<0>;
    }
    return;
  }
  if (!pfn || !*pfn) return;
  if (!strcmp(sym, "cuGetProcAddress")) {
    if (ver >= 12000) { real_gpa2 = (gpa2_t)*pfn; *pfn = (void*)&my_gpa2; }
    else { real_gpa1 = (gpa1_t)*pfn; *pfn = (void*)&my_gpa1; }
    return;
  }
  if (!strcmp(sym, "cuDeviceGetAttribute") && !g_groups.empty()) { real_attr = (attr_t)*pfn; *pfn = (void*)&my_attr; return; }
  int v = (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) ? 1 : 0;
  if (!strcmp(sym, "cuLaunchKernel")) {
    real_launch[v] = (launch_t)*pfn;
    *pfn = v ? (void*)&my_launch<1> : (void*)&my_launch<0>;
  } else if (!strcmp(sym, "cuLaunchKernelEx")) {
    real_launchex[v] = (launchex_t)*pfn;
    if (!real_launch[v]) real_gpa2("cuLaunchKernel", (void**)&real_launch[v], 12000, flags, nullptr);
    *pfn = v ? (void*)&my_launchex<1> : (void*)&my_launchex<0>;
  }
}

static bool g_debug = getenv("VP_DEBUG") != nullptr;
static CUresult my_gpa2(const char* sym, void** pfn, int ver, cuuint64_t flags, CUdriverProcAddressQueryResult* st) {
  shm_init();
  if (g_debug) fprintf(stderr, "[vp_shim] gpa2 %s ver=%d flags=%llu\n", sym, ver, (unsigned long long)flags);
  CUresult r = real_gpa2(sym, pfn, ver, flags, st);
  if (r == CUDA_SUCCESS && g_on) wrap(sym, pfn, ver, flags);
  return r;
}
static CUresult my_gpa1(const char* sym, void** pfn, int ver, cuuint64_t flags) {
  shm_init();
  if (g_debug) fprintf(stderr, "[vp_shim] gpa1 %s ver=%d flags=%llu\n", sym, ver, (unsigned long long)flags);
  CUresult r = real_gpa1(sym, pfn, ver, flags);
  if (r == CUDA_SUCCESS && g_on) wrap(sym, pfn, ver, flags);
  return r;
}

// ------------------------------------------------------------------ the dlsym hook

// Exported under both glibc versions: cuBLAS/cuBLASLt reference dlsym@GLIBC_2.2.5, newer binaries dlsym@@GLIBC_2.34.
// An unversioned definition does not catch the versioned reference (cuBLAS launches went unmetered).
extern "C" void* vp_dlsym_impl(void* handle, const char* name);
extern "C" void* vp_dlsym_225(void* h, const char* n) { return vp_dlsym_impl(h, n); }
extern "C" void* vp_dlsym_234(void* h, const char* n) { return vp_dlsym_impl(h, n); }
__asm__(".symver vp_dlsym_225,dlsym@GLIBC_2.2.5");
__asm__(".symver vp_dlsym_234,dlsym@@GLIBC_2.34");

extern "C" void* vp_dlsym_impl(void* handle, const char* name) {
  init_real_dlsym();
  void* r = real_dlsym(handle, name);
  if (getenv("VP_DEBUG") && name && !strncmp(name, "cu", 2)) fprintf(stderr, "[vp_shim] dlsym %s -> %p\n", name, r);
  if (!r || !name) return r;
  // cuBLAS/cuBLASLt look up driver launch entry points directly with dlsym (not via cuGetProcAddress).
  if ((g_gtime || getenv("VP_GGATE")) && (!strcmp(name, "cuGraphLaunch") || !strcmp(name, "cuGraphLaunch_ptsz"))) {
    shm_init();
    if (!g_on) return r;
    if (!real_gpa2) real_gpa2 = (gpa2_t)real_dlsym(handle, "cuGetProcAddress_v2");
    const int pt = strstr(name, "_ptsz") != nullptr;
    real_glaunch[pt] = (glaunch_t)r; return pt ? (void*)&my_glaunch<1> : (void*)&my_glaunch<0>;
  }
  if (!strncmp(name, "cuLaunchKernel", 14)) {
    shm_init();
    if (!g_on) return r;
    if (!real_gpa2) real_gpa2 = (gpa2_t)real_dlsym(handle, "cuGetProcAddress_v2");
    const bool ptsz = strstr(name, "_ptsz") != nullptr;
    if (!strcmp(name, "cuLaunchKernel") || !strcmp(name, "cuLaunchKernel_ptsz")) {
      real_launch[ptsz] = (launch_t)r; return ptsz ? (void*)&my_launch<1> : (void*)&my_launch<0>;
    }
    if (!strcmp(name, "cuLaunchKernelEx") || !strcmp(name, "cuLaunchKernelEx_ptsz")) {
      real_launchex[ptsz] = (launchex_t)r;
      if (!real_launch[ptsz]) real_launch[ptsz] = (launch_t)real_dlsym(handle, ptsz ? "cuLaunchKernel_ptsz" : "cuLaunchKernel");
      return ptsz ? (void*)&my_launchex<1> : (void*)&my_launchex<0>;
    }
    return r;
  }
  if (!strcmp(name, "cuDeviceGetAttribute") && !g_groups.empty()) {
    shm_init();
    if (!real_gpa2) real_gpa2 = (gpa2_t)real_dlsym(handle, "cuGetProcAddress_v2");
    real_attr = (attr_t)r; return (void*)&my_attr;
  }
  if (!strcmp(name, "cuGetProcAddress_v2")) { real_gpa2 = (gpa2_t)r; return (void*)&my_gpa2; }
  if (!strcmp(name, "cuGetProcAddress")) {
    real_gpa1 = (gpa1_t)r;
    if (!real_gpa2) real_gpa2 = (gpa2_t)real_dlsym(handle, "cuGetProcAddress_v2");
    return (void*)&my_gpa1;
  }
  return r;
}

__attribute__((destructor)) static void vp_fini() {
  if (g_mlog) fflush(g_mlog);
  if (!g_on) return;
  fprintf(stderr, "[vp_shim] tenant=%s launches=%llu kernels=%u probes=%llu eff_mhz_avg=%.0f bw_gbs_avg=%.1f\n", getenv("VP_TENANT"),
          (unsigned long long)g_shm->launches, g_shm->nk, (unsigned long long)g_shm->probe_count,
          g_shm->probe_count ? g_shm->eff_mhz_sum / g_shm->probe_count : 0.0, g_shm->bw_count ? g_shm->bw_gbs_sum / g_shm->bw_count : 0.0);
  for (auto& kv : g_vs) if (kv.second.nt >= 16) fprintf(stderr, "[vp_shim] fit nt=%llu ms=%.3f s=%.2f\n", kv.second.nt, kv.second.ms, kv.second.s);
  for (unsigned i = 0; i < g_shm->nk; ++i)
    fprintf(stderr, "[vp_shim]   %8llu  %s\n", (unsigned long long)g_shm->k[i].count, g_shm->k[i].name);
}
