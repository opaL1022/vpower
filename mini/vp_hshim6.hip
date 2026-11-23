// vp_hshim6: + spin overhead compensation: every spin costs ~13 us more than requested on gfx1151 (dispatch + exit,
// measured with spincost.hip), so the emitted spin is debt - VP_SPIN_COST_US (default 13). Learning stops by itself
// when the calibrator stops (no low-clock samples), so "calibrate in warm-up, then freeze" needs no code.
// (v5 notes:) vp_hshim5: sensrt v3 -- launch time != execution time (a prefill enqueues a whole forward that runs ~100 ms later),
// so sample labels must avoid the window edges. The calibrator writes a phase byte: '3' = window starts in 0.2 s,
// '1' = low clock active, '2' = window ends in 0.25 s, '0' = normal. Samples launched in phase 3 or 2, or within 0.15 s
// after phase 1 began, are discarded; phase-1 samples after that are labelled low clock; phase 0 = full clock.
// No stretch is added in phases 1/2.
// (v4 notes:) vp_hshim4: sensrt v2 -- the calibrator publishes "calibration window active" in /dev/shm/vp_calib (1 byte '1'/'0';
// the low clock is VP_FCAL, default 1450); samples are labelled by that flag, not by the instantaneous sysfs clock
// (which ramps up after idle). Per (kernel x grid) key: EWMA time at f0 and at fcal; once both exist the key's s is
// folded into a per-kernel-NAME EWMA (sensitivity is a property of the kernel, the key space of serving is too sparse).
// No stretch is added inside calibration windows.
// (v3 notes:) vp_hshim3: + VP_MODE=sensrt -- per (kernel x grid) clock sensitivity estimated at runtime: a background thread
// reads the current GPU clock from sysfs (pp_dpm_sclk, the "*" level) every 2 ms; each sampled launch records the
// clock it ran at; a linear fit of time vs f0/f gives s = slope / (intercept + slope) at f0 (VP_F0, default 2900).
// Needs clock variation: the host (privileged hypervisor side) briefly lowers the clock in calibration windows.
// Until a key has >= 12 samples with spread, VP_SENS_DEFAULT is used.
// vp_hshim.hip -- vPower HIP shim (AMD): virtual DVFS by GPU-side stretching (fidelity study on a lockable-clock APU).
// LD_PRELOAD=./vp_hshim.so  VP_MODE=off|uniform|sens|duty  VP_VF=<target clock / base clock, e.g. 0.414>
//   VP_SENS_FILE=<"name<TAB>s" per line> (sens mode; missing names use VP_SENS_DEFAULT, default 1.0)
//   VP_PROFILE=<path>: at exit write "name<TAB>count<TAB>avg_ms" per kernel (from sampled events)
// stretch modes: after each launch, add est_ms(kernel) * s * (1/VP_VF - 1) to a per-stream debt; when the debt reaches
// VP_MIN_US (default 20 us) a spin kernel of that length is enqueued on the same stream (in order => the stream's
// next kernel starts later, as if this kernel had run slower). duty mode: host-side gate, launches only in the first
// VP_VF fraction of every 10 ms window (the duty-cycle approach from the H200 experiments).
// Build: clang++ -x hip --rocm-path=$R --offload-arch=gfx1151 -O2 -fPIC -shared -std=c++17 -isystem $R/include
//        vp_hshim.hip -o vp_hshim.so -L$R/lib -lamdhip64 -ldl -Wl,--version-script=vp_hshim.map
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <dlfcn.h>
#include <unistd.h>
#include <fcntl.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <atomic>
#include <thread>

__global__ void vp_spin(unsigned long long ticks) {
  if (threadIdx.x == 0) {
    unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < ticks) __builtin_amdgcn_s_sleep(2);
  }
}

typedef hipError_t (*launch_t)(const void*, dim3, dim3, void**, size_t, hipStream_t);
typedef hipError_t (*coop_t)(const void*, dim3, dim3, void**, unsigned int, hipStream_t);
typedef hipError_t (*extlaunch_t)(hipFunction_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, size_t,
                                  hipStream_t, void**, void**, hipEvent_t, hipEvent_t, uint32_t);
static launch_t real_launch;
static coop_t real_coop;
static extlaunch_t real_ext;

static int g_mode = 0;  // 0 off, 1 uniform, 2 sens, 3 duty
static double g_vf = 1.0, g_sdef = 1.0, g_min_us = 20.0, g_tick_per_us = 100.0, g_spin_cost_us = 13.0;
static std::unordered_map<std::string, double> g_sens;
struct KStat { std::string name; double ms = 0; unsigned long long n = 0, nt = 0; double s = 1.0;
  double sx = 0, sy = 0, sxx = 0, sxy = 0, cnt = 0, s_rt = -1; double ms_lo = 0; unsigned long long nlo = 0; };
static std::unordered_map<std::string, std::pair<double, int>> g_sname;  // name -> (EWMA s, updates)
static std::atomic<int> g_calib{0};
static double g_fcal = 1450;
static std::unordered_map<const void*, KStat> g_k;
static std::unordered_map<hipStream_t, double> g_debt_us;
struct Pend { const void* key; hipEvent_t e0, e1; unsigned mhz; };
static std::atomic<unsigned> g_mhz{0};
static double g_f0 = 2900;
static std::vector<Pend> g_pend;
static std::vector<std::pair<hipEvent_t, hipEvent_t>> g_free;
static std::mutex g_mu;
static thread_local int g_in = 0;
static bool g_init = false;
static const char* g_prof = nullptr;
static unsigned long long g_spins = 0;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void init() {
  if (g_init) return;
  g_init = true;
  real_launch = (launch_t)dlvsym(RTLD_NEXT, "hipLaunchKernel", "hip_4.2");
  real_coop = (coop_t)dlvsym(RTLD_NEXT, "hipLaunchCooperativeKernel", "hip_4.2");
  real_ext = (extlaunch_t)dlvsym(RTLD_NEXT, "hipExtModuleLaunchKernel", "hip_4.2");
  const char* m = getenv("VP_MODE");
  if (m) g_mode = !strcmp(m, "uniform") ? 1 : !strcmp(m, "sens") ? 2 : !strcmp(m, "duty") ? 3 : !strcmp(m, "sensrt") ? 4 : 0;
  if (const char* v = getenv("VP_F0")) g_f0 = atof(v);
  if (const char* v = getenv("VP_FCAL")) g_fcal = atof(v);
  std::thread([] {
    for (;;) {
      int fd = open("/dev/shm/vp_calib", O_RDONLY);
      if (fd >= 0) {
        char c = '0';
        if (read(fd, &c, 1) == 1) {
          int ph = c - '0';
          static int last = 0; static double t1 = 0;
          if (ph == 1 && last != 1) t1 = now_s();
          last = ph;
          // label: 0 = full clock sample, 1 = low clock sample, 2 = discard (edge), 3 = discard + no stretch
          int lab = ph == 0 ? 0 : ph == 3 ? 2 : ph == 2 ? 3 : (now_s() - t1 > 0.15 ? 1 : 3);
          g_calib = lab;
        }
        close(fd);
      }
      usleep(2000);
    }
  }).detach();
  if (const char* v = getenv("VP_VF")) g_vf = atof(v);
  if (const char* v = getenv("VP_SENS_DEFAULT")) g_sdef = atof(v);
  if (const char* v = getenv("VP_MIN_US")) g_min_us = atof(v);
  if (const char* v = getenv("VP_SPIN_COST_US")) g_spin_cost_us = atof(v);
  g_prof = getenv("VP_PROFILE");
  if (const char* f = getenv("VP_SENS_FILE")) {
    std::ifstream in(f);
    std::string line;
    while (std::getline(in, line)) {
      auto t = line.rfind('\t');
      if (t != std::string::npos) g_sens[line.substr(0, t)] = atof(line.c_str() + t + 1);
    }
  }
  int rate = 0;  // wall clock rate in kHz
  if (hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, 0) == hipSuccess && rate > 0) g_tick_per_us = rate / 1000.0;
  fprintf(stderr, "[vp_hshim] mode=%d vf=%.3f sens_entries=%zu wallclock=%.1f ticks/us real=%p/%p/%p\n", g_mode, g_vf,
          g_sens.size(), g_tick_per_us, (void*)real_launch, (void*)real_coop, (void*)real_ext);
}

static void drain() {
  size_t k = 0;
  for (; k < g_pend.size(); ++k) {
    if (hipEventQuery(g_pend[k].e1) != hipSuccess) break;
    float ms = 0;
    hipEventElapsedTime(&ms, g_pend[k].e0, g_pend[k].e1);
    KStat& st = g_k[g_pend[k].key];
    unsigned lab = g_pend[k].mhz;
    if (lab == 0) { st.ms = st.nt == 0 ? ms : 0.8 * st.ms + 0.2 * ms; st.nt++; }
    else if (lab == 1) { st.ms_lo = st.nlo == 0 ? ms : 0.8 * st.ms_lo + 0.2 * ms; st.nlo++; }
    if (st.nt >= 2 && st.nlo >= 1 && st.ms > 0) {
      double sv = (st.ms_lo / st.ms - 1.0) / (g_f0 / g_fcal - 1.0);
      sv = sv < 0 ? 0 : (sv > 1.2 ? 1.2 : sv);
      auto& e = g_sname[st.name];
      e.first = e.second == 0 ? sv : 0.9 * e.first + 0.1 * sv; e.second++;
      st.s_rt = e.first; st.cnt = e.second;
    }
    g_free.push_back({g_pend[k].e0, g_pend[k].e1});
  }
  g_pend.erase(g_pend.begin(), g_pend.begin() + k);
}

static KStat& stat_for(const void* key, const char* name) {
  auto it = g_k.find(key);
  if (it != g_k.end()) return it->second;
  KStat& st = g_k[key];
  st.name = name ? name : "?";
  auto s = g_sens.find(st.name);
  st.s = s != g_sens.end() ? s->second : g_sdef;
  return st;
}

static void duty_gate() {
  const double P = 0.010, on = P * g_vf;
  double pos = fmod(now_s(), P);
  if (pos >= on) usleep((useconds_t)((P - pos) * 1e6));
}

// per-launch key = kernel x grid shape: the same kernel runs with very different grids (prefill vs decode), and one
// average time for both over-stretches the small instances (serving test, 2026-10-30).
static const void* shape_key(const void* f, uint32_t gx, uint32_t gy, uint32_t gz) {
  uint64_t h = (uint64_t)(size_t)f;
  h ^= (uint64_t)gx * 0x9E3779B97F4A7C15ull; h ^= (uint64_t)gy * 0xC2B2AE3D27D4EB4Full; h ^= (uint64_t)gz * 0x165667B19E3779F9ull;
  return (const void*)(size_t)h;
}

template <class F>
static hipError_t wrap(const void* key, const void* fn, const char* (*namef)(const void*, hipStream_t), hipStream_t s, F&& doit) {
  if (g_in) return doit();
  g_in = 1;
  std::unique_lock<std::mutex> lk(g_mu);
  init();
  KStat& st = stat_for(key, g_k.count(key) ? nullptr : namef(fn, s));
  st.n++;
  bool sample = (st.n % 8) == 1;
  hipEvent_t e0 = nullptr, e1 = nullptr;
  if (sample) {
    drain();
    if (!g_free.empty()) { e0 = g_free.back().first; e1 = g_free.back().second; g_free.pop_back(); }
    else { hipEventCreate(&e0); hipEventCreate(&e1); }
  }
  lk.unlock();
  if (g_mode == 3 && g_vf < 1.0) duty_gate();
  unsigned mhz_now = (unsigned)g_calib.load();   // 0 full, 1 low (label), 2 discard, 3 discard + no stretch
  if (sample) hipEventRecord(e0, s);
  hipError_t r = doit();
  if (sample) hipEventRecord(e1, s);
  lk.lock();
  if (sample) g_pend.push_back({key, e0, e1, mhz_now});
  if ((g_mode == 1 || g_mode == 2 || g_mode == 4) && g_vf < 1.0 && st.nt > 0 && !(g_mode == 4 && (mhz_now == 1 || mhz_now == 3))) {
    double sens = g_mode == 1 ? 1.0 : g_mode == 2 ? st.s : g_sdef;
    if (g_mode == 4) { auto it = g_sname.find(st.name); if (it != g_sname.end() && it->second.second > 0) sens = it->second.first; }
    double& debt = g_debt_us[s];
    debt += st.ms * 1000.0 * sens * (1.0 / g_vf - 1.0);
    if (debt >= g_min_us) {
      double eff = debt - g_spin_cost_us;
      unsigned long long ticks = (unsigned long long)((eff > 0 ? eff : 0) * g_tick_per_us);
      debt = 0;
      void* args[] = {&ticks};
      real_launch((const void*)vp_spin, dim3(1), dim3(64), args, 0, s);
      g_spins++;
    }
  }
  lk.unlock();
  g_in = 0;
  return r;
}

static const char* name_ptr(const void* f, hipStream_t s) { return hipKernelNameRefByPtr(f, s); }
static const char* name_fn(const void* f, hipStream_t) { return hipKernelNameRef((hipFunction_t)f); }

extern "C" hipError_t vp_hipLaunchKernel(const void* f, dim3 g, dim3 b, void** a, size_t sh, hipStream_t s) {
  if (!real_launch) init();
  return wrap(shape_key(f, g.x, g.y, g.z), f, name_ptr, s, [&] { return real_launch(f, g, b, a, sh, s); });
}
extern "C" hipError_t vp_hipLaunchCooperativeKernel(const void* f, dim3 g, dim3 b, void** a, unsigned int sh, hipStream_t s) {
  if (!real_coop) init();
  return wrap(shape_key(f, g.x, g.y, g.z), f, name_ptr, s, [&] { return real_coop(f, g, b, a, sh, s); });
}
extern "C" hipError_t vp_hipExtModuleLaunchKernel(hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx,
                                                  uint32_t ly, uint32_t lz, size_t sh, hipStream_t s, void** p, void** e,
                                                  hipEvent_t se, hipEvent_t ee, uint32_t fl) {
  if (!real_ext) init();
  return wrap(shape_key((const void*)f, gx, gy, gz), (const void*)f, name_fn, s, [&] { return real_ext(f, gx, gy, gz, lx, ly, lz, sh, s, p, e, se, ee, fl); });
}
__asm__(".symver vp_hipLaunchKernel,hipLaunchKernel@@hip_4.2");
__asm__(".symver vp_hipLaunchCooperativeKernel,hipLaunchCooperativeKernel@@hip_4.2");
__asm__(".symver vp_hipExtModuleLaunchKernel,hipExtModuleLaunchKernel@@hip_4.2");

__attribute__((destructor)) static void fini() {
  fprintf(stderr, "[vp_hshim] kernels=%zu spins=%llu\n", g_k.size(), g_spins);
  if (!g_prof) return;
  std::lock_guard<std::mutex> lk(g_mu);
  drain();
  FILE* f = fopen(g_prof, "w");
  if (!f) return;
  for (auto& kv : g_k)
    if (kv.second.nt) fprintf(f, "%s\t%llu\t%.6f\t%.3f\t%.0f\n", kv.second.name.c_str(), kv.second.n, kv.second.ms,
                              g_sname.count(kv.second.name) ? g_sname[kv.second.name].first : -1.0,
                              g_sname.count(kv.second.name) ? (double)g_sname[kv.second.name].second : 0.0);
  fclose(f);
}
