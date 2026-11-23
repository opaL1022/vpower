// vp_ctl.cpp — vPower controller (the "hypervisor" half). Opens each tenant's shared page, samples NVML,
// and logs a time series.
//
//   vp_ctl --tenants=A,B --secs=8 --period_ms=10 --pci=0000:5C:00.0 --out=ts.csv
//          [--policy=none|s2|s3 --lt=A --be=B --budget_w=300 --jbe=1.555 --sens=<kernel>:1,<kernel>:0]
//
// Policies (gate = the BE tenant's shim `pause` flag):
//   s2: joule token bucket on the BE tenant. Tokens refill at budget_w; every BE launch costs jbe joules
//       (S1 table: dynamic energy per launch measured solo). Empty bucket -> pause BE launches.
//   s3: same bucket, but enforced only while the LT tenant is launching clock-sensitive kernels (sens=1);
//       otherwise BE runs free. Rationale: under the power cap only clock-bound victims lose time.
//   fb: channel-aware feedback. sens: 1 = clock-sensitive, 2 = bandwidth-sensitive. While LT runs a class-c
//       kernel, compare LT's canary for that channel (clock: eff MHz vs --eff_ref; bandwidth: GB/s vs --bw_ref)
//       with its reference; below (1 - delta) -> multiplicative decrease of the BE budget, else additive increase
//       (AIMD, every --aimd_ms). The budget feeds the same joule bucket.
//   s2p / fbp: same budgets as s2 / fb, but enforced by *pacing* instead of pause/resume: before every BE
//       launch the shim sleeps pace_us = max(0, jbe/budget - tbe) so BE runs at a steady duty cycle.
//       (On/off gating near the power cap causes ~5 ms clock dips on co-runners; pacing avoids load steps.)
//
// Build: g++ -O2 -std=c++17 vp_ctl.cpp -I/usr/local/cuda/include -L/usr/lib64 -lnvidia-ml -lrt -o vp_ctl

#include <fcntl.h>
#include <nvml.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <algorithm>
#include <vector>

#include "vp_shm.h"

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::string arg(int argc, char** argv, const char* k, const char* d) {
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], k, strlen(k))) return argv[i] + strlen(k);
  return d;
}

static VpShm* open_tenant(const std::string& t) {
  std::string path = "/vp_" + t;
  int fd = shm_open(path.c_str(), O_CREAT | O_RDWR, 0600);  // create if the tenant has not started yet
  if (fd < 0) { perror("shm_open"); exit(1); }
  if (ftruncate(fd, sizeof(VpShm)) != 0) { perror("ftruncate"); exit(1); }
  void* m = mmap(nullptr, sizeof(VpShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (m == MAP_FAILED) { perror("mmap"); exit(1); }
  VpShm* s = (VpShm*)m;
  if (s->magic != VP_MAGIC) { memset(s, 0, sizeof(VpShm)); s->magic = VP_MAGIC; }
  return s;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  std::vector<std::string> names;
  { std::string t = arg(argc, argv, "--tenants=", ""); size_t i = 0;
    while (i < t.size()) { size_t j = t.find(',', i); if (j == std::string::npos) j = t.size(); names.push_back(t.substr(i, j - i)); i = j + 1; } }
  double secs = atof(arg(argc, argv, "--secs=", "8").c_str());
  int period = atoi(arg(argc, argv, "--period_ms=", "10").c_str());
  std::string pci = arg(argc, argv, "--pci=", ""), out = arg(argc, argv, "--out=", "ts.csv");
  std::string policy = arg(argc, argv, "--policy=", "none"), lt = arg(argc, argv, "--lt=", "A"), be = arg(argc, argv, "--be=", "B");
  double budget_w = atof(arg(argc, argv, "--budget_w=", "300").c_str()), jbe = atof(arg(argc, argv, "--jbe=", "1.0").c_str());
  double eff_ref = atof(arg(argc, argv, "--eff_ref=", "1980").c_str()), bw_ref = atof(arg(argc, argv, "--bw_ref=", "0").c_str());
  double delta = atof(arg(argc, argv, "--delta=", "0.02").c_str()), aimd_s = atof(arg(argc, argv, "--aimd_ms=", "100").c_str()) / 1000.0;
  const double budget_max = budget_w, budget_min = 20;
  const double tbe_s = atof(arg(argc, argv, "--tbe_us=", "3550").c_str()) * 1e-6;  // BE launch duration when unthrottled
  const bool pacing = policy == "s2p" || policy == "fbp";
  std::vector<std::pair<std::string, int>> sens;
  { std::string t = arg(argc, argv, "--sens=", ""); size_t i = 0;
    while (i < t.size()) { size_t j = t.find(',', i); if (j == std::string::npos) j = t.size();
      std::string e = t.substr(i, j - i); size_t c = e.rfind(':');
      if (c != std::string::npos) sens.push_back({e.substr(0, c), atoi(e.c_str() + c + 1)}); i = j + 1; } }

  if (nvmlInit_v2() != NVML_SUCCESS) { fprintf(stderr, "nvmlInit failed\n"); return 1; }
  nvmlDevice_t dev;
  if (!pci.empty()) { if (nvmlDeviceGetHandleByPciBusId_v2(pci.c_str(), &dev) != NVML_SUCCESS) { fprintf(stderr, "bad pci %s\n", pci.c_str()); return 1; } }
  else nvmlDeviceGetHandleByIndex_v2(0, &dev);

  std::vector<VpShm*> sh; for (auto& n : names) sh.push_back(open_tenant(n));
  VpShm *L = nullptr, *B = nullptr;
  for (size_t i = 0; i < names.size(); ++i) { if (names[i] == lt) L = sh[i]; if (names[i] == be) B = sh[i]; }
  const bool ctl_on = policy != "none" && L && B;
  double tokens = 0, last_t = 0, sens_until = -1, paused_time = 0, last_aimd = 0, budget_sum = 0; int budget_n = 0;
  int lt_class = 0;  // channel class of the LT kernel seen most recently
  uint64_t last_be = 0; std::vector<uint64_t> last_lk(VP_MAXK, 0);
  if (B) B->pause = 0;
  FILE* f = fopen(out.c_str(), "w");
  fprintf(f, "t,abs,E_mJ,W,MHz,capped,gate,budget,lt_bw,pace_us,lt_eff,reasons,tempC,memC");
  for (auto& n : names) fprintf(f, ",%s_launches,%s_eff", n.c_str(), n.c_str());
  fprintf(f, "\n");
  double t0 = now_s();
  while (now_s() - t0 < secs) {
    unsigned long long e = 0; nvmlDeviceGetTotalEnergyConsumption(dev, &e);
    unsigned mw = 0; nvmlFieldValue_t fv{}; fv.fieldId = NVML_FI_DEV_POWER_INSTANT;
    if (nvmlDeviceGetFieldValues(dev, 1, &fv) == NVML_SUCCESS && fv.nvmlReturn == NVML_SUCCESS) mw = fv.value.uiVal; else nvmlDeviceGetPowerUsage(dev, &mw);
    unsigned mhz = 0; nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &mhz);
    unsigned long long rs = 0; nvmlDeviceGetCurrentClocksEventReasons(dev, &rs);
    unsigned temp = 0; nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp);
    unsigned memc = 0; { nvmlFieldValue_t mv{}; mv.fieldId = NVML_FI_DEV_MEMORY_TEMP;
      if (nvmlDeviceGetFieldValues(dev, 1, &mv) == NVML_SUCCESS && mv.nvmlReturn == NVML_SUCCESS) memc = mv.value.uiVal; }
    double t = now_s() - t0;
    if (ctl_on) {
      double dt = last_t > 0 ? t - last_t : 0; last_t = t;
      uint64_t lb = B->launches; tokens += budget_w * dt - (double)(lb - last_be) * jbe; last_be = lb;
      if (tokens > budget_w * 0.05) tokens = budget_w * 0.05;  // at most a 50 ms burst
      // which LT kernels moved since the last tick? any clock-sensitive one keeps enforcement on for 50 ms
      for (unsigned k = 0; k < L->nk; ++k) {
        uint64_t c = L->k[k].count;
        if (c != last_lk[k]) { last_lk[k] = c; for (auto& sv : sens) if (sv.second && strstr(L->k[k].name, sv.first.c_str())) { sens_until = t + 0.05; lt_class = sv.second; } }
      }
      if ((policy == "fb" || policy == "fbp") && t - last_aimd >= aimd_s) {
        last_aimd = t;
        bool hurt = false;
        if (t < sens_until && lt_class == 1) hurt = L->eff_mhz_last > 0 && L->eff_mhz_last < eff_ref * (1 - delta);
        if (t < sens_until && lt_class == 2) hurt = bw_ref > 0 && L->bw_gbs_last > 0 && L->bw_gbs_last < bw_ref * (1 - delta);
        budget_w = hurt ? std::max(budget_min, budget_w * 0.7) : std::min(budget_max, budget_w + 20);
      }
      budget_sum += budget_w; ++budget_n;
      if (pacing) {
        double gap = jbe / std::max(budget_w, 1.0) - tbe_s;
        B->pace_us = gap > 0 ? (uint32_t)(gap * 1e6) : 0; B->pause = 0;
      } else {
        bool enforce = policy == "s2" || policy == "fb" || (policy == "s3" && t < sens_until);
        B->pause = (enforce && tokens < 0) ? 1 : 0;
        if (B->pause) paused_time += dt;
      }
    }
    fprintf(f, "%.4f,%.6f,%llu,%.1f,%u,%d,%d,%.0f,%.1f,%u,%.0f,%llu,%u,%u", t, now_s(), e, mw / 1000.0, mhz, (rs & nvmlClocksEventReasonSwPowerCap) ? 1 : 0,
            B ? (int)B->pause : 0, budget_w, L ? L->bw_gbs_last : 0.0, B ? (unsigned)B->pace_us : 0u, L ? L->eff_mhz_last : 0.0, rs, temp, memc);
    for (auto* s : sh) fprintf(f, ",%llu,%.0f", (unsigned long long)s->launches, s->eff_mhz_last);
    fprintf(f, "\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(period));
  }
  fclose(f);
  if (B) { B->pause = 0; B->pace_us = 0; }
  if (ctl_on) printf("CTLPOL,%s,budget_end=%.0f,budget_mean=%.0f,jbe=%.4f,paused_s=%.2f,of=%.2f\n", policy.c_str(), budget_w,
                     budget_n ? budget_sum / budget_n : budget_w, jbe, paused_time, secs);
  for (size_t i = 0; i < sh.size(); ++i) {
    printf("CTL,%s,launches=%llu,probes=%llu,eff_avg=%.0f,bw_avg=%.1f", names[i].c_str(), (unsigned long long)sh[i]->launches,
           (unsigned long long)sh[i]->probe_count, sh[i]->probe_count ? sh[i]->eff_mhz_sum / sh[i]->probe_count : 0.0,
           sh[i]->bw_count ? sh[i]->bw_gbs_sum / sh[i]->bw_count : 0.0);
    for (unsigned k = 0; k < sh[i]->nk; ++k) printf(";%s=%llu", sh[i]->k[k].name, (unsigned long long)sh[i]->k[k].count);
    printf("\n");
  }
  nvmlShutdown();
  return 0;
}
