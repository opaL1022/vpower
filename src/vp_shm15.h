// vp_shm.h — shared page between a tenant's shim (writer of stats, reader of gate) and the controller.
#pragma once
#include <cstdint>

#define VP_MAGIC 0x56504f57u  // "VPOW"
#define VP_MAXK 64
#define VP_NAME 96
#define VP_GT 512

struct VpKernel {
  char name[VP_NAME];
  volatile uint64_t count;
};

struct VpShm {
  uint32_t magic;
  int32_t pid;
  volatile uint64_t launches;        // all metered launches
  volatile uint32_t nk;              // kernels seen
  VpKernel k[VP_MAXK];
  volatile double eff_mhz_last;      // canary: real SM clock of this tenant's SMs
  volatile double eff_mhz_sum;
  volatile uint64_t probe_count;
  volatile double bw_gbs_last;       // bandwidth canary: GB/s per probe block on this tenant's SMs
  volatile double bw_gbs_sum;
  volatile uint64_t bw_count;
  // ---- written by the controller (S2/S3 gate) ----
  volatile uint32_t pace_us;         // sleep before every launch
  volatile uint32_t pause;           // block launches while non-zero
  volatile uint32_t pace_cls[4];     // per kernel class pace (S6 channel-aware); 0 = use pace_us
  // ---- shim8: GPU time of every cuGraphLaunch (VP_GTIME=1), ring buffer written by the shim ----
  volatile uint64_t gt_head;         // number of entries ever written; slot = i % VP_GT
  struct { volatile uint64_t key; volatile float ms; volatile float pad; volatile double t; } gt[512];
  // ---- shim10: duty-cycle gate (controller-written). 0 or >= 100 = unrestricted; otherwise launches (kernels and
  // graphs) are only issued during the first duty_pct % of every duty_period_us window.
  volatile uint32_t duty_pct;
  volatile uint32_t duty_period_us;
  // ---- shim11: virtual DVFS (controller-written). vf_milli = target clock / full clock * 1000; 0 or >= 1000 = off.
  // Every kernel / graph launch is followed by a GPU-side spin of est_time * sensitivity * (1000/vf_milli - 1).
  volatile uint32_t vf_milli;
  volatile uint32_t vdv_spins;      // written by the shim: spins issued (diagnostic)
  // ---- shim13: cumulative estimated GPU busy time of this tenant (sum over launches of the kernel's EWMA time), us
  volatile uint64_t busy_us;
  // ---- shim14: busy time per kernel class (0 other, 1 bandwidth, 2 compute / tensor), us
  volatile uint64_t busy_cls_us[3];
  // ---- shim15: interleaving. maxq_us (controller-written): keep at most this much estimated GPU work queued (0 = off).
  // waiting: set by the shim while a launch is held by `pause`, cleared by the arbiter when it grants.
  // vft_us: CLOCK_MONOTONIC us at which the work launched so far is estimated to finish.
  volatile uint32_t maxq_us;
  volatile uint32_t waiting;
  volatile uint64_t vft_us;
};
