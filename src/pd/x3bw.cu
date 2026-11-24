// x3bw.cu -- X3: which per-SM resource ties "number of SMs" to "bytes in flight", and ways around it (H200, sm_90a).
// Every kernel runs eagerly on a green context built from the first k 8-SM groups (cuDevSmResourceSplitByCount) -- no
// CUDA graphs (graphs captured on an ordinary stream ignore the green-context SM limit, MEASURE.md X1/x3_graphgc).
//
// Experiments (selected with argv[1]; default "all" in the job):
//   lat     dependent-load pointer chase, 1 thread: L2-resident (8 MB) and DRAM (1 GB) latency.
//   ldg     plain loads, sweep vector width W {4,8,16} x unroll U x (blocks/SM, threads); DRAM (fresh region) and
//           L2-resident (16 MB looped) -> is the per-SM plateau set by bytes, by load instructions, or by a rate cap?
//   tma     TMA bulk copies global->smem with a MINIMAL consumer (1 thread waits on the mbarrier and re-issues; nobody
//           reads the data): in-flight bytes per SM T x chunk size c x CTAs/SM; DRAM and L2. Also measures per-op latency
//           (clock64 at issue and at observed completion) -> Little's law check with exactly known in-flight bytes.
//   lgsts   cp.async.cg 16 B (LDGSTS, what Triton uses without TMA): stages x per-thread copies x threads; DRAM.
//   pfsmoke does cp.async.bulk.prefetch.L2 / prefetch.global.L2 / a copy-engine memcpy actually leave the data in L2?
//   ce      copy engine: cudaMemcpyAsync D2D bandwidth with 1/2/4 streams, alone and while a pure-compute spinner holds
//           every SM (does the copy need SMs?).
//   curves  effective DRAM read bandwidth vs SM count for: LDG, TMA, LDG+L2::256B hint, LDG+prefetch.global.L2 lead,
//           TMA+cp.async.bulk.prefetch.L2 lead (self-prefetch), dedicated prefetch SMs + reader SMs (paced by a progress
//           counter), copy-engine staging into an L2-resident ring (stream mem-ops ready/consumed flags, no host sync).
//   one     single config for ncu: ./x3bw one <ldg|tma|pf> <nsm> <dram|l2> [params...]
// Output: CSV lines "exp,kind,mode,nsm,cfg,bytes,us,gbps,x1,x2" (x1/x2 = extra, see each experiment).
// Build: nvcc -O3 -arch=sm_90a -std=c++17 x3bw.cu -lcuda -o x3bw
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <map>
#include <set>
#include <string>
#include <algorithm>
#include <random>
#include <ctime>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define CD(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(e_, &s_); fprintf(stderr, "CU %s at %d: %s\n", #x, __LINE__, s_); exit(1); } } while (0)

typedef unsigned long long u64;
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bulk_pf(const void* g, unsigned n) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(g), "r"(n) : "memory");
}
__device__ __forceinline__ void line_pf(const void* g) { asm volatile("prefetch.global.L2 [%0];" :: "l"(g) : "memory"); }

// ---------------------------------------------------------------- pointer chase (latency)
__global__ void k_chase_init(unsigned* buf, const unsigned* perm, unsigned n) {  // line perm[i] -> perm[i+1]
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    buf[(size_t)perm[i] * 32] = perm[(i + 1) % n] * 32u;
}
__global__ void k_chase(const unsigned* buf, unsigned start, int hops, u64* out) {
  unsigned idx = start; u64 t0 = clock64();
  for (int i = 0; i < hops; ++i) idx = __ldcg(buf + idx);
  u64 t1 = clock64();
  u64 g0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  out[0] = t1 - t0; out[1] = idx; out[2] = g0;
}
__global__ void k_clk(u64* out, int ns) {  // SM clock vs globaltimer
  u64 g0, g1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0)); u64 c0 = clock64();
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1)); } while (g1 - g0 < (u64)ns);
  u64 c1 = clock64(); out[0] = c1 - c0; out[1] = g1 - g0;
}

// ---------------------------------------------------------------- plain loads
template <int W> struct VT;
template <> struct VT<4> { typedef unsigned T; };
template <> struct VT<8> { typedef uint2 T; };
template <> struct VT<16> { typedef uint4 T; };
template <int W, bool HINT> __device__ __forceinline__ typename VT<W>::T ld(const typename VT<W>::T* p);
template <> __device__ __forceinline__ unsigned ld<4, false>(const unsigned* p) { return __ldcg(p); }
template <> __device__ __forceinline__ uint2 ld<8, false>(const uint2* p) { return __ldcg(p); }
template <> __device__ __forceinline__ uint4 ld<16, false>(const uint4* p) { return __ldcg(p); }
template <> __device__ __forceinline__ unsigned ld<4, true>(const unsigned* p) {
  unsigned v; asm volatile("ld.global.cg.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
template <> __device__ __forceinline__ uint2 ld<8, true>(const uint2* p) {
  uint2 v; asm volatile("ld.global.cg.L2::256B.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
template <> __device__ __forceinline__ uint4 ld<16, true>(const uint4* p) {
  uint4 v; asm volatile("ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ unsigned fold(unsigned v) { return v; }
__device__ __forceinline__ unsigned fold(uint2 v) { return v.x ^ v.y; }
__device__ __forceinline__ unsigned fold(uint4 v) { return v.x ^ v.y ^ v.z ^ v.w; }

// region = bytes of the buffer that is walked; passes = how many times (L2 mode loops a small region).
// PF: lanes that start a 128-B line issue prefetch.global.L2 for the same position pf_lead bytes ahead (same pass).
template <int W, int U, bool HINT, bool PF>
__global__ void k_ldg(const char* base, size_t region, int passes, size_t pf_lead, unsigned* out) {
  typedef typename VT<W>::T T;
  const T* p = (const T*)base; size_t n = region / W;
  unsigned acc = 0;
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nth = (size_t)gridDim.x * blockDim.x, stride = nth * U;
  bool pfl = PF && ((threadIdx.x * W) % 128 == 0);
  size_t pfe = pf_lead / W;
  for (int ps = 0; ps < passes; ++ps)
    for (size_t i = tid; i < n; i += stride) {
      T v[U];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        size_t j = i + (size_t)u * nth;
        if (PF && pfl && j + pfe < n) line_pf(p + j + pfe);
        v[u] = j < n ? ld<W, HINT>(p + j) : T();
      }
#pragma unroll
      for (int u = 0; u < U; ++u) acc ^= fold(v[u]);
    }
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}

// ---------------------------------------------------------------- TMA bulk, minimal consumer
// One thread per CTA (blockDim 32, lane 0 works). S stages of `chunk` bytes. Chunks of the walk are numbered
// c = blockIdx.x + k*gridDim.x over total/chunk; the address is (c mod region_chunks)*chunk (L2 mode loops).
// pf_chunks > 0: when issuing chunk c also issue cp.async.bulk.prefetch.L2 for chunk c+pf_chunks (if < total).
// progress != nullptr: atomicAdd(progress, 1) per completed chunk (pacing for a dedicated prefetcher).
// lat[blockIdx]: {sum of (observed completion - issue) cycles, completions, clock cycles of the loop, max stall}.
__global__ void k_tma(const char* g, size_t region, size_t total, unsigned chunk, int S, unsigned pf_chunks,
                      unsigned* progress, u64* lat) {
  extern __shared__ __align__(128) unsigned char sm[];
  if (threadIdx.x != 0) return;
  u64* bars = (u64*)sm; u64* ts = bars + S;
  unsigned char* buf = sm + ((S * 16 + 127) / 128) * 128;
  unsigned nreg = (unsigned)(region / chunk), ntot = (unsigned)(total / chunk);
  for (int s = 0; s < S; ++s) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(smem_u32(&bars[s])));
  asm volatile("fence.proxy.async.shared::cta;");
  unsigned step = gridDim.x, c_issue = blockIdx.x, a_issue = blockIdx.x % (nreg ? nreg : 1);
  unsigned pstep = step % nreg;
  auto issue = [&](int s) {
    unsigned b = smem_u32(&bars[s]);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(chunk) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(buf + (size_t)s * chunk)), "l"(g + (size_t)a_issue * chunk), "r"(chunk), "r"(b) : "memory");
    if (pf_chunks) { unsigned cp = c_issue + pf_chunks; if (cp < ntot) bulk_pf(g + (size_t)(cp % nreg) * chunk, chunk); }
    ts[s] = clock64();
    c_issue += step; a_issue += pstep; if (a_issue >= nreg) a_issue -= nreg;
  };
  unsigned mine = blockIdx.x < ntot ? (ntot - blockIdx.x + step - 1) / step : 0;
  u64 t0 = clock64(), lsum = 0, lmax = 0;
  for (int s = 0; s < S && (unsigned)s < mine; ++s) issue(s);
  int s = 0; unsigned ph = 0;
  for (unsigned it = 0; it < mine; ++it) {
    unsigned b = smem_u32(&bars[s]), done = 0;
    while (!done)
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                   : "=r"(done) : "r"(b), "r"(ph) : "memory");
    u64 now = clock64(), d = now - ts[s]; lsum += d; lmax = d > lmax ? d : lmax;
    if (progress) atomicAdd(progress, 1u);
    if (it + S < mine) issue(s);
    if (++s == S) { s = 0; ph ^= 1; }
  }
  u64 t1 = clock64();
  if (lat) { lat[blockIdx.x * 4 + 0] = lsum; lat[blockIdx.x * 4 + 1] = mine; lat[blockIdx.x * 4 + 2] = t1 - t0; lat[blockIdx.x * 4 + 3] = lmax; }
}

// ---------------------------------------------------------------- LDGSTS (cp.async.cg 16 B), S-stage ring per thread
template <int S>
__global__ void k_lgsts(const char* g, size_t total, int U, unsigned* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  size_t tile = (size_t)blockDim.x * U * 16, ntile = total / tile;
  size_t t = blockIdx.x, step = gridDim.x;
  auto issue = [&](int st, size_t tt) {
    for (int u = 0; u < U; ++u) {
      size_t off = tt * tile + ((size_t)u * blockDim.x + threadIdx.x) * 16;
      unsigned dst = smem_u32(sm + ((size_t)st * U * blockDim.x + (size_t)u * blockDim.x + threadIdx.x) * 16);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(g + off) : "memory");
    }
  };
  size_t mine = t < ntile ? (ntile - t + step - 1) / step : 0;
  for (int st = 0; st < S - 1; ++st) { if ((size_t)st < mine) issue(st, t + st * step); asm volatile("cp.async.commit_group;"); }
  unsigned acc = 0;
  for (size_t it = 0; it < mine; ++it) {
    size_t nx = it + S - 1;
    if (nx < mine) issue((int)(nx % S), t + nx * step);
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group %0;" :: "n"(S - 1) : "memory");
    acc ^= ((const unsigned*)(sm + ((size_t)(it % S) * U * blockDim.x + threadIdx.x) * 16))[0];
  }
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}

// ---------------------------------------------------------------- prefetch-only and paced prefetcher
__global__ void k_pfonly_bulk(const char* g, size_t region, unsigned chunk) {
  if (threadIdx.x) return;
  size_t n = region / chunk;
  for (size_t c = blockIdx.x; c < n; c += gridDim.x) bulk_pf(g + c * chunk, chunk);
}
__global__ void k_pfonly_line(const char* g, size_t region) {
  size_t n = region / 128;
  for (size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x; c < n; c += (size_t)gridDim.x * blockDim.x) line_pf(g + c * 128);
}
// lane 0 of each CTA claims prefetch chunk p (global counter) and waits until p*pfc < done*rchunk + lead.
__global__ void k_pfpace(const char* g, size_t total, unsigned pfc, size_t lead, const unsigned* done, unsigned rchunk,
                         unsigned* next) {
  if (threadIdx.x) return;
  size_t n = total / pfc;
  while (true) {
    unsigned p = atomicAdd(next, 1u);
    if (p >= n) break;
    while ((size_t)p * pfc >= (size_t)(*(volatile const unsigned*)done) * rchunk + lead) __nanosleep(100);
    bulk_pf(g + (size_t)p * pfc, pfc);
  }
}

// ---------------------------------------------------------------- copy-engine staging ring: reader side
// Slab i lives in ring slot i % NB (each SL bytes). Thread 0 of each block waits for ready[i] (written by
// cuStreamWriteValue32 after the CE copy), the block reads its part of the slab with 16-B loads, the last block to
// finish slab i publishes consumed = i+1 (CE waits on it before overwriting the slot).
__global__ void k_ce_reader(const char* ring, int NB, size_t SL, int nslab, const unsigned* ready, unsigned* consumed,
                            unsigned* blkcnt, unsigned* out) {
  unsigned acc = 0; size_t n16 = SL / 16;
  for (int i = 0; i < nslab; ++i) {
    if (threadIdx.x == 0) { while (*(volatile const unsigned*)&ready[i] == 0) __nanosleep(64); }
    __syncthreads();
    const uint4* p = (const uint4*)(ring + (size_t)(i % NB) * SL);
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nth = (size_t)gridDim.x * blockDim.x;
    for (size_t j = tid; j < n16; j += nth * 4) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) { size_t k = j + u * nth; v[u] = k < n16 ? __ldcg(p + k) : make_uint4(0, 0, 0, 0); }
#pragma unroll
      for (int u = 0; u < 4; ++u) acc ^= fold(v[u]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      if (atomicAdd(&blkcnt[i], 1u) == gridDim.x - 1) { __threadfence(); atomicMax(consumed, (unsigned)(i + 1)); }
    }
  }
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}

__global__ void k_spin(u64 ns, unsigned* out) {  // pure compute: spin on globaltimer, no memory traffic
  u64 g0, g1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1)); } while (g1 - g0 < ns);
  if (g1 == 1) out[0] = 1;
}
__global__ void k_smid(unsigned* out) {
  unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  if (threadIdx.x == 0) out[blockIdx.x] = id;
  u64 t0, t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < 200000);
}

// ================================================================ host
static CUdevice g_dev; static int g_total;
static CUdevResource g_grp[64], g_rem; static unsigned g_ng = 64;
struct Ctx { cudaStream_t st; int nsm; };
static std::map<std::pair<int, int>, Ctx> g_ctx;
static Ctx ctx(int g0, int nsm) {  // nsm SMs from groups g0.. ; nsm >= total -> ordinary stream
  auto key = std::make_pair(nsm >= g_total ? 0 : g0, nsm >= g_total ? g_total : nsm);
  auto it = g_ctx.find(key); if (it != g_ctx.end()) return it->second;
  Ctx c{}; c.nsm = key.second;
  if (nsm >= g_total) { CK(cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking)); }
  else {
    int k = nsm / 8; if (g0 + k > (int)g_ng) { fprintf(stderr, "not enough groups for %d SMs from %d\n", nsm, g0); exit(2); }
    CUdevResourceDesc d; CD(cuDevResourceGenerateDesc(&d, g_grp + g0, k));
    CUgreenCtx gc; CD(cuGreenCtxCreate(&gc, d, g_dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream s; CD(cuGreenCtxStreamCreate(&s, gc, CU_STREAM_NON_BLOCKING, 0)); c.st = (cudaStream_t)s;
  }
  g_ctx[key] = c; return c;
}

static char* g_buf; static size_t g_bytes; static unsigned* g_out; static u64* g_lat; static char* g_scr;
static size_t g_off = 0;
static const size_t MB = 1 << 20;
static const char* region_dram(size_t nb) {  // a fresh region (previous ones are >= L2 away)
  if (g_off + nb > g_bytes - 64 * MB) g_off = 0;
  const char* p = g_buf + 64 * MB + g_off; g_off += nb; g_off = (g_off + MB - 1) / MB * MB; return p;
}
static const char* region_l2() { return g_buf; }  // first 16 MB of the buffer
static cudaEvent_t e0, e1;
template <class F> static double time_us(cudaStream_t s, F f) {
  CK(cudaEventRecord(e0, s)); f(); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
  float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms * 1e3;
}
static void flush_l2() { CK(cudaMemset(g_scr, 0x5a, 256 * MB)); CK(cudaDeviceSynchronize()); }
static double g_clk_ghz = 1.98;

static void out(const char* exp, const char* kind, const char* mode, int nsm, const std::string& cfg, size_t bytes, double us,
                double x1 = 0, double x2 = 0) {
  printf("%s,%s,%s,%d,%s,%zu,%.2f,%.1f,%.4g,%.4g\n", exp, kind, mode, nsm, cfg.c_str(), bytes, us, bytes / us / 1e3, x1, x2);
  fflush(stdout);
}

// ---- LDG launcher
struct LdgCfg { int W, U, bps, th; bool hint; size_t pf; };
static std::string name(const LdgCfg& f) {
  char b[96]; snprintf(b, sizeof b, "W%d_U%d_bps%d_th%d%s%s", f.W, f.U, f.bps, f.th, f.hint ? "_h256" : "", f.pf ? ("_pf" + std::to_string(f.pf / MB) + "M").c_str() : "");
  return b;
}
template <int W, int U> static void ldg_l2(const LdgCfg& f, int grid, cudaStream_t s, const char* p, size_t reg, int ps) {
  if (f.hint) { if (f.pf) k_ldg<W, U, true, true><<<grid, f.th, 0, s>>>(p, reg, ps, f.pf, g_out); else k_ldg<W, U, true, false><<<grid, f.th, 0, s>>>(p, reg, ps, 0, g_out); }
  else { if (f.pf) k_ldg<W, U, false, true><<<grid, f.th, 0, s>>>(p, reg, ps, f.pf, g_out); else k_ldg<W, U, false, false><<<grid, f.th, 0, s>>>(p, reg, ps, 0, g_out); }
}
template <int W> static void ldg_u(const LdgCfg& f, int grid, cudaStream_t s, const char* p, size_t reg, int ps) {
  switch (f.U) { case 1: ldg_l2<W, 1>(f, grid, s, p, reg, ps); break; case 2: ldg_l2<W, 2>(f, grid, s, p, reg, ps); break;
                 case 4: ldg_l2<W, 4>(f, grid, s, p, reg, ps); break; default: ldg_l2<W, 8>(f, grid, s, p, reg, ps); }
}
static void ldg_launch(const LdgCfg& f, int nsm, cudaStream_t s, const char* p, size_t reg, int ps) {
  int grid = nsm * f.bps;
  if (f.W == 4) ldg_u<4>(f, grid, s, p, reg, ps); else if (f.W == 8) ldg_u<8>(f, grid, s, p, reg, ps); else ldg_u<16>(f, grid, s, p, reg, ps);
}
// DRAM: warm-up on a small fresh region, then time `nb` fresh bytes. L2: 16 MB region, warm pass, then `passes`.
static double run_ldg(const LdgCfg& f, const Ctx& c, bool l2, size_t nb) {
  if (l2) {
    ldg_launch(f, c.nsm, c.st, region_l2(), 16 * MB, 2); CK(cudaStreamSynchronize(c.st));
    int ps = (int)(nb / (16 * MB));
    return time_us(c.st, [&] { ldg_launch(f, c.nsm, c.st, region_l2(), 16 * MB, ps); });
  }
  ldg_launch(f, c.nsm, c.st, region_dram(16 * MB), 16 * MB, 1); CK(cudaStreamSynchronize(c.st));
  const char* p = region_dram(nb);
  return time_us(c.st, [&] { ldg_launch(f, c.nsm, c.st, p, nb, 1); });
}

// ---- TMA launcher
struct TmaCfg { unsigned chunk; int S, bps; unsigned pfc; };
static size_t tma_smem(const TmaCfg& f) { return ((f.S * 16 + 127) / 128) * 128 + (size_t)f.S * f.chunk; }
static std::string name(const TmaCfg& f) {
  char b[96]; snprintf(b, sizeof b, "c%u_S%d_bps%d_T%zuK%s", f.chunk, f.S, f.bps, (size_t)f.S * f.chunk * f.bps / 1024,
                       f.pfc ? ("_pf" + std::to_string((size_t)f.pfc * f.chunk / MB) + "M").c_str() : "");
  return b;
}
struct TmaRes { double us, lat_ns, loop_ns_per_chunk; };
static TmaRes run_tma(const TmaCfg& f, const Ctx& c, bool l2, size_t nb, unsigned* progress = nullptr) {
  int grid = c.nsm * f.bps; size_t sh = tma_smem(f);
  const char* p; size_t reg;
  if (l2) { p = region_l2(); reg = 16 * MB; k_tma<<<grid, 32, sh, c.st>>>(p, reg, 32 * MB, f.chunk, f.S, 0, nullptr, nullptr); }
  else { reg = nb; const char* w = region_dram(16 * MB); k_tma<<<grid, 32, sh, c.st>>>(w, 16 * MB, 16 * MB, f.chunk, f.S, 0, nullptr, nullptr); p = region_dram(nb); }
  CK(cudaStreamSynchronize(c.st)); CK(cudaGetLastError());
  double us = time_us(c.st, [&] { k_tma<<<grid, 32, sh, c.st>>>(p, reg, nb, f.chunk, f.S, f.pfc, progress, g_lat); });
  std::vector<u64> h((size_t)grid * 4); CK(cudaMemcpy(h.data(), g_lat, h.size() * 8, cudaMemcpyDeviceToHost));
  double ls = 0, ln = 0, lp = 0;
  for (int b = 0; b < grid; ++b) { ls += h[b * 4]; ln += h[b * 4 + 1]; lp += h[b * 4 + 2]; }
  return {us, ln ? ls / ln / g_clk_ghz : 0, ln ? lp / ln / g_clk_ghz : 0};
}

// bytes to move for ~25 ms at the rate Little's law predicts with ~0.6 us latency (clamped), multiple of 16 MB
static size_t est_bytes(double inflight_per_sm, int nsm) {
  double rate = std::min(inflight_per_sm * nsm / 0.6, 4.6e6);  // B/us
  size_t nb = (size_t)(rate * 25000); nb = std::max(nb, 32 * MB); nb = std::min(nb, 512 * MB);
  return nb / (16 * MB) * (16 * MB);
}
static std::vector<int> g_nsms_p1 = {8, 16, 24, 48};
static std::vector<int> g_nsms_curve = {8, 16, 24, 32, 40, 48, 56, 64, 132};

// =============================================================== experiments
static void exp_lat() {
  for (int dram = 0; dram < 2; ++dram) {
    size_t reg = dram ? 1024 * MB : 8 * MB; unsigned n = (unsigned)(reg / 128);
    std::vector<unsigned> perm(n); for (unsigned i = 0; i < n; ++i) perm[i] = i;
    std::mt19937 rng(7 + dram); std::shuffle(perm.begin(), perm.end(), rng);
    unsigned* dp; CK(cudaMalloc(&dp, (size_t)n * 4)); CK(cudaMemcpy(dp, perm.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
    unsigned* b = (unsigned*)(g_buf + 64 * MB);
    k_chase_init<<<1024, 256>>>(b, dp, n); CK(cudaDeviceSynchronize()); CK(cudaFree(dp));
    u64* d; CK(cudaMalloc(&d, 64)); u64 h[3];
    int hops = dram ? 20000 : 50000;
    if (!dram) { k_chase<<<1, 1>>>(b, perm[0] * 32, n, d); CK(cudaDeviceSynchronize()); }  // warm the 8 MB into L2
    else flush_l2();
    k_chase<<<1, 1>>>(b, perm[0] * 32, hops, d); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h, d, 24, cudaMemcpyDeviceToHost)); CK(cudaFree(d));
    double ns = h[0] / (double)hops / g_clk_ghz;
    out("lat", "chase", dram ? "dram1G" : "l2_8M", 1, "hops" + std::to_string(hops), 0, ns * hops / 1e3, ns, h[0] / (double)hops);
  }
}

static void exp_ldg() {
  std::vector<LdgCfg> cf;
  for (int W : {4, 8, 16}) for (int U : {1, 2, 4, 8}) for (auto bt : std::vector<std::pair<int, int>>{{1, 1024}, {2, 1024}, {4, 512}, {8, 256}, {1, 256}})
    cf.push_back({W, U, bt.first, bt.second, false, 0});
  for (int U : {2, 4, 8}) cf.push_back({16, U, 2, 1024, true, 0});
  for (int nsm : g_nsms_p1) {
    Ctx c = ctx(0, nsm);
    for (int l2 = 0; l2 < 2; ++l2)
      for (auto& f : cf) {
        size_t inflight = (size_t)f.bps * f.th * f.U * f.W;
        size_t nb = est_bytes((double)inflight, nsm);
        double us = run_ldg(f, ctx(0, nsm), l2, nb);
        out("ldg", "ldg", l2 ? "l2" : "dram", nsm, name(f), nb, us, (double)inflight, (double)f.bps * f.th * f.U / 32);  // x1=bytes/SM, x2=warp-loads/SM
      }
    (void)c;
  }
}

static void exp_tma() {
  std::vector<TmaCfg> cf; std::set<std::string> seen;
  for (size_t T : {16, 32, 48, 64, 96, 128, 160, 192, 208}) for (unsigned ch : {1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u})
    for (int bps : {1, 2, 4}) {
      size_t per = T * 1024 / bps; if (per % ch) continue; int S = (int)(per / ch); if (S < 1 || S > 208) continue;
      TmaCfg f{ch, S, bps, 0};
      if ((tma_smem(f) + 1024) * bps > 228 * 1024 || tma_smem(f) > 227 * 1024) continue;
      if (seen.insert(name(f)).second) cf.push_back(f);
    }
  for (int nsm : g_nsms_p1) {
    Ctx c = ctx(0, nsm);
    for (int l2 = 0; l2 < 2; ++l2)
      for (auto& f : cf) {
        size_t nb = est_bytes((double)f.S * f.chunk * f.bps, nsm);
        TmaRes r = run_tma(f, c, l2, nb);
        out("tma", "tma", l2 ? "l2" : "dram", nsm, name(f), nb, r.us, r.lat_ns, (double)f.S * f.bps);  // x1=latency ns, x2=ops in flight/SM
      }
  }
}

template <int S> static void lgsts_launch(int grid, int th, int U, cudaStream_t s, const char* p, size_t nb) {
  size_t sh = (size_t)S * th * U * 16;
  CK(cudaFuncSetAttribute(k_lgsts<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh));
  k_lgsts<S><<<grid, th, sh, s>>>(p, nb, U, g_out);
}
static void exp_lgsts() {
  for (int nsm : {8, 24}) {
    Ctx c = ctx(0, nsm);
    for (int S : {2, 4, 8}) for (int U : {1, 2, 4}) for (auto bt : std::vector<std::pair<int, int>>{{1, 1024}, {2, 512}, {2, 1024}, {4, 256}, {4, 512}}) {
      size_t sh = (size_t)S * bt.second * U * 16; if (sh > 227 * 1024 || (sh + 1024) * bt.first > 228 * 1024) continue;
      if (bt.first * bt.second > 2048) continue;
      int grid = nsm * bt.first; size_t nb = 256 * MB;
      auto L = [&](const char* p, size_t n) { if (S == 2) lgsts_launch<2>(grid, bt.second, U, c.st, p, n); else if (S == 4) lgsts_launch<4>(grid, bt.second, U, c.st, p, n); else lgsts_launch<8>(grid, bt.second, U, c.st, p, n); };
      L(region_dram(64 * MB), 64 * MB); CK(cudaStreamSynchronize(c.st)); CK(cudaGetLastError());
      const char* p = region_dram(nb);
      double us = time_us(c.st, [&] { L(p, nb); });
      char nm[64]; snprintf(nm, sizeof nm, "S%d_U%d_bps%d_th%d", S, U, bt.first, bt.second);
      out("lgsts", "lgsts", "dram", nsm, nm, nb, us, (double)sh * bt.first, 0);
    }
  }
}

// does the data end up in L2? read 16 MB on the full GPU after: flush (cold) / a previous read (warm) / prefetch / CE copy
static void exp_pfsmoke() {
  Ctx full = ctx(0, g_total), c8 = ctx(0, 8);
  LdgCfg rd{16, 4, 2, 1024, false, 0};
  const char* R = g_buf;  size_t n = 16 * MB;
  auto rd_us = [&] { return time_us(full.st, [&] { ldg_launch(rd, g_total, full.st, R, n, 1); }); };
  for (int rep = 0; rep < 3; ++rep) {
    flush_l2(); double cold = rd_us(); double warm = rd_us();
    flush_l2(); k_pfonly_bulk<<<8, 32, 0, c8.st>>>(R, n, 16384); CK(cudaStreamSynchronize(c8.st)); double pfb = rd_us();
    flush_l2(); k_pfonly_line<<<16, 256, 0, c8.st>>>(R, n); CK(cudaStreamSynchronize(c8.st)); double pfl = rd_us();
    flush_l2(); CK(cudaMemcpyAsync((void*)R, g_buf + 2048 * MB, n, cudaMemcpyDeviceToDevice, full.st)); CK(cudaStreamSynchronize(full.st)); double ce = rd_us();
    out("pfsmoke", "read16M", "cold", g_total, "rep" + std::to_string(rep), n, cold);
    out("pfsmoke", "read16M", "warm", g_total, "rep" + std::to_string(rep), n, warm);
    out("pfsmoke", "read16M", "after_bulkpf", g_total, "rep" + std::to_string(rep), n, pfb);
    out("pfsmoke", "read16M", "after_linepf", g_total, "rep" + std::to_string(rep), n, pfl);
    out("pfsmoke", "read16M", "after_ce_copy", g_total, "rep" + std::to_string(rep), n, ce);
  }
  // prefetch-only issue rate (kernel time) on 1 GB: if ~= 1 GB / HBM peak the prefetch is back-pressured
  for (int nsm : {8, 16, 24, 48}) {
    Ctx c = ctx(0, nsm);
    for (unsigned ch : {4096u, 16384u, 65536u}) {
      const char* p = region_dram(1024 * MB);
      k_pfonly_bulk<<<nsm, 32, 0, c.st>>>(region_dram(64 * MB), 64 * MB, ch); CK(cudaStreamSynchronize(c.st));
      double us = time_us(c.st, [&] { k_pfonly_bulk<<<nsm * 2, 32, 0, c.st>>>(p, 1024 * MB, ch); });
      out("pfonly", "bulkpf", "dram", nsm, "c" + std::to_string(ch) + "_bps2", 1024 * MB, us);
    }
    const char* p = region_dram(1024 * MB);
    double us = time_us(c.st, [&] { k_pfonly_line<<<nsm * 2, 1024, 0, c.st>>>(p, 1024 * MB); });
    out("pfonly", "linepf", "dram", nsm, "bps2_th1024", 1024 * MB, us);
  }
}

static void exp_ce() {
  int nce; CK(cudaDeviceGetAttribute(&nce, cudaDevAttrAsyncEngineCount, 0));
  fprintf(stderr, "asyncEngineCount %d\n", nce);
  std::vector<cudaStream_t> cs(4); for (auto& s : cs) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  size_t n = 512 * MB;
  for (int ns : {1, 2, 4}) for (int rep = 0; rep < 2; ++rep) {
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0, cs[0]));
    for (int i = 1; i < ns; ++i) CK(cudaStreamWaitEvent(cs[i], e0));
    std::vector<cudaEvent_t> ev(ns);
    for (int i = 0; i < ns; ++i) { CK(cudaEventCreate(&ev[i])); CK(cudaMemcpyAsync(g_buf + 2048 * MB + i * n, g_buf + 64 * MB + i * n, n, cudaMemcpyDeviceToDevice, cs[i])); CK(cudaEventRecord(ev[i], cs[i])); }
    for (int i = 1; i < ns; ++i) CK(cudaStreamWaitEvent(cs[0], ev[i]));
    CK(cudaEventRecord(e1, cs[0])); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    out("ce", "memcpyD2D", "alone", 0, "streams" + std::to_string(ns), n * ns, ms * 1e3, 0, 0);  // gbps = read bytes/s (writes the same again)
    for (auto& e : ev) CK(cudaEventDestroy(e));
  }
  // under a pure-compute spinner that holds every thread slot on every SM (2 x 1024-thread blocks per SM)
  Ctx full = ctx(0, g_total);
  for (int ns : {1, 4}) {
    cudaEvent_t s0, s1, c1; CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1)); CK(cudaEventCreate(&c1));
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(s0, full.st));
    k_spin<<<g_total * 2, 1024, 0, full.st>>>(200000000ull, g_out);  // 200 ms
    CK(cudaEventRecord(s1, full.st));
    // give the spinner time to occupy the SMs before the copy is enqueued
    std::vector<cudaEvent_t> ev(ns);
    struct timespec ts{0, 5000000}; nanosleep(&ts, nullptr);
    CK(cudaEventRecord(e0, cs[0]));
    for (int i = 1; i < ns; ++i) CK(cudaStreamWaitEvent(cs[i], e0));
    for (int i = 0; i < ns; ++i) { CK(cudaEventCreate(&ev[i])); CK(cudaMemcpyAsync(g_buf + 2048 * MB + i * n, g_buf + 64 * MB + i * n, n, cudaMemcpyDeviceToDevice, cs[i])); CK(cudaEventRecord(ev[i], cs[i])); }
    for (int i = 1; i < ns; ++i) CK(cudaStreamWaitEvent(cs[0], ev[i]));
    CK(cudaEventRecord(c1, cs[0]));
    CK(cudaDeviceSynchronize());
    float spin_ms, copy_ms, copy_end_from_spin0, start_from_spin0;
    CK(cudaEventElapsedTime(&spin_ms, s0, s1)); CK(cudaEventElapsedTime(&copy_ms, e0, c1));
    CK(cudaEventElapsedTime(&copy_end_from_spin0, s0, c1)); CK(cudaEventElapsedTime(&start_from_spin0, s0, e0));
    // x1 = copy end - spinner end (ms; negative => the copy finished while every SM was still busy), x2 = copy start offset
    out("ce", "memcpyD2D", "under_spin", g_total, "streams" + std::to_string(ns), n * ns, copy_ms * 1e3, copy_end_from_spin0 - spin_ms, start_from_spin0);
    for (auto& e : ev) CK(cudaEventDestroy(e));
  }
  for (auto& s : cs) CK(cudaStreamDestroy(s));
}

// ---- curves: effective DRAM bandwidth vs SM count for each method
static void exp_curves(double l2only_gb_per_sm) {
  (void)l2only_gb_per_sm;
  size_t NB = 512 * MB;
  std::vector<LdgCfg> base = {{16, 4, 2, 1024, false, 0}, {16, 8, 2, 1024, false, 0}, {16, 4, 4, 512, false, 0}, {16, 2, 2, 1024, false, 0}};
  std::vector<TmaCfg> tbase = {{16384, 6, 2, 0}, {32768, 6, 1, 0}, {16384, 13, 1, 0}, {8192, 13, 2, 0}, {65536, 3, 1, 0}};
  for (int nsm : g_nsms_curve) {
    Ctx c = ctx(0, nsm);
    for (auto f : base) { out("curve", "ldg", "dram", nsm, name(f), NB, run_ldg(f, c, false, NB)); }
    for (auto f : base) { f.hint = true; out("curve", "ldg_h256", "dram", nsm, name(f), NB, run_ldg(f, c, false, NB)); }
    for (size_t pf : {1 * MB, 4 * MB, 16 * MB}) for (auto f : std::vector<LdgCfg>{base[0], base[3]}) {
      f.pf = pf; out("curve", "ldg_pfline", "dram", nsm, name(f), NB, run_ldg(f, c, false, NB));
    }
    for (auto f : tbase) { TmaRes r = run_tma(f, c, false, NB); out("curve", "tma", "dram", nsm, name(f), NB, r.us, r.lat_ns); }
    for (size_t pf : {1 * MB, 4 * MB, 8 * MB, 16 * MB}) for (auto f : std::vector<TmaCfg>{{16384, 6, 2, 0}, {16384, 2, 2, 0}, {32768, 2, 1, 0}, {65536, 1, 1, 0}}) {
      f.pfc = (unsigned)(pf / f.chunk); TmaRes r = run_tma(f, c, false, NB);
      out("curve", "tma_pfbulk", "dram", nsm, name(f), NB, r.us, r.lat_ns);
    }
  }
  // dedicated prefetch SMs (groups after the readers) + TMA readers paced by a completion counter
  unsigned *cnt; CK(cudaMalloc(&cnt, 64));
  for (int kr : {8, 16, 24, 32, 40}) for (int kp : {8, 16}) {
    if ((kr + kp) / 8 > (int)g_ng) continue;
    Ctx r = ctx(0, kr), p = ctx(kr / 8, kp);
    for (size_t lead : {4 * MB, 8 * MB, 16 * MB, 24 * MB}) for (auto f : std::vector<TmaCfg>{{16384, 6, 2, 0}, {16384, 2, 2, 0}}) {
      unsigned pfc = 65536;
      auto once = [&](const char* src) {
        CK(cudaMemsetAsync(cnt, 0, 64, r.st)); CK(cudaEventRecord(e0, r.st)); CK(cudaStreamWaitEvent(p.st, e0));
        k_pfpace<<<kp, 32, 0, p.st>>>(src, NB, pfc, lead, cnt, f.chunk, cnt + 4);
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaEventRecord(a, r.st));
        k_tma<<<kr * f.bps, 32, tma_smem(f), r.st>>>(src, NB, NB, f.chunk, f.S, 0, cnt, nullptr);
        CK(cudaEventRecord(b, r.st)); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); return ms * 1e3;
      };
      once(region_dram(NB));
      double us = once(region_dram(NB));
      char nm[128]; snprintf(nm, sizeof nm, "%s_kp%d_lead%zuM", name(f).c_str(), kp, lead / MB);
      out("curve", "tma_pfdedicated", "dram", kr, nm, NB, us, kr + kp, 0);  // nsm = reader SMs, x1 = total SMs
    }
  }
  // copy-engine staging ring: CE copies slab i into ring slot i%NB (stream mem-ops flags), reader SMs read the ring
  {
    std::vector<CUstream> cs(4); for (auto& s : cs) CD(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    unsigned *ready, *cons, *blk; int maxslab = 4096;
    CK(cudaMalloc(&ready, maxslab * 4)); CK(cudaMalloc(&cons, 64)); CK(cudaMalloc(&blk, maxslab * 4));
    char* ring = g_buf;  // first 48 MB
    for (int kr : {8, 16, 24, 32, 48}) {
      Ctx r = ctx(0, kr);
      for (auto rs : std::vector<std::pair<int, size_t>>{{3, 4 * MB}, {3, 8 * MB}, {4, 4 * MB}, {2, 12 * MB}}) for (int ncs : {1, 2, 4}) {
        int NBr = rs.first; size_t SL = rs.second; int nslab = (int)(NB / SL);
        auto once = [&](const char* src) {
          CK(cudaMemset(ready, 0, maxslab * 4)); CK(cudaMemset(cons, 0, 64)); CK(cudaMemset(blk, 0, maxslab * 4)); CK(cudaDeviceSynchronize());
          cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
          CK(cudaEventRecord(a, r.st));
          k_ce_reader<<<kr * 2, 1024, 0, r.st>>>(ring, NBr, SL, nslab, ready, cons, blk, g_out);
          CK(cudaEventRecord(b, r.st));
          for (int i = 0; i < nslab; ++i) {
            CUstream s = cs[i % ncs];
            if (i >= NBr) CD(cuStreamWaitValue32(s, (CUdeviceptr)cons, (cuuint32_t)(i - NBr + 1), CU_STREAM_WAIT_VALUE_GEQ));
            CD(cuMemcpyDtoDAsync((CUdeviceptr)(ring + (size_t)(i % NBr) * SL), (CUdeviceptr)(src + (size_t)i * SL), SL, s));
            CD(cuStreamWriteValue32(s, (CUdeviceptr)(ready + i), 1, CU_STREAM_WRITE_VALUE_DEFAULT));
          }
          CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
          float ms; CK(cudaEventElapsedTime(&ms, a, b)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); return ms * 1e3;
        };
        once(region_dram(NB));
        double us = once(region_dram(NB));
        char nm[96]; snprintf(nm, sizeof nm, "ring%dx%zuM_ce%d", NBr, SL / MB, ncs);
        out("curve", "ce_ring", "dram", kr, nm, NB, us);
      }
    }
    for (auto& s : cs) CD(cuStreamDestroy(s));
  }
}


// ================================================================ job-2 additions (modes reps / tpc / ceb)
// Dynamic-tile reader that runs only on SMs selected by `sel` (0 all, 1 even smid, 2 odd smid): with 2 SMs per TPC
// (smid 2k, 2k+1 -- assumed sibling pair) "even" leaves one SM per TPC idle -> per-SM vs per-TPC cap.
// Tiles of blockDim*4*16 bytes are claimed from a global counter; bytes per smid are accumulated in persm[].
__global__ void k_ldg_dyn(const char* g, size_t region, size_t total, int sel, unsigned* next, unsigned long long* persm, unsigned* out) {
  unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  if ((sel == 1 && (id & 1)) || (sel == 2 && !(id & 1))) return;
  __shared__ unsigned t;
  size_t tile = (size_t)blockDim.x * 64, nt = total / tile, nreg = region / tile;
  unsigned acc = 0; unsigned long long mine = 0;
  while (true) {
    __syncthreads();
    if (threadIdx.x == 0) t = atomicAdd(next, 1u);
    __syncthreads();
    if (t >= nt) break;
    const uint4* p = (const uint4*)(g + (size_t)(t % nreg) * tile);
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = __ldcg(p + u * blockDim.x + threadIdx.x);
#pragma unroll
    for (int u = 0; u < 4; ++u) acc ^= fold(v[u]);
    mine += tile;
  }
  if (threadIdx.x == 0 && mine) atomicAdd(&persm[id], mine);
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}

static void exp_tpc() {
  unsigned* nx; unsigned long long* persm; CK(cudaMalloc(&nx, 64)); CK(cudaMalloc(&persm, 256 * 8));
  struct A { int nsm, sel; };
  for (int l2 = 0; l2 < 2; ++l2)
    for (A a : std::vector<A>{{8, 0}, {16, 1}, {16, 2}, {16, 0}, {32, 1}, {32, 0}, {48, 1}, {48, 0}}) for (int rep = 0; rep < 3; ++rep) {
      Ctx c = ctx(0, a.nsm); size_t nb = l2 ? 2048 * MB : 2048 * MB;
      const char* p = l2 ? region_l2() : region_dram(nb); size_t reg = l2 ? 16 * MB : nb;
      auto L = [&] { k_ldg_dyn<<<a.nsm * 2, 1024, 0, c.st>>>(p, reg, nb, a.sel, nx, persm, g_out); };
      CK(cudaMemset(nx, 0, 64)); if (l2) { L(); CK(cudaStreamSynchronize(c.st)); }
      CK(cudaMemset(nx, 0, 64)); CK(cudaMemset(persm, 0, 256 * 8)); CK(cudaDeviceSynchronize());
      if (!l2) p = region_dram(nb);
      double us = time_us(c.st, L);
      std::vector<unsigned long long> h(256); CK(cudaMemcpy(h.data(), persm, 256 * 8, cudaMemcpyDeviceToHost));
      int act = 0; unsigned long long tot = 0, mx = 0, mn = ~0ull;
      for (auto v : h) if (v) { ++act; tot += v; mx = std::max(mx, v); mn = std::min(mn, v); }
      char nm[64]; snprintf(nm, sizeof nm, "sel%s_rep%d", a.sel == 0 ? "all" : a.sel == 1 ? "even" : "odd", rep);
      out("tpc", "ldg_dyn", l2 ? "l2" : "dram", a.nsm, nm, (size_t)tot, us, act, act ? (double)mx / mn : 0);  // x1 = active SMs, x2 = max/min bytes per SM
    }
}

// best configs at 4 GB x 3 (plain) and 2 GB x 3 (variants)
static void exp_reps() {
  size_t NB4 = 4096 * MB, NB2 = 2048 * MB;
  std::vector<LdgCfg> lb = {{16, 4, 2, 1024, false, 0}, {16, 4, 4, 512, false, 0}};
  std::vector<TmaCfg> tb = {{16384, 6, 2, 0}, {32768, 6, 1, 0}, {65536, 3, 1, 0}};
  unsigned* cnt; CK(cudaMalloc(&cnt, 64));
  for (int nsm : g_nsms_curve) {
    Ctx c = ctx(0, nsm);
    for (int rep = 0; rep < 3; ++rep) {
      for (auto f : lb) out("reps", "ldg", "dram", nsm, name(f) + "_r" + std::to_string(rep), NB4, run_ldg(f, c, false, NB4));
      for (auto f : tb) { TmaRes r = run_tma(f, c, false, NB4); out("reps", "tma", "dram", nsm, name(f) + "_r" + std::to_string(rep), NB4, r.us); }
      { LdgCfg f = lb[0]; f.hint = true; out("reps", "ldg_h256", "dram", nsm, name(f) + "_r" + std::to_string(rep), NB2, run_ldg(f, c, false, NB2)); }
      { LdgCfg f = lb[0]; f.pf = (nsm >= 32 ? 4 : 16) * MB; out("reps", "ldg_pfline", "dram", nsm, name(f) + "_r" + std::to_string(rep), NB2, run_ldg(f, c, false, NB2)); }
      { TmaCfg f{16384, 6, 2, 0}; f.pfc = (unsigned)((nsm >= 32 ? 4 : 16) * MB / f.chunk); TmaRes r = run_tma(f, c, false, NB2);
        out("reps", "tma_pfbulk", "dram", nsm, name(f) + "_r" + std::to_string(rep), NB2, r.us); }
      // dedicated prefetchers: 8 SMs from the groups after the readers; reader = best plain TMA config
      if (nsm < g_total && nsm / 8 + 1 <= (int)g_ng) {
        Ctx p = ctx(nsm / 8, 8); TmaCfg f{16384, 6, 2, 0}; size_t lead = 8 * MB;
        const char* src = region_dram(NB2);
        CK(cudaMemsetAsync(cnt, 0, 64, c.st)); CK(cudaEventRecord(e0, c.st)); CK(cudaStreamWaitEvent(p.st, e0));
        k_pfpace<<<8, 32, 0, p.st>>>(src, NB2, 65536, lead, cnt, f.chunk, cnt + 4);
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaEventRecord(a, c.st));
        k_tma<<<nsm * f.bps, 32, tma_smem(f), c.st>>>(src, NB2, NB2, f.chunk, f.S, 0, cnt, nullptr);
        CK(cudaEventRecord(b, c.st)); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        out("reps", "tma_pfdedicated", "dram", nsm, name(f) + "_kp8_lead8M_r" + std::to_string(rep), NB2, ms * 1e3, nsm + 8, 0);
      }
    }
  }
}

// copy engine via cudaMemcpyBatchAsync + cudaMemcpyFlagPreferOverlapWithCompute: alone and under the spinner
static void exp_ceb() {
  cudaStream_t cs; CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
  Ctx full = ctx(0, g_total); size_t n = 512 * MB;
  for (int flag : {0, 1}) for (int cnt : {1, 4}) for (int spin = 0; spin < 2; ++spin) {
    std::vector<void*> dst(cnt), src(cnt); std::vector<size_t> sz(cnt, n / cnt);
    for (int i = 0; i < cnt; ++i) { dst[i] = g_buf + 2048 * MB + i * (n / cnt); src[i] = g_buf + 64 * MB + i * (n / cnt); }
    cudaMemcpyAttributes at{}; at.srcAccessOrder = cudaMemcpySrcAccessOrderStream; at.flags = flag ? cudaMemcpyFlagPreferOverlapWithCompute : 0;
    size_t idx = 0;
    cudaEvent_t s0, s1, c0, c1; CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1)); CK(cudaEventCreate(&c0)); CK(cudaEventCreate(&c1));
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(s0, full.st));
    if (spin) { k_spin<<<g_total * 2, 1024, 0, full.st>>>(200000000ull, g_out); struct timespec ts{0, 5000000}; nanosleep(&ts, nullptr); }
    CK(cudaEventRecord(s1, full.st));
    CK(cudaEventRecord(c0, cs));
    cudaError_t e = cudaMemcpyBatchAsync(dst.data(), src.data(), sz.data(), cnt, &at, &idx, 1, cs);
    CK(cudaEventRecord(c1, cs)); CK(cudaDeviceSynchronize());
    if (e != cudaSuccess) { fprintf(stderr, "cudaMemcpyBatchAsync flag=%d cnt=%d: %s\n", flag, cnt, cudaGetErrorString(e)); continue; }
    float copy_ms, spin_ms, end_from_s0; CK(cudaEventElapsedTime(&copy_ms, c0, c1)); CK(cudaEventElapsedTime(&spin_ms, s0, s1));
    CK(cudaEventElapsedTime(&end_from_s0, s0, c1));
    char nm[64]; snprintf(nm, sizeof nm, "flag%d_cnt%d", flag, cnt);
    // x1 = copy end - spinner end (ms; negative => finished while all SMs were busy)
    out("ceb", "memcpyBatch", spin ? "under_spin" : "alone", g_total, nm, n, copy_ms * 1e3, spin ? end_from_s0 - spin_ms : 0, 0);
  }
}

// ---- job 3: one-SM-per-TPC arm with a static stripe (no per-tile sync). Blocks on excluded SMs exit; the others take a
// rank from a counter and stream rank, rank+cnt, ... exactly like k_ldg (W16, U=4); persm[] counts bytes per smid.
__global__ void k_ldg_sel(const char* g, size_t region, int passes, int sel, int cnt, unsigned* rk, unsigned long long* persm, unsigned* out) {
  unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  if ((sel == 1 && (id & 1)) || (sel == 2 && !(id & 1))) return;
  __shared__ unsigned r;
  if (threadIdx.x == 0) r = atomicAdd(rk, 1u);
  __syncthreads();
  if ((int)r >= cnt) return;
  const uint4* p = (const uint4*)g; size_t n = region / 16;
  size_t nth = (size_t)cnt * blockDim.x, tid = (size_t)r * blockDim.x + threadIdx.x, stride = nth * 4;
  unsigned acc = 0; unsigned long long mine = 0;
  for (int ps = 0; ps < passes; ++ps)
    for (size_t i = tid; i < n; i += stride) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) { size_t j = i + u * nth; v[u] = j < n ? __ldcg(p + j) : make_uint4(0, 0, 0, 0); }
#pragma unroll
      for (int u = 0; u < 4; ++u) acc ^= fold(v[u]);
    }
  // bytes this thread read, computed after the loop (no per-load bookkeeping in the hot loop)
  for (size_t i = tid; i < n; i += nth) mine += 16;
  mine *= passes;
  for (int o = 16; o; o >>= 1) mine += __shfl_down_sync(0xffffffffu, mine, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(&persm[id], mine);
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}
static void exp_tpc2() {
  unsigned* rk; unsigned long long* persm; CK(cudaMalloc(&rk, 64)); CK(cudaMalloc(&persm, 256 * 8));
  struct A { int nsm, sel; };
  for (int l2 = 0; l2 < 2; ++l2)
    for (A a : std::vector<A>{{8, 0}, {16, 1}, {16, 2}, {16, 0}, {24, 1}, {32, 1}, {32, 0}, {48, 1}, {48, 0}}) for (int rep = 0; rep < 3; ++rep) {
      Ctx c = ctx(0, a.nsm); size_t nb = 2048 * MB;
      int cnt = (a.sel ? a.nsm / 2 : a.nsm) * 2;  // 2 x 1024-thread blocks per active SM
      const char* p = l2 ? region_l2() : region_dram(nb); size_t reg = l2 ? 16 * MB : nb; int ps = l2 ? (int)(nb / reg) : 1;
      auto L = [&] { k_ldg_sel<<<a.nsm * 2, 1024, 0, c.st>>>(p, reg, ps, a.sel, cnt, rk, persm, g_out); };
      CK(cudaMemset(rk, 0, 64)); L(); CK(cudaStreamSynchronize(c.st)); CK(cudaGetLastError());
      CK(cudaMemset(rk, 0, 64)); CK(cudaMemset(persm, 0, 256 * 8)); CK(cudaDeviceSynchronize());
      if (!l2) p = region_dram(nb);
      double us = time_us(c.st, L);
      std::vector<unsigned long long> h(256); CK(cudaMemcpy(h.data(), persm, 256 * 8, cudaMemcpyDeviceToHost));
      int act = 0; unsigned long long tot = 0, mx = 0, mn = ~0ull;
      for (auto v : h) if (v) { ++act; tot += v; mx = std::max(mx, v); mn = std::min(mn, v); }
      char nm[64]; snprintf(nm, sizeof nm, "sel%s_rep%d", a.sel == 0 ? "all" : a.sel == 1 ? "even" : "odd", rep);
      out("tpc", "ldg_sel", l2 ? "l2" : "dram", a.nsm, nm, (size_t)tot, us, act, act ? (double)mx / mn : 0);
    }
}

int main(int argc, char** argv) {
  std::string what = argc > 1 ? argv[1] : "all";
  CK(cudaFree(0)); CD(cuCtxGetDevice(&g_dev));
  CK(cudaDeviceGetAttribute(&g_total, cudaDevAttrMultiProcessorCount, 0));
  CUdevResource all; CD(cuDeviceGetDevResource(g_dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  CD(cuDevSmResourceSplitByCount(g_grp, &g_ng, &all, &g_rem, 0, 8));
  g_bytes = (size_t)6 << 30; CK(cudaMalloc(&g_buf, g_bytes)); CK(cudaMemset(g_buf, 1, g_bytes));
  CK(cudaMalloc(&g_scr, 256 * MB)); CK(cudaMalloc(&g_out, 1 << 20)); CK(cudaMalloc(&g_lat, 8 * 4096 * 4));
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  int smem_max; CK(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  CK(cudaFuncSetAttribute(k_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max));
  { u64* d; CK(cudaMalloc(&d, 16)); u64 h[2]; k_clk<<<1, 1>>>(d, 20000000); CK(cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost)); g_clk_ghz = h[0] / (double)h[1]; CK(cudaFree(d)); }
  fprintf(stderr, "device SMs %d, %u groups of %d, remainder %d SMs, smem optin %d, SM clock %.3f GHz\n", g_total, g_ng, g_grp[0].sm.smCount, g_rem.sm.smCount, smem_max, g_clk_ghz);
  printf("exp,kind,mode,nsm,cfg,bytes,us,gbps,x1,x2\n");
  if (what == "one") {  // ./x3bw one ldg <nsm> <dram|l2> W U bps th hint pfMB | tma <nsm> <dram|l2> chunk S bps pfMB | pf <nsm> chunk
    std::string k = argv[2]; int nsm = atoi(argv[3]); Ctx c = ctx(0, nsm);
    if (k == "ldg") {
      bool l2 = std::string(argv[4]) == "l2";
      LdgCfg f{atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), atoi(argv[8]), atoi(argv[9]) != 0, (size_t)atoi(argv[10]) * MB};
      double us = run_ldg(f, c, l2, 512 * MB); out("one", "ldg", argv[4], nsm, name(f), 512 * MB, us);
    } else if (k == "tma") {
      bool l2 = std::string(argv[4]) == "l2";
      TmaCfg f{(unsigned)atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), 0}; f.pfc = (unsigned)((size_t)atoi(argv[8]) * MB / f.chunk);
      TmaRes r = run_tma(f, c, l2, 512 * MB); out("one", "tma", argv[4], nsm, name(f), 512 * MB, r.us, r.lat_ns);
    } else {
      unsigned ch = (unsigned)atoi(argv[4]); const char* p = region_dram(1024 * MB);
      k_pfonly_bulk<<<nsm, 32, 0, c.st>>>(region_dram(64 * MB), 64 * MB, ch); CK(cudaStreamSynchronize(c.st));
      double us = time_us(c.st, [&] { k_pfonly_bulk<<<nsm * 2, 32, 0, c.st>>>(p, 1024 * MB, ch); });
      out("one", "bulkpf", "dram", nsm, "c" + std::to_string(ch), 1024 * MB, us);
    }
    return 0;
  }
  if (what == "all" || what == "smid") {
    unsigned* d; CK(cudaMalloc(&d, 4 * 1056));
    for (int nsm : g_nsms_curve) {
      Ctx c = ctx(0, nsm); int nb = nsm * 8;
      k_smid<<<nb, 32, 0, c.st>>>(d); CK(cudaStreamSynchronize(c.st));
      std::vector<unsigned> h(nb); CK(cudaMemcpy(h.data(), d, nb * 4, cudaMemcpyDeviceToHost));
      std::set<unsigned> s(h.begin(), h.end()); std::string ids;
      for (unsigned x : s) ids += std::to_string(x) + " ";
      fprintf(stderr, "smids nsm=%d (%zu distinct): %s\n", nsm, s.size(), ids.c_str());
    }
    for (int g = 0; g < (int)g_ng; ++g) {  // per group (for the dedicated-prefetch pairs)
      Ctx c = ctx(g, 8); k_smid<<<64, 32, 0, c.st>>>(d); CK(cudaStreamSynchronize(c.st));
      std::vector<unsigned> h(64); CK(cudaMemcpy(h.data(), d, 256, cudaMemcpyDeviceToHost));
      std::set<unsigned> s(h.begin(), h.end()); std::string ids; for (unsigned x : s) ids += std::to_string(x) + " ";
      fprintf(stderr, "smids group %d: %s\n", g, ids.c_str());
    }
    CK(cudaFree(d));
  }
  if (what == "all" || what == "lat") exp_lat();
  if (what == "all" || what == "pfsmoke") exp_pfsmoke();
  if (what == "all" || what == "ce") exp_ce();
  if (what == "all" || what == "ldg") exp_ldg();
  if (what == "all" || what == "tma") exp_tma();
  if (what == "all" || what == "lgsts") exp_lgsts();
  if (what == "all" || what == "curves") exp_curves(0);
  if (what == "job2" || what == "ceb") exp_ceb();
  if (what == "job2" || what == "tpc") exp_tpc();
  if (what == "job2" || what == "reps") exp_reps();
  if (what == "tpc2") exp_tpc2();
  return 0;
}
