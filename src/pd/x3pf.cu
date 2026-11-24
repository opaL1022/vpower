// x3pf.cu -- X3 (cont. 10) item 1: can L2 prefetch let SMs with a SMALL landing window (decode attention: ~64 KB per
// SM in flight) read at the per-SM cap (~158 GB/s) from HBM?  Readers read from L2 what someone prefetched ahead.
// One kernel on a green context of NSM SMs (8-SM groups 0..NSM/8-1). Role of each CTA from its %smid (host table):
//   reader   : thread 0 streams its own contiguous segment (seg bytes) with TMA bulk copies of `chunk` bytes into an
//              S-stage smem ring (minimal consumer: waits on the mbarrier, re-issues) -> window = S*chunk per CTA;
//              publishes done[id] = chunks completed.
//   prefetch : (dedicated SMs, mode 3) threads t handle readers r = p + k*t; keep pf position <= (done[r]+L)*chunk,
//              issuing cp.async.bulk.prefetch.L2 of P bytes.
// Prefetch modes: 0 none | 1 self (reader thread issues pf right after each TMA issue, up to L chunks ahead)
//                 2 producer warp in the reader CTA (warp 1 lane 0, paced by the reader's smem progress)
//                 3 dedicated prefetch SMs (k of the NSM SMs; NSM-k SMs read).
// Interference (optional): a streaming LDG kernel on another green context (groups after the readers, ISM SMs),
// running until the measured kernel finishes (stop flag), its bytes counted -> fraction of HBM it took.
// Output CSV: exp,mode,nsm,k,readers,chunk,S,bps,L,P,intf_sm,bytes,us,eff_gbps,pct_hbm,reader_sm_gbps,pct_of_158,intf_gbps
// Build: nvcc -O3 -arch=sm_90a -std=c++17 x3pf.cu -lcuda -o x3pf
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <random>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define CD(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(e_, &s_); fprintf(stderr, "CU %s at %d: %s\n", #x, __LINE__, s_); exit(1); } } while (0)
typedef unsigned long long u64;
static const size_t MB = 1 << 20;
static const double HBM = 4591.0, CAP = 158.0;   // GB/s: measured whole-GPU TMA peak (X1/X3), per-SM read cap (X3)

__device__ __forceinline__ unsigned s32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bulk_pf(const void* g, unsigned n) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(g), "r"(n) : "memory"); }
__device__ __forceinline__ size_t mn(size_t a, size_t b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned smid() { unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id)); return id; }

// role[smid]: -1 not in partition, 0 reader SM, p+1 prefetch SM p.  ctr: [0] reader id counter, [1] readers that ran,
// [2] prefetch CTAs that ran, [4 + smid] per-SM claim counter.  done[R].
__global__ void k_pf(const char* g, size_t seg, unsigned chunk, int S, int R, const int* role, int k, int L, unsigned P,
                     int mode, unsigned* ctr, unsigned* done, int il) {
  // il = 0: reader id owns the contiguous bytes [id*seg, (id+1)*seg); il = 1: its chunk c is global chunk c*R + id
  // (all readers walk one region side by side, like X3 x3bw k_tma). pa(id, pos) = address of byte pos of reader id.
  auto pa = [&](int rid, size_t pos) -> const char* {
    return il ? g + (((pos / chunk) * (size_t)R + rid) * chunk + pos % chunk) : g + (size_t)rid * seg + pos;
  };
  auto pfn = [&](size_t pos) -> unsigned {   // prefetch piece: P bytes, not past the segment, not across a chunk if il
    size_t n = mn(P, seg - pos); if (il) n = mn(n, chunk - pos % chunk); return (unsigned)n;
  };
  extern __shared__ __align__(128) unsigned char sm[];
  __shared__ int s_role, s_id; __shared__ volatile unsigned s_done;
  const unsigned me = smid();
  if (threadIdx.x == 0) {
    int r = role[me]; s_role = r; s_id = -1; s_done = 0;
    if (r == 0) { int id = (int)atomicAdd(&ctr[0], 1u); if (id < R) { s_id = id; atomicAdd(&ctr[1], 1u); } }
    else if (r > 0) { if (atomicAdd(&ctr[4 + me], 1u) == 0) { s_id = r - 1; atomicAdd(&ctr[2], 1u); } }  // one prefetcher CTA per SM
  }
  __syncthreads();
  const int id = s_id;
  if (id < 0) return;
  const unsigned nch = (unsigned)(seg / chunk);
  if (s_role > 0) {  // ---------------- dedicated prefetcher p = id
    // readers r = id + k*j; thread t owns j = t, t + blockDim, ... (up to 8). Prefetch range per reader: the L chunks
    // right after its in-flight window, i.e. [(done+S)*chunk, (done+S+L)*chunk) -- never what it already requested.
    const int nmine = (R - id + k - 1) / k;
    size_t pos[8]; int rr[8]; int nq = 0;
    for (int j = threadIdx.x; j < nmine && nq < 8; j += blockDim.x) { rr[nq] = id + k * j; pos[nq] = (size_t)S * chunk; ++nq; }
    int left = nq;
    while (left > 0) {
      bool prog = false; left = 0;
      for (int q = 0; q < nq; ++q) {
        if (pos[q] >= seg) continue;
        ++left;
        const unsigned d = *(volatile const unsigned*)&done[rr[q]];
        const size_t target = mn(seg, ((size_t)d + S + L) * chunk);
        while (pos[q] < target) { unsigned n = pfn(pos[q]); bulk_pf(pa(rr[q], pos[q]), n); pos[q] += n; prog = true; }
      }
      if (!prog) __nanosleep(64);
    }
    return;
  }
  // ---------------- reader id
  u64* bars = (u64*)sm; unsigned char* buf = sm + 1024;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(s32(&bars[s])));
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (mode == 2 && threadIdx.x == 32) {   // producer-warp prefetcher, paced by s_done
    size_t pos = (size_t)S * chunk;
    while (pos < seg) {
      const size_t target = mn(seg, ((size_t)s_done + S + L) * chunk);
      bool prog = false;
      while (pos < target) { unsigned n = pfn(pos); bulk_pf(pa(id, pos), n); pos += n; prog = true; }
      if (!prog) __nanosleep(32);
    }
    return;
  }
  if (threadIdx.x != 0) return;
  size_t pfpos = 0;
  auto issue = [&](unsigned c) {
    const int s = c % S; const unsigned b = s32(&bars[s]);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(chunk) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(s32(buf + (size_t)s * chunk)), "l"(pa(id, (size_t)c * chunk)), "r"(chunk), "r"(b) : "memory");
    if (mode == 1) {
      const size_t target = mn(seg, ((size_t)c + 1 + L) * chunk);
      if (pfpos < ((size_t)c + 1) * chunk) pfpos = ((size_t)c + 1) * chunk;   // never prefetch what is already requested
      while (pfpos < target) { unsigned n = pfn(pfpos); bulk_pf(pa(id, pfpos), n); pfpos += n; }
    }
  };
  for (unsigned c = 0; c < (unsigned)S && c < nch; ++c) issue(c);
  for (unsigned c = 0; c < nch; ++c) {
    const int s = c % S; const unsigned ph = (c / S) & 1, b = s32(&bars[s]);
    unsigned ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    s_done = c + 1;
    if (mode == 3) *(volatile unsigned*)&done[id] = c + 1;
    if (c + S < nch) issue(c + S);
  }
}

// ---------------------------------------------------------------- issuer microbench (which unit caps ~3.5 M ops/s/CTA)
// One CTA per SM, blockDim = W warps; lanes < T of every warp are issuers -> NS = W*T independent TMA bulk streams per
// CTA, each reading its own contiguous segment with an S-stage ring of `chunk` bytes. shared = 1: all streams of the CTA
// use ONE mbarrier per stage index (count NS, lock-step); shared = 0: every stream has its own S mbarriers.
__global__ void k_iss(const char* g, size_t seg, unsigned chunk, int S, int T, int shared, unsigned* ctr) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NS = (blockDim.x >> 5) * T;
  u64* bars = (u64*)sm; const int nb = shared ? S : NS * S;
  unsigned char* buf = sm + ((nb * 8 + 127) / 128) * 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < nb; ++i) asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(s32(&bars[i])), "r"(shared ? NS : 1));
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (lane >= T) return;
  const int j = warp * T + lane;
  const char* base = g + ((size_t)blockIdx.x * NS + j) * seg;
  const unsigned nch = (unsigned)(seg / chunk);
  auto bar = [&](int st) { return s32(&bars[shared ? st : j * S + st]); };
  auto issue = [&](unsigned c) {
    const int st = c % S; const unsigned b = bar(st);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(chunk) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(s32(buf + ((size_t)j * S + st) * chunk)), "l"(base + (size_t)c * chunk), "r"(chunk), "r"(b) : "memory");
  };
  for (unsigned c = 0; c < (unsigned)S && c < nch; ++c) issue(c);
  for (unsigned c = 0; c < nch; ++c) {
    const unsigned b = bar(c % S), ph = (c / S) & 1; unsigned ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    if (c + S < nch) issue(c + S);
  }
  atomicAdd(ctr, 1u);
}
// LDGSTS control: every thread issues cp.async.cg 16 B, S groups in flight per thread; warp w of the CTA reads 512 B
// contiguous per step (coalesced) from the CTA's own segment.
template <int S>
__global__ void k_lgsts(const char* g, size_t seg, unsigned* ctr) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int W = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const char* base = g + (size_t)blockIdx.x * seg;
  const size_t steps = seg / ((size_t)W * 512);
  unsigned char* mybuf = sm + (size_t)threadIdx.x * S * 16;
  for (size_t k = 0; k < steps; ++k) {
    const char* src = base + (k * W + warp) * 512 + lane * 16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s32(mybuf + (k % S) * 16)), "l"(src) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group %0;" :: "n"(S - 1) : "memory");   // keep S groups in flight per thread
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  if (threadIdx.x == 0) atomicAdd(ctr, 1u);
}

// ---------------------------------------------------------------- MoE weight read-order microbench (decode up / down)
// Streams read a host-built list of chunks: 1-D bulk copies of `chunk` bytes at ofs[c] (layout / order variants are
// encoded in the list) or, if tiled, 2-D TMA boxes (128 B x BOXR rows) at coords xy[c] of a [rows, K] FP8 map.
// NS = W issuer warps per CTA (lane 0 of each), one CTA per SM; chunk list split into NS*grid contiguous ranges.
__global__ void k_chunks(const char* g, const unsigned long long* ofs, const int2* xy, const __grid_constant__ CUtensorMap map,
                         int nchunk, unsigned chunk, int S, int tiled, unsigned* ctr) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NS = blockDim.x >> 5;
  u64* bars = (u64*)sm; unsigned char* buf = sm + 1024;
  if (threadIdx.x == 0) { for (int i = 0; i < NS * S; ++i) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(s32(&bars[i]))); asm volatile("fence.proxy.async.shared::cta;"); }
  __syncthreads();
  if (lane) return;
  const long long sid = (long long)blockIdx.x * NS + warp, nst = (long long)gridDim.x * NS;
  const int c0 = (int)(nchunk * sid / nst), c1 = (int)(nchunk * (sid + 1) / nst), n = c1 - c0;
  auto issue = [&](int i) {
    const int st = i % S; const unsigned b = s32(&bars[warp * S + st]); unsigned char* dst = buf + ((size_t)warp * S + st) * chunk;
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(chunk) : "memory");
    if (tiled) {
      const int2 c = xy[c0 + i];
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   :: "r"(s32(dst)), "l"(&map), "r"(c.x), "r"(c.y), "r"(b) : "memory");
    } else {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(s32(dst)), "l"(g + ofs[c0 + i]), "r"(chunk), "r"(b) : "memory");
    }
  };
  for (int i = 0; i < S && i < n; ++i) issue(i);
  for (int i = 0; i < n; ++i) {
    const unsigned b = s32(&bars[warp * S + i % S]), ph = (i / S) & 1; unsigned ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    if (i + S < n) issue(i + S);
  }
  atomicAdd(ctr, 1u);
}

// ---------------------------------------------------------------- PDL chain microbench: up-sized read then down-sized read
// Each stream (lane 0 of a warp) reads a contiguous byte range [lo, hi) of its kernel's region in `chunk` 1-D bulk
// copies through an S-stage ring. trig: griddepcontrol.launch_dependents at kernel start (lets the next kernel's CTAs
// launch as soon as SM resources allow). wmode: 0 no wait, 1 griddepcontrol.wait before any read, 2 issue the first
// S weight chunks, then griddepcontrol.wait, then continue (weights do not depend on the previous kernel; only the
// activations would). act: bytes of a small "activation" read done after the wait (1-D bulk into the ring slot 0).
__global__ void k_pdl(const char* g, size_t bytes, unsigned chunk, int S, int trig, int wmode, const char* act, unsigned actb, unsigned* ctr) {
  extern __shared__ __align__(1024) unsigned char sm[];
  if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, NS = blockDim.x >> 5;
  u64* bars = (u64*)sm; unsigned char* buf = sm + 1024;
  if (threadIdx.x == 0) { for (int i = 0; i < NS * (S + 1); ++i) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(s32(&bars[i]))); asm volatile("fence.proxy.async.shared::cta;"); }
  __syncthreads();
  if (wmode == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (lane) return;
  const long long sid = (long long)blockIdx.x * NS + warp, nst = (long long)gridDim.x * NS;
  const size_t nch = bytes / chunk;
  const size_t c0 = nch * sid / nst, c1 = nch * (sid + 1) / nst; const int n = (int)(c1 - c0);
  auto issue = [&](int i) {
    const int st = i % S; const unsigned b = s32(&bars[warp * (S + 1) + st]);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(chunk) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(s32(buf + ((size_t)warp * S + st) * chunk)), "l"(g + (c0 + i) * chunk), "r"(chunk), "r"(b) : "memory");
  };
  for (int i = 0; i < S && i < n; ++i) issue(i);
  if (wmode == 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (actb) {   // activation read after the dependency is satisfied
    const unsigned b = s32(&bars[warp * (S + 1) + S]);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(actb) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(s32(buf + ((size_t)NS * S) * chunk + warp * actb)), "l"(act), "r"(actb), "r"(b) : "memory");
    unsigned ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b), "r"(0u) : "memory");
  }
  for (int i = 0; i < n; ++i) {
    const unsigned b = s32(&bars[warp * (S + 1) + i % S]), ph = (i / S) & 1; unsigned ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    if (i + S < n) issue(i + S);
  }
  atomicAdd(ctr, 1u);
}

// interference: grid-stride 16-B loads over `region` until *stop, adds bytes to *bytes; times with globaltimer
__global__ void k_intf(const int4* g, size_t n16, const volatile unsigned* stop, u64* bytes, u64* tspan) {
  u64 t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, step = (size_t)gridDim.x * blockDim.x, cnt = 0;
  int4 acc = make_int4(0, 0, 0, 0);
  while (!*stop) {
#pragma unroll 4
    for (int u = 0; u < 64; ++u) { int4 v = __ldcs(g + i); acc.x ^= v.x; acc.y ^= v.w; i += step; if (i >= n16) i -= n16; ++cnt; }
  }
  atomicAdd(bytes, (u64)cnt * 16);
  if (acc.x == 0x7fffffff) atomicAdd(bytes, 1ull);
  u64 t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (threadIdx.x == 0) { atomicMin(&tspan[0], t0); atomicMax(&tspan[1], t1); }
}
__global__ void k_smid(int* out) { if (threadIdx.x == 0) out[blockIdx.x] = (int)smid(); asm volatile("nanosleep.u32 200000;"); }

// ================================================================ host
static CUdevice g_dev; static int g_total; static CUdevResource g_grp[64], g_rem; static unsigned g_ng = 64;
static cudaStream_t gc_stream(int g0, int ngroups) {
  CUdevResourceDesc d; CD(cuDevResourceGenerateDesc(&d, g_grp + g0, ngroups));
  CUgreenCtx gc; CD(cuGreenCtxCreate(&gc, d, g_dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CUstream s; CD(cuGreenCtxStreamCreate(&s, gc, CU_STREAM_NON_BLOCKING, 0)); return (cudaStream_t)s;
}
static std::vector<int> smids_of(cudaStream_t s, int nsm) {  // SM ids a stream runs on (one long CTA per SM)
  int* d; CK(cudaMalloc(&d, 4096 * 4)); CK(cudaMemset(d, 0xff, 4096 * 4));
  k_smid<<<nsm * 4, 32, 100 * 1024, s>>>(d); CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
  std::vector<int> h(nsm * 4); CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaFree(d));
  std::sort(h.begin(), h.end()); h.erase(std::unique(h.begin(), h.end()), h.end()); h.erase(std::remove(h.begin(), h.end(), -1), h.end());
  return h;
}

int main(int argc, char** argv) {
  std::string what = argc > 1 ? argv[1] : "all";
  CK(cudaFree(0)); CD(cuCtxGetDevice(&g_dev));
  CK(cudaDeviceGetAttribute(&g_total, cudaDevAttrMultiProcessorCount, 0));
  CUdevResource all; CD(cuDeviceGetDevResource(g_dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  CD(cuDevSmResourceSplitByCount(g_grp, &g_ng, &all, &g_rem, 0, 8));
  const size_t BUF = (size_t)6 << 30; char* buf; CK(cudaMalloc(&buf, BUF)); CK(cudaMemset(buf, 1, BUF));
  char* scr; CK(cudaMalloc(&scr, 256 * MB));
  unsigned *ctr, *done, *stop; u64 *ibytes, *ispan; int* role_d;
  CK(cudaMalloc(&ctr, 4096 * 4)); CK(cudaMalloc(&done, 65536 * 4)); CK(cudaMalloc(&stop, 64)); CK(cudaMalloc(&ibytes, 64)); CK(cudaMalloc(&ispan, 64));
  CK(cudaMalloc(&role_d, 1024 * 4));
  int smax; CK(cudaDeviceGetAttribute(&smax, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  CK(cudaFuncSetAttribute(k_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, smax - 1024));   // static __shared__ vars use some
  CK(cudaFuncSetAttribute(k_smid, cudaFuncAttributeMaxDynamicSharedMemorySize, 100 * 1024));
  fprintf(stderr, "device SMs %d, %u groups of 8, remainder %d\n", g_total, g_ng, g_rem.sm.smCount);
  printf("exp,mode,nsm,k,readers,chunk,S,bps,L,P,intf_sm,bytes,us,eff_gbps,pct_hbm,reader_sm_gbps,pct_of_158,intf_gbps,ok,il\n");
  // partitions: NSM from groups 0.. ; interference from the last groups
  std::vector<int> nsms = {40, 48, 132};
  if (const char* e = getenv("X3PF_NSM")) { nsms.clear(); for (char* p = strtok(strdup(e), ","); p; p = strtok(nullptr, ",")) nsms.push_back(atoi(p)); }
  // interference: 8 SMs (the last group) of 16-B streaming loads ~ 1.2 TB/s (~25% of HBM, X3 curve: LDG 8 SM 1,254)
  const int ISM = 8; cudaStream_t sI = gc_stream(g_ng - 1, 1);
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  size_t off = 64 * MB;
  auto fresh = [&](size_t nb) { if (off + nb > BUF - 2048 * MB) off = 64 * MB; char* p = buf + off; off += (nb + MB - 1) / MB * MB; return p; };
  char* ibuf = buf + BUF - 2048 * MB;                       // last 2 GB: interference stream

  if (what == "pdl") {   // up-sized (368 MB) read kernel followed by a down-sized (184 MB) read kernel, 40 / 48 / 132 SM
    CK(cudaFuncSetAttribute(k_pdl, cudaFuncAttributeMaxDynamicSharedMemorySize, smax - 1024));
    const size_t UP = 368050176, DN = 184025088;
    char* gu = buf + 64 * MB; char* gd = gu + 512 * MB; char* ga = gd + 256 * MB;
    printf("pdl,case,nsm,W1,W2,chunk,S,actb,us_up,us_down,us_chain,gbps_chain,pct_hbm_chain,per_sm\n");
    for (int nsm : {40, 48, 132}) {
      cudaStream_t sR = nsm >= g_total ? nullptr : gc_stream(0, nsm / 8);
      if (!sR) CK(cudaStreamCreateWithFlags(&sR, cudaStreamNonBlocking));
      // (W1 warps, W2 warps): the down kernel's CTA must fit next to an up CTA for PDL overlap (smem)
      for (auto ww : std::vector<std::pair<int, int>>{{4, 2}, {2, 2}, {4, 4}}) for (unsigned ch : {16384u, 32768u}) for (int S : {2}) for (unsigned actb : {0u, 4096u}) {
        const int W1 = ww.first, W2 = ww.second;
        const size_t sh1 = 1024 + (size_t)W1 * S * ch + W1 * 4096, sh2 = 1024 + (size_t)W2 * S * ch + W2 * 4096;
        if (sh1 > (size_t)smax - 1024 || sh2 > (size_t)smax - 1024) continue;
        auto launch = [&](const char* g, size_t bytes, int W, size_t sh, int trig, int wmode, bool pdl) {
          cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(nsm); cfg.blockDim = dim3(W * 32); cfg.dynamicSmemBytes = sh; cfg.stream = sR;
          cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
          cfg.attrs = pdl ? at : nullptr; cfg.numAttrs = pdl ? 1 : 0;
          CK(cudaLaunchKernelEx(&cfg, k_pdl, g, bytes, ch, S, trig, wmode, (const char*)ga, actb, ctr));
        };
        auto timeit = [&](auto f) {
          double best = 1e30;
          for (int rep = 0; rep < 4; ++rep) {
            CK(cudaMemset(scr, 0x5a, 256 * MB)); CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0, sR)); f(); CK(cudaEventRecord(e1, sR)); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (rep) best = std::min(best, (double)ms * 1e3);
          }
          return best;
        };
        const double tu = timeit([&] { launch(gu, UP, W1, sh1, 0, 0, false); });
        const double td = timeit([&] { launch(gd, DN, W2, sh2, 0, 0, false); });
        const char* names[3] = {"plain", "pdl", "pdl_weights_first"};
        for (int cs = 0; cs < 3; ++cs) {
          const double tc = timeit([&] {
            launch(gu, UP, W1, sh1, cs > 0, 0, false);
            launch(gd, DN, W2, sh2, 0, cs == 0 ? 0 : (cs == 1 ? 1 : 2), cs > 0);
          });
          const double gb = (UP + DN) / tc / 1e3;
          printf("pdl,%s,%d,%d,%d,%u,%d,%u,%.2f,%.2f,%.2f,%.1f,%.1f,%.1f\n", names[cs], nsm, W1, W2, ch, S, actb, tu, td, tc, gb, gb / HBM * 100, gb / nsm);
          fflush(stdout);
        }
      }
    }
    return 0;
  }
  if (what == "moe") {   // decode MoE weight read orders: up [E][1536][2048] and down [E][2048][768] FP8, ~117 of 128 experts
    CK(cudaFuncSetAttribute(k_chunks, cudaFuncAttributeMaxDynamicSharedMemorySize, smax - 1024));
    const int E = 128; std::vector<int> sel;
    for (int e = 0; e < E; ++e) sel.push_back(e);
    { std::mt19937 rg(7); std::shuffle(sel.begin(), sel.end(), rg); } sel.resize(117); std::sort(sel.begin(), sel.end());
    unsigned long long* dofs; int2* dxy; CK(cudaMalloc(&dofs, 64 << 20)); CK(cudaMalloc(&dxy, 32 << 20));
    printf("moe,gemm,order,nsm,W,chunk,S,nchunk,bytes,us,gbps,per_sm_gbps,pct_hbm,ok\n");
    for (int gm = 0; gm < 2; ++gm) {
      const int N = gm == 0 ? 1536 : 2048, K = gm == 0 ? 2048 : 768;
      const size_t ebytes = (size_t)N * K, tot = ebytes * sel.size();
      char* base = buf + 64 * MB;                                    // the E expert weights, [E][N][K]
      CUtensorMap map{}; cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)E * N}, strides[1] = {(cuuint64_t)K};
      for (int order : {0, 2}) for (unsigned ch : {16384u, 32768u}) {
        // order 0: decode order on the CURRENT layout -- experts are already contiguous [N][K] blocks, so a stream reads
        //          contiguous ch-byte chunks (whole rows, expert after expert)
        // order 2: Triton-like order -- per expert, per (ch/128)-row N tile, per 128-B K tile: 2-D box 128 B x rows,
        //          i.e. 128 B out of every K-byte row per op
        std::vector<unsigned long long> ofs; std::vector<int2> xy; int tiled = 0;
        if (order == 0) { for (int e : sel) for (size_t o = 0; o < ebytes; o += ch) ofs.push_back((size_t)e * ebytes + o); }
        else {
          tiled = 1; const int rows = ch / 128;
          cuuint32_t box[2] = {128, (cuuint32_t)rows}, es[2] = {1, 1};
          CD(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
          for (int e : sel) for (int n0 = 0; n0 < N; n0 += rows) for (int k0 = 0; k0 < K; k0 += 128) xy.push_back(make_int2(k0, e * N + n0));
        }
        const int nchunk = tiled ? (int)xy.size() : (int)ofs.size();
        if (!tiled) CK(cudaMemcpy(dofs, ofs.data(), ofs.size() * 8, cudaMemcpyHostToDevice));
        else CK(cudaMemcpy(dxy, xy.data(), xy.size() * 8, cudaMemcpyHostToDevice));
        for (int nsm : {40, 48, 132}) {
          cudaStream_t sR = nsm >= g_total ? nullptr : gc_stream(0, nsm / 8);
          if (!sR) CK(cudaStreamCreateWithFlags(&sR, cudaStreamNonBlocking));
          for (int W : {1, 2, 4}) for (int S : {2, 4, 6}) {
            const size_t shb = 1024 + (size_t)W * S * ch; if (shb > (size_t)smax - 1024) continue;
            double best = 1e30;
            for (int rep = 0; rep < 4; ++rep) {
              CK(cudaMemset(scr, 0x5a, 256 * MB)); CK(cudaMemset(ctr, 0, 64)); CK(cudaDeviceSynchronize());
              CK(cudaEventRecord(e0, sR));
              k_chunks<<<nsm, W * 32, shb, sR>>>(base, dofs, dxy, map, nchunk, ch, S, tiled, ctr);
              CK(cudaEventRecord(e1, sR)); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
              float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (rep) best = std::min(best, (double)ms * 1e3);
            }
            const double gb = tot / best / 1e3;
            printf("moe,%s,%d,%d,%d,%u,%d,%d,%zu,%.2f,%.1f,%.1f,%.1f,1\n", gm ? "down" : "up", order, nsm, W, ch, S, nchunk, tot, best, gb, gb / nsm, gb / HBM * 100);
            fflush(stdout);
          }
        }
      }
    }
    return 0;
  }
  if (what == "iss") {   // issuer microbench, 40 SM, 1 CTA per SM, pure read
    const int nsm = 40; cudaStream_t sR = gc_stream(0, nsm / 8);
    CK(cudaFuncSetAttribute(k_iss, cudaFuncAttributeMaxDynamicSharedMemorySize, smax - 1024));
    const size_t win = 192 * 1024;                            // landing space per SM, fixed for every config
    printf("iss,kind,W,T,shared,chunk,S,streams_per_sm,window_kb,us,gbps,per_sm_gbps,pct_hbm,mops_per_cta,ok\n");
    auto timeit = [&](auto launch, size_t total) {
      double best = 1e30;
      for (int rep = 0; rep < 4; ++rep) {
        CK(cudaMemset(scr, 0x5a, 256 * MB)); CK(cudaMemset(ctr, 0, 64)); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0, sR)); launch(); CK(cudaEventRecord(e1, sR)); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (rep > 0) best = std::min(best, (double)ms * 1e3);
      }
      return best; (void)total;
    };
    for (unsigned ch : {8192u, 16384u, 32768u}) for (int W : {1, 2, 4, 8}) for (int T : {1, 4, 32}) for (int sh : {0, 1}) {
      const int NS = W * T; const int S = (int)(win / ((size_t)NS * ch));
      if (S < 2) continue;
      const size_t seg = (size_t)16 * MB / NS / ch * ch; const size_t total = seg * NS * nsm;
      char* src = fresh(total);
      const size_t sh_b = ((size_t)(sh ? S : NS * S) * 8 + 127) / 128 * 128 + (size_t)NS * S * ch;
      double us = timeit([&] { k_iss<<<nsm, W * 32, sh_b, sR>>>(src, seg, ch, S, T, sh, ctr); }, total);
      unsigned done_h; CK(cudaMemcpy(&done_h, ctr, 4, cudaMemcpyDeviceToHost));
      const double gb = total / us / 1e3;
      printf("iss,tma,%d,%d,%d,%u,%d,%d,%zu,%.2f,%.1f,%.1f,%.1f,%.2f,%d\n", W, T, sh, ch, S, NS, win / 1024, us, gb, gb / nsm, gb / HBM * 100,
             total / ch / (double)nsm / us, (int)done_h == nsm * NS ? 1 : 0);
      fflush(stdout);
    }
    // LDGSTS control: W warps x 32 threads, S x 16 B groups in flight per thread
    for (int W : {1, 2, 4, 8, 16, 32}) for (int Sx : {4, 8, 16}) {
      const size_t seg = (size_t)16 * MB / (W * 512) * (W * 512); const size_t total = seg * nsm;
      const size_t shb = (size_t)W * 32 * Sx * 16;
      if (shb > (size_t)smax - 1024) continue;
      CK(cudaFuncSetAttribute(k_lgsts<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smax - 1024));
      CK(cudaFuncSetAttribute(k_lgsts<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smax - 1024));
      CK(cudaFuncSetAttribute(k_lgsts<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, smax - 1024));
      char* src = fresh(total);
      auto L = [&] {
        if (Sx == 4) k_lgsts<4><<<nsm, W * 32, shb, sR>>>(src, seg, ctr);
        else if (Sx == 8) k_lgsts<8><<<nsm, W * 32, shb, sR>>>(src, seg, ctr);
        else k_lgsts<16><<<nsm, W * 32, shb, sR>>>(src, seg, ctr);
      };
      double us = timeit(L, total); const double gb = total / us / 1e3;
      printf("iss,lgsts,%d,32,0,16,%d,%d,%zu,%.2f,%.1f,%.1f,%.1f,%.2f,1\n", W, Sx, W * 32, shb / 1024, us, gb, gb / nsm, gb / HBM * 100, total / 16.0 / nsm / us);
      fflush(stdout);
    }
    return 0;
  }
  for (int nsm : nsms) {
    cudaStream_t sR = nsm >= g_total ? nullptr : gc_stream(0, nsm / 8);
    if (!sR) CK(cudaStreamCreateWithFlags(&sR, cudaStreamNonBlocking));
    std::vector<int> ids = smids_of(sR, nsm);
    if ((int)ids.size() != nsm) fprintf(stderr, "warning: partition %d reports %zu SM ids\n", nsm, ids.size());
    struct C { int mode, k, S, bps, L; unsigned chunk, P; int intf; int il; };
    std::vector<C> cs;
    // baselines: window per SM 32 / 64 / 128 / 192 KB, no prefetch
    // what limits a reader at all (no prefetch): CTAs per SM x stages x chunk, own segment vs interleaved
    for (int il : {0, 1}) for (int bps : {1, 2, 3, 4}) for (unsigned ch : {8192u, 16384u, 32768u}) for (int S : {2, 4, 8})
      if ((size_t)S * ch + 2048 <= (size_t)(smax - 1024) / bps) cs.push_back({0, 0, S, bps, 0, ch, 0, 0, il});
    const int IL = getenv("X3PF_IL") ? atoi(getenv("X3PF_IL")) : 0;
    // self prefetch (same thread) and producer warp: lead L chunks, prefetch size P
    for (int mode : {1, 2}) for (int L : {1, 2, 4, 8, 16}) for (unsigned P : {4096u, 16384u, 65536u}) cs.push_back({mode, 0, 4, 1, L, 16384, P, 0, IL});
    // dedicated k SMs (total SMs fixed = nsm)
    for (int k : {2, 4, 8}) for (int L : {2, 4, 8, 16}) for (unsigned P : {16384u, 65536u}) cs.push_back({3, k, 4, 1, L, 16384, P, 0, IL});
    if (const char* e = getenv("X3PF_QUICK")) cs.resize(std::min(cs.size(), (size_t)atoi(e)));
    std::vector<C> withI;
    for (int pass = 0; pass < (nsm + ISM <= (int)(g_ng * 8) ? 2 : 1); ++pass) {
      std::vector<C> run = pass == 0 ? cs : withI;
      for (auto c : run) {
        std::vector<int> role(1024, -1);
        int nread = nsm - (c.mode == 3 ? c.k : 0);
        for (int i = 0; i < (int)ids.size(); ++i) role[ids[i]] = (c.mode == 3 && i < c.k) ? 1 + i : 0;
        // spread the k prefetch SMs over GPCs instead of the first ids: take every (nsm/k)-th
        if (c.mode == 3) { for (int i = 0; i < (int)ids.size(); ++i) role[ids[i]] = 0; for (int p = 0; p < c.k; ++p) role[ids[(size_t)p * ids.size() / c.k]] = 1 + p; }
        CK(cudaMemcpy(role_d, role.data(), 1024 * 4, cudaMemcpyHostToDevice));
        const int R = nread * c.bps;
        const size_t seg = (size_t)16 * MB / c.bps / c.chunk * c.chunk;   // ~16 MB per reader SM, whole chunks
        const size_t total = seg * R;
        const size_t sh = std::max((size_t)(smax - 1024) / c.bps - 1024, 1024 + (size_t)c.S * c.chunk);   // exactly bps CTAs per SM
        const int grid = nsm * c.bps;
        auto once = [&](bool timed, double& us, double& igb, bool& ok) {
          CK(cudaMemset(scr, 0x5a, 256 * MB));                // flush L2
          char* src = fresh(total);
          CK(cudaMemset(ctr, 0, 4096 * 4)); CK(cudaMemset(done, 0, 65536 * 4)); CK(cudaMemset(stop, 0, 64));
          CK(cudaMemset(ibytes, 0, 64)); u64 init[2] = {~0ull, 0}; CK(cudaMemcpy(ispan, init, 16, cudaMemcpyHostToDevice));
          CK(cudaDeviceSynchronize());
          if (c.intf) k_intf<<<ISM * 2, 1024, 0, sI>>>((const int4*)ibuf, 2048 * MB / 16, stop, ibytes, ispan);
          CK(cudaEventRecord(e0, sR));
          k_pf<<<grid, 64, sh, sR>>>(src, seg, c.chunk, c.S, R, role_d, c.k, c.L, c.P, c.mode, ctr, done, c.il);
          CK(cudaEventRecord(e1, sR));
          CK(cudaMemsetAsync(stop, 1, 4, sR));
          CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
          float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); us = ms * 1e3;
          unsigned hc[3]; CK(cudaMemcpy(hc, ctr, 12, cudaMemcpyDeviceToHost));
          ok = (int)hc[1] == R && (c.mode != 3 || (int)hc[2] == c.k);
          igb = 0;
          if (c.intf) { u64 b, sp[2]; CK(cudaMemcpy(&b, ibytes, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sp, ispan, 16, cudaMemcpyDeviceToHost)); igb = sp[1] > sp[0] ? b / (double)(sp[1] - sp[0]) : 0; }
          (void)timed;
        };
        double us, igb; bool ok;
        once(false, us, igb, ok);
        std::vector<double> t;
        double ig = 0; bool okall = ok;
        for (int rep = 0; rep < 3; ++rep) { once(true, us, igb, ok); t.push_back(us); ig += igb; okall = okall && ok; }
        std::sort(t.begin(), t.end()); us = t[1]; ig /= 3;
        const double eff = total / us / 1e3, rsm = eff / nread;
        printf("pf,%d,%d,%d,%d,%u,%d,%d,%d,%u,%d,%zu,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d\n", c.mode, nsm, c.k, R, c.chunk, c.S, c.bps, c.L, c.P,
               c.intf, total, us, eff, eff / HBM * 100, rsm, rsm / CAP * 100, ig, okall ? 1 : 0, c.il);
        fflush(stdout);
        if (pass == 0) { C ci = c; ci.intf = ISM; withI.push_back(ci); }
      }
      if (pass == 0) {
        // interference pass only for the baseline S=4 and the best few prefetch configs are chosen offline -> here: all
        // modes at their middle point (L 4/8, P 16K/64K) to keep the job short
        std::vector<C> keep;
        for (auto c : withI) if (c.mode == 0 ? (c.S == 4 && c.chunk == 16384 && (c.bps == 1 || c.bps == 3)) : ((c.L == 4 || c.L == 8) && (c.P == 16384 || c.P == 65536))) keep.push_back(c);
        withI = keep;
        // interference alone (its own rate, with the readers idle): one run
        CK(cudaMemset(stop, 0, 64)); CK(cudaMemset(ibytes, 0, 64)); u64 init[2] = {~0ull, 0}; CK(cudaMemcpy(ispan, init, 16, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        k_intf<<<ISM * 2, 1024, 0, sI>>>((const int4*)ibuf, 2048 * MB / 16, stop, ibytes, ispan);
        struct timespec ts{0, 20000000}; nanosleep(&ts, nullptr);
        unsigned one = 1; CK(cudaMemcpy(stop, &one, 4, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
        u64 b, sp[2]; CK(cudaMemcpy(&b, ibytes, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sp, ispan, 16, cudaMemcpyDeviceToHost));
        printf("intf_alone,-,%d,0,0,0,0,0,0,0,%d,%llu,%.1f,%.1f,%.1f,0,0,0,1,0\n", nsm, ISM, (unsigned long long)b, (sp[1] - sp[0]) / 1e3, b / (double)(sp[1] - sp[0]), b / (double)(sp[1] - sp[0]) / HBM * 100);  // nsm, intf_sm
        fflush(stdout);
      }
    }
  }
  return 0;
}
