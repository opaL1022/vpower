// x3_v6.cu -- vPower X3 decode attention v6: GQA decode with the 8 q heads of a kv head as the N=8 dimension of
// mma.sync.m16n8k16 (swap-AB: S^T = K.Q^T, O^T = V^T.P^T), so no MMA row is padded (FA3 pads 8 -> 64, Triton v3 8 -> 16).
// One CTA = one (request, kv head, split). Warp 0 is a producer: per BLOCK_N-key tile it looks up the page and issues
// one 256-B cp.async.bulk per K row and per V row into a STAGES-deep shared-memory ring (mbarrier complete_tx), so
// loads run ahead of the math independently. NW consumer warps each own 16 keys of every tile (BLOCK_N = 16 * NW):
//   S^T(16 keys x 8 heads) = K(16x128, ldmatrix) . Q^T(128x8, registers)        8 x mma.m16n8k16
//   online softmax per head column (warp shuffles over the 16 keys)
//   O^T(128 dims x 8 heads) += V^T(ldmatrix.trans) . P^T(movmatrix.trans of S^T) 8 x mma.m16n8k16
// The NW partial (m, l, O^T) are merged through shared memory at the end; with SPLITS > 1 each CTA writes its
// normalised partial O and lse and vp6_combine merges the splits.
// KV pool: [pages, PAGE, HK, 128] bf16 (row = 1 KB for HK=4), page_table [bs, ldpt] int32, seqlens [bs] int32.
// Build: nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -o x3_v6.so
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

#define D 128
#define GQA 8
#define ROWB 256          // bytes of one K/V row of one head (128 x bf16)
#define ROWS 272          // padded smem row stride (16 B pad -> ldmatrix conflict-free), bulk (per-row) loader
// v6b: 2-D tensor TMA loader, box [BN rows x 64 dims] (128 B inner, SWIZZLE_128B), two boxes per K/V tile

__device__ __forceinline__ uint32_t s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(s32(b)), "r"(n)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(s32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(s32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  uint32_t done = 0;
  while (!done)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(s32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(s32(dst)), "l"(src), "r"(bytes), "r"(s32(bar)) : "memory"); }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(s32(dst)), "l"(map), "r"(x), "r"(y), "r"(s32(bar)) : "memory"); }
__device__ __forceinline__ void tma3d(void* dst, const CUtensorMap* map, int x, int y, int z, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(s32(dst)), "l"(map), "r"(x), "r"(y), "r"(z), "r"(s32(bar)) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x)); return y; }
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }

// drain diagnostic: when g_vp_ts != 0 every CTA writes {start ns, end ns, smid} at g_vp_ts[3 * linear block id]
__device__ unsigned long long* g_vp_ts = nullptr;
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
extern "C" int vp6_set_ts(unsigned long long p) { return (int)cudaMemcpyToSymbol(g_vp_ts, &p, sizeof(p)); }
// KVS: K and V of a stage complete on separate mbarriers (S = K.Q^T starts before V has landed).
// PERSIST: the grid is smaller than the work; each CTA walks work items w = blockIdx.x, + gridDim.x, ... (item =
//   (kv head, request, split), heads fastest) and the producer keeps the ring running across items, so a CTA's next
//   item is already loading while the consumers do the previous item's epilogue. The merge area cannot alias the ring.
// B3: one 3-D TMA box per K (and per V) tile -- dims (64 elems, rows, 2*hk half-heads), box (64, BN, 2) -> the same
//     [2][BN][64] swizzled smem layout as two 2-D boxes, in half the bulk ops (X3 cont. 10: a CTA completes ~3.5 M
//     bulk ops/s whatever their size, so bytes per op set the per-CTA rate).
template <int NW, int STAGES, bool TMA, int J, bool KVS = false, bool PERSIST = false, bool B3 = false>
__global__ void __launch_bounds__(32 * (NW + 1))
vp6_kernel(const __grid_constant__ CUtensorMap mapK, const __grid_constant__ CUtensorMap mapV,
           const __nv_bfloat16* __restrict__ Q, const char* __restrict__ K, const char* __restrict__ V,
           const int* __restrict__ PT, const int* __restrict__ SL, __nv_bfloat16* __restrict__ Out,
           float* __restrict__ WO, float* __restrict__ WL, int hq, int hk, int ldpt, int page, int splits, float scale_log2,
           int bs, int nocomp, int skiprs, int mi, int ptpre) {
  constexpr int BN = 16 * NW * J;
  extern __shared__ __align__(128) unsigned char sm[];
  uint64_t* full = (uint64_t*)sm; uint64_t* empty = full + STAGES; uint64_t* fullv = empty + STAGES;
  constexpr int TILEB = TMA ? BN * ROWB : BN * ROWS;               // bytes of one K (or V) stage
  unsigned char* kbuf = sm + 1024;                                 // [STAGES][TILEB] (1 KB aligned for SWIZZLE_128B)
  unsigned char* vbuf = kbuf + (size_t)STAGES * TILEB;
  // [NW][(2 + D) * GQA] merge area; aliases the K/V ring when it fits (the ring is idle once every tile is consumed)
  constexpr bool ALIAS = !PERSIST && (size_t)NW * (2 + D) * GQA * 4 <= 2 * (size_t)STAGES * TILEB;
  float* mrg = ALIAS ? (float*)kbuf : (float*)(vbuf + (size_t)STAGES * TILEB);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t rowpitch = (size_t)hk * ROWB;                         // bytes between consecutive tokens in the pool
  const int nitems = hk * bs * splits;
  const int w0 = PERSIST ? (int)blockIdx.x : (int)(blockIdx.x + hk * (blockIdx.y + bs * blockIdx.z));
  const int wstep = PERSIST ? (int)gridDim.x : nitems;
  // heads fastest: the HK CTAs of one request run side by side, so each 1 KB token row (all heads) is read at about the same time
  auto item = [&](int w, int& h, int& b, int& sp, int& t0, int& ntile, int& seqlen) {
    h = w % hk; b = (w / hk) % bs; sp = w / (hk * bs);
    seqlen = SL[b];
    const int ntile_all = (seqlen + BN - 1) / BN, per = (ntile_all + splits - 1) / splits;
    t0 = sp * per; ntile = max(0, min(ntile_all, t0 + per) - t0);
  };
  const unsigned lbid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (threadIdx.x == 0 && g_vp_ts) { unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid)); g_vp_ts[3 * lbid] = gtimer(); g_vp_ts[3 * lbid + 2] = sid; }
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); if (KVS) mbar_init(&fullv[s], 1); }
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (warp == NW) {   // ---------------- producer
    int it = 0;                                                       // ring position, continuous across items
    for (int w = w0; w < nitems; w += wstep) {
    int h, b, sp, t0, ntile, seqlen; item(w, h, b, sp, t0, ntile, seqlen);
    // ptpre (flags & 64): the item's page ids are loaded once, lane j holding page j (and j+32), so a tile's TMA issue
    // does not wait on a dependent global load of its page id after the slot frees
    int pgA = 0, pgB = 0;
    if (ptpre) {
      const int np = (seqlen + page - 1) / page;
      if (lane < np) pgA = PT[(size_t)b * ldpt + lane];
      if (lane + 32 < np) pgB = PT[(size_t)b * ldpt + lane + 32];
    }
    for (int i = 0; i < ntile; ++i, ++it) {
      int s = it % STAGES; uint32_t ph = (it / STAGES) & 1;
      mbar_wait(&empty[s], ph ^ 1);
      int n0 = (t0 + i) * BN;
      int pg = 0;
      if (ptpre) {
        const int pi = n0 / page;
        const int va = __shfl_sync(0xffffffffu, pgA, pi & 31), vb = __shfl_sync(0xffffffffu, pgB, pi & 31);
        pg = pi < 32 ? va : (pi < 64 ? vb : PT[(size_t)b * ldpt + pi]);
      }
      if (lane == 0) {
        if (!ptpre) pg = PT[(size_t)b * ldpt + n0 / page];
        if (KVS) { mbar_expect_tx(&full[s], 1u * BN * ROWB); mbar_expect_tx(&fullv[s], 1u * BN * ROWB); }
        else mbar_expect_tx(&full[s], 2u * BN * ROWB);
      }
      if (!ptpre) pg = __shfl_sync(0xffffffffu, pg, 0);
      __syncwarp();
      if constexpr (TMA) {
        if (mi) {   // multi-issuer (flags & 32): each box of the tile from its own lane (2-D: 4 lanes, B3: 2 lanes)
          const int y = pg * page + (n0 % page);
          if (B3) {
            if (lane == 0) tma3d(kbuf + (size_t)s * TILEB, &mapK, 0, y, 2 * h, &full[s]);
            if (lane == 1) tma3d(vbuf + (size_t)s * TILEB, &mapV, 0, y, 2 * h, KVS ? &fullv[s] : &full[s]);
          } else if (lane < 4) {
            const int hf = lane & 1;
            if (lane < 2) tma2d(kbuf + (size_t)s * TILEB + hf * BN * 128, &mapK, h * D + hf * 64, y, &full[s]);
            else tma2d(vbuf + (size_t)s * TILEB + hf * BN * 128, &mapV, h * D + hf * 64, y, KVS ? &fullv[s] : &full[s]);
          }
        } else if (lane == 0) {
          const int y = pg * page + (n0 % page);
          if (B3) {
            tma3d(kbuf + (size_t)s * TILEB, &mapK, 0, y, 2 * h, &full[s]);
            tma3d(vbuf + (size_t)s * TILEB, &mapV, 0, y, 2 * h, KVS ? &fullv[s] : &full[s]);
          } else {
            for (int hf = 0; hf < 2; ++hf) tma2d(kbuf + (size_t)s * TILEB + hf * BN * 128, &mapK, h * D + hf * 64, y, &full[s]);
            for (int hf = 0; hf < 2; ++hf) tma2d(vbuf + (size_t)s * TILEB + hf * BN * 128, &mapV, h * D + hf * 64, y, KVS ? &fullv[s] : &full[s]);
          }
        }
      } else {
        size_t base = ((size_t)pg * page + (n0 % page)) * rowpitch + (size_t)h * ROWB;
        for (int r = lane; r < BN; r += 32) {
          bulk_g2s(kbuf + (size_t)s * TILEB + (size_t)r * ROWS, K + base + (size_t)r * rowpitch, ROWB, &full[s]);
          bulk_g2s(vbuf + (size_t)s * TILEB + (size_t)r * ROWS, V + base + (size_t)r * rowpitch, ROWB, KVS ? &fullv[s] : &full[s]);
        }
      }
    }
    }
    return;
  }
  // ---------------- consumers
  const int g = lane >> 2, t = lane & 3;
  int it = 0;
  for (int w = w0; w < nitems; w += wstep) {
  int h, b, sp, t0, ntile, seqlen; item(w, h, b, sp, t0, ntile, seqlen);
  // Q^T as B fragments: b0 = Q[head g][16kk + 2t, +1], b1 = Q[head g][16kk + 2t + 8, +9]
  uint32_t qb[8][2];
  const __nv_bfloat16* qrow = Q + ((size_t)b * hq + (size_t)h * GQA + g) * D;
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    qb[kk][0] = *reinterpret_cast<const uint32_t*>(qrow + kk * 16 + 2 * t);
    qb[kk][1] = *reinterpret_cast<const uint32_t*>(qrow + kk * 16 + 2 * t + 8);
  }
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  // ldmatrix row addresses (lane -> row / column offset of its 8x8 matrix)
  const int mi = lane >> 3, ri = lane & 7;
  for (int i = 0; i < ntile; ++i, ++it) {
    int s = it % STAGES; uint32_t ph = (it / STAGES) & 1;
    mbar_wait(&full[s], ph);
    if (nocomp) {   // diagnostic (flags & 8): loader ceiling -- consume every tile without computing (output is garbage)
      if (KVS) mbar_wait(&fullv[s], ph);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
      continue;
    }
    const int key0 = warp * 16 * J;                                // this warp's 16*J keys of the tile
    const uint32_t kst = s32(kbuf + (size_t)s * TILEB), vst = s32(vbuf + (size_t)s * TILEB);
    // byte address of (row r of the tile, 16-B chunk c of the 256-B head row)
    auto addr = [&](uint32_t st, int r, int c) -> uint32_t {
      if constexpr (TMA) return st + (uint32_t)((c >> 3) * BN * 128 + r * 128 + (((c & 7) ^ (r & 7)) << 4));
      else return st + (uint32_t)(r * ROWS + c * 16);
    };
    float sc[J][4];
    // A = K (keys x dims): mats 0: keys 0-7 dims 0-7 | 1: keys 8-15 dims 0-7 | 2: keys 0-7 dims 8-15 | 3: keys 8-15 dims 8-15
#pragma unroll
    for (int j = 0; j < J; ++j) {
      sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
      const int krow = key0 + 16 * j + ri + (mi & 1) * 8, kch = mi >> 1;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        uint32_t a0, a1, a2, a3; ldsm_x4(a0, a1, a2, a3, addr(kst, krow, 2 * kk + kch));
        mma16816(sc[j], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
      }
    }
    // S^T fragment: sc[j][0..1] = key 16j+g, heads 2t,2t+1 ; sc[j][2..3] = key 16j+g+8
    const int kbase = (t0 + i) * BN + key0;
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const bool v0 = kbase + 16 * j + g < seqlen, v1 = kbase + 16 * j + g + 8 < seqlen;
      sc[j][0] = v0 ? sc[j][0] * scale_log2 : -INFINITY; sc[j][1] = v0 ? sc[j][1] * scale_log2 : -INFINITY;
      sc[j][2] = v1 ? sc[j][2] * scale_log2 : -INFINITY; sc[j][3] = v1 ? sc[j][3] * scale_log2 : -INFINITY;
      mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][2])); mx1 = fmaxf(mx1, fmaxf(sc[j][1], sc[j][3]));
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
    float mn0 = fmaxf(m[0], mx0), mn1 = fmaxf(m[1], mx1);
    float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
    float al0 = exp2f(m[0] - mu0), al1 = exp2f(m[1] - mu1);
    // skiprs (flags & 16): no column max moved anywhere in the warp -> al0 = al1 = 1.0f exactly, skip the rescale
    const bool rescale = !(skiprs && __all_sync(0xffffffffu, mn0 == m[0] && mn1 == m[1]));
    if (rescale) { l[0] *= al0; l[1] *= al1; }
    uint32_t pb[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      float p0 = exp2f(sc[j][0] - mu0), p1 = exp2f(sc[j][1] - mu1), p2 = exp2f(sc[j][2] - mu0), p3 = exp2f(sc[j][3] - mu1);
      l[0] += p0 + p2; l[1] += p1 + p3;
      // P^T as B fragment (keys x heads): transpose the two 8x8 bf16 blocks of the S^T accumulator
      pb[j][0] = movt(pack_bf16(p0, p1)); pb[j][1] = movt(pack_bf16(p2, p3));
    }
    m[0] = mn0; m[1] = mn1;
    if (KVS) mbar_wait(&fullv[s], ph);
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) if (rescale) { acc[dt][0] *= al0; acc[dt][1] *= al1; acc[dt][2] *= al0; acc[dt][3] *= al1; }
    // A = V^T (dims x keys) via ldmatrix.trans of V (keys x dims):
    // mats 0: keys 0-7 dims 0-7 | 1: keys 0-7 dims 8-15 | 2: keys 8-15 dims 0-7 | 3: keys 8-15 dims 8-15
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int vrow = key0 + 16 * j + ri + (mi >> 1) * 8, vch = mi & 1;
        uint32_t a0, a1, a2, a3; ldsm_x4_t(a0, a1, a2, a3, addr(vst, vrow, 2 * dt + vch));
        mma16816(acc[dt], a0, a1, a2, a3, pb[j][0], pb[j][1]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
  }
  // per-warp l: sum over the 8 lanes holding other keys
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) { l[0] += __shfl_xor_sync(0xffffffffu, l[0], o); l[1] += __shfl_xor_sync(0xffffffffu, l[1], o); }
  // write this warp's partial state: mrg[w] = { m[8], l[8], O^T[128][8] }
  constexpr bool ALIAS2 = ALIAS;
  if (ALIAS2) asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));       // every consumer done with the ring before reuse
  float* mw = mrg + (size_t)warp * (2 + D) * GQA;
  if (g == 0) { mw[2 * t] = m[0]; mw[2 * t + 1] = m[1]; mw[GQA + 2 * t] = l[0]; mw[GQA + 2 * t + 1] = l[1]; }
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    float* o = mw + 2 * GQA;
    o[(dt * 16 + g) * GQA + 2 * t] = acc[dt][0]; o[(dt * 16 + g) * GQA + 2 * t + 1] = acc[dt][1];
    o[(dt * 16 + g + 8) * GQA + 2 * t] = acc[dt][2]; o[(dt * 16 + g + 8) * GQA + 2 * t + 1] = acc[dt][3];
  }
  asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));                  // consumers only
  for (int idx = threadIdx.x; idx < D * GQA; idx += 32 * NW) {
    const int d = idx / GQA, hh = idx % GQA;
    float M = -INFINITY;
    for (int w = 0; w < NW; ++w) M = fmaxf(M, mrg[(size_t)w * (2 + D) * GQA + hh]);
    const float Mu = M == -INFINITY ? 0.f : M;
    float num = 0.f, den = 0.f;
    for (int w = 0; w < NW; ++w) {
      const float* mw2 = mrg + (size_t)w * (2 + D) * GQA;
      const float f = exp2f(mw2[hh] - Mu);
      num += f * mw2[2 * GQA + d * GQA + hh]; den += f * mw2[GQA + hh];
    }
    const size_t head = (size_t)b * hq + (size_t)h * GQA + hh;
    if (splits == 1) {
      Out[head * D + d] = __float2bfloat16(den > 0.f ? num / den : 0.f);
    } else {
      WO[(head * splits + sp) * D + d] = den > 0.f ? num / den : 0.f;
      if (d == 0) WL[head * splits + sp] = den > 0.f ? Mu + log2f(den) : -INFINITY;
    }
  }
  if (PERSIST) asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));      // merge area reused by the next item
  }
  if (g_vp_ts) { asm volatile("bar.sync 1, %0;" :: "n"(32 * NW)); if (threadIdx.x == 0) g_vp_ts[3 * lbid + 1] = gtimer(); }
}

__global__ void vp6_combine(const float* __restrict__ WO, const float* __restrict__ WL, __nv_bfloat16* __restrict__ Out, int splits) {
  const size_t head = blockIdx.x; const int d = threadIdx.x;
  float M = -INFINITY;
  for (int s = 0; s < splits; ++s) M = fmaxf(M, WL[head * splits + s]);
  const float Mu = M == -INFINITY ? 0.f : M;
  float num = 0.f, den = 0.f;
  for (int s = 0; s < splits; ++s) { const float f = exp2f(WL[head * splits + s] - Mu); num += f * WO[(head * splits + s) * D + d]; den += f; }
  Out[head * D + d] = __float2bfloat16(den > 0.f ? num / den : 0.f);
}

#include <map>
#include <tuple>
// tensor maps over the [rows, hk*128] bf16 view of a KV pool, box [BN, 64], SWIZZLE_128B (cached per pool and BN)
#include <cstdlib>
// VP_V6_L2PROMO = 0 none / 1 64B / 2 128B / 3 256B (default 0: 256B promotion re-requests the other half of a
// 256-B head row that the second 128-B box fetches anyway, +25% L2 read sectors, ncu job 850676)
static CUtensorMapL2promotion l2promo() {
  const char* e = getenv("VP_V6_L2PROMO"); int v = e ? atoi(e) : 0;
  return v == 0 ? CU_TENSOR_MAP_L2_PROMOTION_NONE : v == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B :
         v == 2 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}
static int g_map_err = 0;
static CUtensorMap make_map3(const void* base, long long rows, int hk, int bn) {
  static std::map<std::tuple<const void*, long long, int, int>, CUtensorMap> cache;
  auto key = std::make_tuple(base, rows, hk, bn);
  auto it = cache.find(key); if (it != cache.end()) return it->second;
  CUtensorMap m;
  cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)2 * hk};
  cuuint64_t strides[2] = {(cuuint64_t)hk * D * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)bn, 2}, es[3] = {1, 1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base), dims, strides, box, es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, l2promo(), CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) g_map_err = (int)r;
  cache[key] = m; return m;
}
static CUtensorMap make_map(const void* base, long long rows, int hk, int bn) {
  static std::map<std::tuple<const void*, long long, int, int>, CUtensorMap> cache;
  auto key = std::make_tuple(base, rows, hk, bn);
  auto it = cache.find(key); if (it != cache.end()) return it->second;
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)hk * D, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)hk * D * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)bn}, es[2] = {1, 1};
  cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, l2promo(),
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  cache[key] = m; return m;
}

template <int NW, int STAGES, bool TMA, int J = 1, bool KVS = false, bool PERSIST = false, bool B3 = false>
static int launch(const void* q, const void* k, const void* v, const int* pt, const int* sl, void* out, float* wo, float* wl,
                  int bs, int hq, int hk, int ldpt, int page, int splits, float scale_log2, long long rows, cudaStream_t st,
                  int pgrid = 0, int nocomp = 0, int skiprs = 0, int mi = 0, int ptpre = 0) {
  constexpr int BN = 16 * NW * J;
  constexpr int TILEB = TMA ? BN * ROWB : BN * ROWS;
  constexpr bool ALIAS = !PERSIST && (size_t)NW * (2 + D) * GQA * 4 <= 2 * (size_t)STAGES * TILEB;
  size_t smem = 1024 + 2 * (size_t)STAGES * TILEB + (ALIAS ? 0 : (size_t)NW * (2 + D) * GQA * sizeof(float));
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(vp6_kernel<NW, STAGES, TMA, J, KVS, PERSIST, B3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); attr = true; }
  CUtensorMap mk = {}, mv = {};
  if (TMA) {
    if (B3) { mk = make_map3(k, rows, hk, BN); mv = make_map3(v, rows, hk, BN); if (g_map_err) return 1000 + g_map_err; }
    else { mk = make_map(k, rows, hk, BN); mv = make_map(v, rows, hk, BN); }
  }
  dim3 grid = PERSIST ? dim3(min(pgrid > 0 ? pgrid : 1, hk * bs * splits)) : dim3(hk, bs, splits);
  vp6_kernel<NW, STAGES, TMA, J, KVS, PERSIST, B3><<<grid, 32 * (NW + 1), smem, st>>>(mk, mv, (const __nv_bfloat16*)q, (const char*)k, (const char*)v, pt, sl,
      (__nv_bfloat16*)out, wo, wl, hq, hk, ldpt, page, splits, scale_log2, bs, nocomp, skiprs, mi, ptpre);
  if (splits > 1) vp6_combine<<<bs * hq, D, 0, st>>>(wo, wl, (__nv_bfloat16*)out, splits);
  return (int)cudaGetLastError();
}

// cfg = TMA * 1000 + NW * 100 + STAGES  (BLOCK_N = 16 * NW); rows = number of token rows in the pool (pages * page)
extern "C" int vp6_decode(unsigned long long q, unsigned long long k, unsigned long long v, unsigned long long pt,
                          unsigned long long sl, unsigned long long out, unsigned long long wo, unsigned long long wl,
                          int bs, int hq, int hk, int ldpt, int page, int splits, float scale_log2, int cfg,
                          unsigned long long stream, long long rows) {
  if (hq != hk * GQA) return -1;
  auto Q = (const void*)q; auto Kp = (const void*)k; auto Vp = (const void*)v;
  auto P = (const int*)pt; auto S = (const int*)sl; auto O = (void*)out; auto st = (cudaStream_t)stream;
  switch (cfg) {
#define C(nw, stg) case nw * 100 + stg: return launch<nw, stg, false>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st); \
                   case 1000 + nw * 100 + stg: return launch<nw, stg, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st);
    C(2, 2) C(2, 3) C(2, 4) C(2, 6) C(2, 8) C(4, 2) C(4, 3) C(4, 4) C(4, 6) C(8, 2)
#undef C
    // 2 x 16-key sub-blocks per consumer warp (one softmax / rescale per 32 keys): cfg 11000 + NW * 100 + STAGES
#define C2(nw, stg) case 11000 + nw * 100 + stg: return launch<nw, stg, true, 2>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st);
    C2(1, 2) C2(1, 3) C2(1, 4) C2(2, 2) C2(2, 3) C2(4, 2)
#undef C2
    default: return -2;
  }
}

// vp6_decode2: cfg as above (TMA configs only) plus flags: 1 = KVS (separate K / V mbarriers), 4 = B3 (one 3-D box per
// K / V tile; not with PERSIST), 2 = PERSIST with
// pgrid CTAs (the caller passes partition SMs x CTAs per SM). Persistent configs keep the merge area separate.
extern "C" int vp6_decode2(unsigned long long q, unsigned long long k, unsigned long long v, unsigned long long pt,
                           unsigned long long sl, unsigned long long out, unsigned long long wo, unsigned long long wl,
                           int bs, int hq, int hk, int ldpt, int page, int splits, float scale_log2, int cfg,
                           unsigned long long stream, long long rows, int flags, int pgrid) {
  if (hq != hk * GQA) return -1;
  auto Q = (const void*)q; auto Kp = (const void*)k; auto Vp = (const void*)v;
  auto P = (const int*)pt; auto S = (const int*)sl; auto O = (void*)out; auto st = (cudaStream_t)stream;
  const int key = cfg * 10 + (flags & 7); const int nc = (flags & 8) ? 1 : 0, sk = (flags & 16) ? 1 : 0, mi = (flags & 32) ? 1 : 0, pp = (flags & 64) ? 1 : 0;
  switch (key) {
#define C3(c, nw, stg, j) \
    case c * 10 + 0: return launch<nw, stg, true, j, false, false>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid, nc, sk, mi, pp); \
    case c * 10 + 1: return launch<nw, stg, true, j, true, false>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid, nc, sk, mi, pp); \
    case c * 10 + 2: return launch<nw, stg, true, j, false, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid, nc, sk, mi, pp); \
    case c * 10 + 3: return launch<nw, stg, true, j, true, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid, nc, sk, mi, pp); \
    case c * 10 + 4: return launch<nw, stg, true, j, false, false, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid, nc, sk, mi, pp); \
    case c * 10 + 5: return launch<nw, stg, true, j, true, false, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid, nc, sk, mi, pp); \
    case c * 10 + 6: return launch<nw, stg, true, j, false, true, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid, nc, sk, mi, pp); \
    case c * 10 + 7: return launch<nw, stg, true, j, true, true, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid, nc, sk, mi, pp);
    C3(1402, 4, 2, 1) C3(1403, 4, 3, 1) C3(1202, 2, 2, 1) C3(1203, 2, 3, 1) C3(1204, 2, 4, 1) C3(11202, 2, 2, 2) C3(11203, 2, 3, 2)
    C3(1802, 8, 2, 1) C3(1803, 8, 3, 1) C3(11402, 4, 2, 2) C3(11403, 4, 3, 2) C3(11102, 1, 2, 2) C3(11103, 1, 3, 2)
#undef C3
    default: return -2;
  }
}

// ======================================================================================================================
// vp7: "all heads" decode attention. One work item = (request, split): the CTA reads whole 1-KB token rows (all HK
// kv heads, K and V) with ONE 3-D TMA box per K tile and one per V tile -- dims (64 elems, rows, 2*HK half-heads),
// box (64, BN, 2*HK) = BN x 1 KB contiguous rows -> smem [2*HK][BN][64] swizzled (X3 cont. 10: per-CTA bulk-op rate
// is capped, and v6's 256-of-1024-B strided rows cap its loader at 83-88 GB/s/SM).
// Consumers: HK groups x NWG warps; group h = kv head h (its 8 q heads are the MMA N), warp sub of the group takes
// keys [16*sub, 16*sub+16) of every tile (BN = 16*NWG). Producer: warp HK*NWG. K and V on separate full barriers.
// PERSIST: grid < items, each CTA walks items blockIdx.x, +gridDim.x, ... with the ring running across items.
// SKIPRS: skip the O rescale when no row max changed in this tile (warp-uniform, exact: the factor would be 1.0f).
template <int HKT, int NWG, int STAGES, bool PERSIST, bool SKIPRS>
__global__ void __launch_bounds__(32 * (HKT * NWG + 1))
vp7_kernel(const __grid_constant__ CUtensorMap mapK, const __grid_constant__ CUtensorMap mapV,
           const __nv_bfloat16* __restrict__ Q, const int* __restrict__ PT, const int* __restrict__ SL,
           __nv_bfloat16* __restrict__ Out, float* __restrict__ WO, float* __restrict__ WL,
           int ldpt, int page, int splits, float scale_log2, int bs, int nocomp) {
  constexpr int NCW = HKT * NWG, BN = 16 * NWG, HQ = HKT * GQA;
  constexpr int TILEB = BN * HKT * ROWB;                           // bytes of one K (or V) stage: BN rows x HK heads
  extern __shared__ __align__(128) unsigned char sm[];
  uint64_t* full = (uint64_t*)sm; uint64_t* empty = full + STAGES; uint64_t* fullv = empty + STAGES;
  unsigned char* kbuf = sm + 1024;
  unsigned char* vbuf = kbuf + (size_t)STAGES * TILEB;
  constexpr bool ALIAS = !PERSIST && (size_t)NCW * (2 + D) * GQA * 4 <= 2 * (size_t)STAGES * TILEB;
  float* mrg = ALIAS ? (float*)kbuf : (float*)(vbuf + (size_t)STAGES * TILEB);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nitems = bs * splits;
  const int w0 = blockIdx.x, wstep = PERSIST ? (int)gridDim.x : nitems;
  auto item = [&](int w, int& b, int& sp, int& t0, int& ntile, int& seqlen) {
    b = w % bs; sp = w / bs;
    seqlen = SL[b];
    const int ntile_all = (seqlen + BN - 1) / BN, per = (ntile_all + splits - 1) / splits;
    t0 = sp * per; ntile = max(0, min(ntile_all, t0 + per) - t0);
  };
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&fullv[s], 1); mbar_init(&empty[s], NCW); }
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (warp == NCW) {   // ---------------- producer
    int it = 0;
    for (int w = w0; w < nitems; w += wstep) {
      int b, sp, t0, ntile, seqlen; item(w, b, sp, t0, ntile, seqlen);
      for (int i = 0; i < ntile; ++i, ++it) {
        const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        if (lane == 0) {
          const int n0 = (t0 + i) * BN;
          const int pg = PT[(size_t)b * ldpt + n0 / page];
          const int y = pg * page + (n0 % page);
          mbar_expect_tx(&full[s], (uint32_t)TILEB); mbar_expect_tx(&fullv[s], (uint32_t)TILEB);
          tma3d(kbuf + (size_t)s * TILEB, &mapK, 0, y, 0, &full[s]);
          tma3d(vbuf + (size_t)s * TILEB, &mapV, 0, y, 0, &fullv[s]);
        }
        __syncwarp();
      }
    }
    return;
  }
  // ---------------- consumers: warp -> (head h, sub)
  const int h = warp / NWG, sub = warp % NWG;
  const int g = lane >> 2, t = lane & 3, mi = lane >> 3, ri = lane & 7;
  int it = 0;
  for (int w = w0; w < nitems; w += wstep) {
    int b, sp, t0, ntile, seqlen; item(w, b, sp, t0, ntile, seqlen);
    uint32_t qb[8][2];
    const __nv_bfloat16* qrow = Q + ((size_t)b * HQ + (size_t)h * GQA + g) * D;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      qb[kk][0] = *reinterpret_cast<const uint32_t*>(qrow + kk * 16 + 2 * t);
      qb[kk][1] = *reinterpret_cast<const uint32_t*>(qrow + kk * 16 + 2 * t + 8);
    }
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    for (int i = 0; i < ntile; ++i, ++it) {
      const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
      mbar_wait(&full[s], ph);
      if (nocomp) { mbar_wait(&fullv[s], ph); __syncwarp(); if (lane == 0) mbar_arrive(&empty[s]); continue; }
      const uint32_t kst = s32(kbuf + (size_t)s * TILEB), vst = s32(vbuf + (size_t)s * TILEB);
      // (row r of the tile, 16-B chunk c of head h's 256-B row): half-head line (2h + c/8)*BN + r, 128-B swizzle
      auto addr = [&](uint32_t st, int r, int c) -> uint32_t {
        return st + (uint32_t)(((2 * h + (c >> 3)) * BN + r) * 128 + (((c & 7) ^ (r & 7)) << 4));
      };
      const int key0 = sub * 16;
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      const int krow = key0 + ri + (mi & 1) * 8, kch = mi >> 1;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        uint32_t a0, a1, a2, a3; ldsm_x4(a0, a1, a2, a3, addr(kst, krow, 2 * kk + kch));
        mma16816(sc, a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
      }
      const int kbase = (t0 + i) * BN + key0;
      const bool v0 = kbase + g < seqlen, v1 = kbase + g + 8 < seqlen;
      const float s0 = v0 ? sc[0] * scale_log2 : -INFINITY, s1 = v0 ? sc[1] * scale_log2 : -INFINITY;
      const float s2 = v1 ? sc[2] * scale_log2 : -INFINITY, s3 = v1 ? sc[3] * scale_log2 : -INFINITY;
      float mx0 = fmaxf(s0, s2), mx1 = fmaxf(s1, s3);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
      const float mn0 = fmaxf(m[0], mx0), mn1 = fmaxf(m[1], mx1);
      const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
      const bool same = (mn0 == m[0]) && (mn1 == m[1]);             // per lane: this lane's two head columns
      const float al0 = exp2f(m[0] - mu0), al1 = exp2f(m[1] - mu1);
      const float p0 = exp2f(s0 - mu0), p1 = exp2f(s1 - mu1), p2 = exp2f(s2 - mu0), p3 = exp2f(s3 - mu1);
      m[0] = mn0; m[1] = mn1;
      if (!SKIPRS || !__all_sync(0xffffffffu, same)) {
        l[0] *= al0; l[1] *= al1;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) { acc[dt][0] *= al0; acc[dt][1] *= al1; acc[dt][2] *= al0; acc[dt][3] *= al1; }
      }
      l[0] += p0 + p2; l[1] += p1 + p3;
      const uint32_t pb0 = movt(pack_bf16(p0, p1)), pb1 = movt(pack_bf16(p2, p3));
      mbar_wait(&fullv[s], ph);
      const int vrow = key0 + ri + (mi >> 1) * 8, vch = mi & 1;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        uint32_t a0, a1, a2, a3; ldsm_x4_t(a0, a1, a2, a3, addr(vst, vrow, 2 * dt + vch));
        mma16816(acc[dt], a0, a1, a2, a3, pb0, pb1);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) { l[0] += __shfl_xor_sync(0xffffffffu, l[0], o); l[1] += __shfl_xor_sync(0xffffffffu, l[1], o); }
    if (ALIAS) asm volatile("bar.sync 1, %0;" :: "n"(32 * NCW));
    float* mw = mrg + (size_t)warp * (2 + D) * GQA;
    if (g == 0) { mw[2 * t] = m[0]; mw[2 * t + 1] = m[1]; mw[GQA + 2 * t] = l[0]; mw[GQA + 2 * t + 1] = l[1]; }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      float* o = mw + 2 * GQA;
      o[(dt * 16 + g) * GQA + 2 * t] = acc[dt][0]; o[(dt * 16 + g) * GQA + 2 * t + 1] = acc[dt][1];
      o[(dt * 16 + g + 8) * GQA + 2 * t] = acc[dt][2]; o[(dt * 16 + g + 8) * GQA + 2 * t + 1] = acc[dt][3];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NCW));
    // merge the NWG warps of each head: thread idx -> (head, d, q head)
    for (int idx = threadIdx.x; idx < HKT * D * GQA; idx += 32 * NCW) {
      const int hh = idx / (D * GQA), d = (idx / GQA) % D, qh = idx % GQA;
      float M = -INFINITY;
      for (int ww = 0; ww < NWG; ++ww) M = fmaxf(M, mrg[(size_t)(hh * NWG + ww) * (2 + D) * GQA + qh]);
      const float Mu = M == -INFINITY ? 0.f : M;
      float num = 0.f, den = 0.f;
      for (int ww = 0; ww < NWG; ++ww) {
        const float* m2 = mrg + (size_t)(hh * NWG + ww) * (2 + D) * GQA;
        const float f = exp2f(m2[qh] - Mu);
        num += f * m2[2 * GQA + d * GQA + qh]; den += f * m2[GQA + qh];
      }
      const size_t head = (size_t)b * HQ + (size_t)hh * GQA + qh;
      if (splits == 1) Out[head * D + d] = __float2bfloat16(den > 0.f ? num / den : 0.f);
      else {
        WO[(head * splits + sp) * D + d] = den > 0.f ? num / den : 0.f;
        if (d == 0) WL[head * splits + sp] = den > 0.f ? Mu + log2f(den) : -INFINITY;
      }
    }
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NCW));
  }
}

static CUtensorMap make_map_rows(const void* base, long long rows, int hk, int bn) {
  static std::map<std::tuple<const void*, long long, int, int>, CUtensorMap> cache;
  auto key = std::make_tuple(base, rows, hk, bn);
  auto it = cache.find(key); if (it != cache.end()) return it->second;
  CUtensorMap m;
  cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)2 * hk};
  cuuint64_t strides[2] = {(cuuint64_t)hk * D * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)bn, (cuuint32_t)(2 * hk)}, es[3] = {1, 1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base), dims, strides, box, es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, l2promo(), CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) g_map_err = (int)r;
  cache[key] = m; return m;
}

template <int HKT, int NWG, int STAGES, bool PERSIST, bool SKIPRS>
static int launch7(const void* q, const void* k, const void* v, const int* pt, const int* sl, void* out, float* wo, float* wl,
                   int bs, int ldpt, int page, int splits, float scale_log2, long long rows, cudaStream_t st, int pgrid, int nocomp) {
  constexpr int NCW = HKT * NWG, BN = 16 * NWG, TILEB = BN * HKT * ROWB;
  constexpr bool ALIAS = !PERSIST && (size_t)NCW * (2 + D) * GQA * 4 <= 2 * (size_t)STAGES * TILEB;
  size_t smem = 1024 + 2 * (size_t)STAGES * TILEB + (ALIAS ? 0 : (size_t)NCW * (2 + D) * GQA * sizeof(float));
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(vp7_kernel<HKT, NWG, STAGES, PERSIST, SKIPRS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 3000;
    attr = true;
  }
  CUtensorMap mk = make_map_rows(k, rows, HKT, BN), mv = make_map_rows(v, rows, HKT, BN);
  if (g_map_err) return 1000 + g_map_err;
  const int items = bs * splits;
  dim3 grid(PERSIST ? min(pgrid > 0 ? pgrid : 1, items) : items);
  vp7_kernel<HKT, NWG, STAGES, PERSIST, SKIPRS><<<grid, 32 * (NCW + 1), smem, st>>>(mk, mv, (const __nv_bfloat16*)q, pt, sl,
      (__nv_bfloat16*)out, wo, wl, ldpt, page, splits, scale_log2, bs, nocomp);
  if (splits > 1) vp6_combine<<<bs * HKT * GQA, D, 0, st>>>(wo, wl, (__nv_bfloat16*)out, splits);
  return (int)cudaGetLastError();
}

// vp7_decode: cfg = NWG * 10 + STAGES (BN = 16*NWG); flags: 2 = PERSIST (pgrid CTAs), 8 = no-compute diagnostic,
// 16 = SKIPRS. HK must be 4 (Qwen3-30B-A3B: 32 q / 4 kv heads), GQA 8.
extern "C" int vp7_decode(unsigned long long q, unsigned long long k, unsigned long long v, unsigned long long pt,
                          unsigned long long sl, unsigned long long out, unsigned long long wo, unsigned long long wl,
                          int bs, int hq, int hk, int ldpt, int page, int splits, float scale_log2, int cfg,
                          unsigned long long stream, long long rows, int flags, int pgrid) {
  if (hk != 4 || hq != hk * GQA) return -1;
  auto Q = (const void*)q; auto Kp = (const void*)k; auto Vp = (const void*)v;
  auto P = (const int*)pt; auto S = (const int*)sl; auto O = (void*)out; auto st = (cudaStream_t)stream;
  const int nc = (flags & 8) ? 1 : 0, key = cfg * 10 + ((flags & 2) ? 1 : 0) + ((flags & 16) ? 2 : 0);
  switch (key) {
#define C7(nwg, stg) \
    case (nwg * 10 + stg) * 10 + 0: return launch7<4, nwg, stg, false, false>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, ldpt, page, splits, scale_log2, rows, st, pgrid, nc); \
    case (nwg * 10 + stg) * 10 + 1: return launch7<4, nwg, stg, true, false>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, ldpt, page, splits, scale_log2, rows, st, pgrid, nc); \
    case (nwg * 10 + stg) * 10 + 2: return launch7<4, nwg, stg, false, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, ldpt, page, splits, scale_log2, rows, st, pgrid, nc); \
    case (nwg * 10 + stg) * 10 + 3: return launch7<4, nwg, stg, true, true>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, ldpt, page, splits, scale_log2, rows, st, pgrid, nc);
    C7(1, 2) C7(1, 3) C7(1, 4) C7(1, 6) C7(2, 2) C7(2, 3)
#undef C7
    default: return -2;
  }
}

// ======================================================================================================================
// vp8 (X3 item 5, registers as landing space): K is loaded by the consumer warps themselves with 16-B LDGs straight into
// MMA A-fragment registers (each warp is an independent request stream; one tile ahead, double-buffered), V still comes
// by 2-D TMA into a STAGES-deep smem ring (V-only stages are half the size, so the ring is twice as deep).
// Register layout trick: the head dim is permuted identically in K and Q (dot products are permutation invariant):
// lane (g, t) holds logical k {2t,2t+1,2t+8,2t+9} of every 16-wide k block kk; logical (kk, j) of lane t = physical dim
// 32t + 4kk + j, so a lane's K data for a row is the contiguous 64 B [64t, 64t+64) of the 256-B head row (4 x LDG.128).
template <int NW, int STAGES, int MINB>
__global__ void __launch_bounds__(32 * (NW + 1), MINB)
vp8_kernel(const __grid_constant__ CUtensorMap mapV, const __nv_bfloat16* __restrict__ Q, const char* __restrict__ K,
           const int* __restrict__ PT, const int* __restrict__ SL, __nv_bfloat16* __restrict__ Out,
           float* __restrict__ WO, float* __restrict__ WL, int hq, int hk, int ldpt, int page, int splits, float scale_log2, int bs) {
  constexpr int BN = 16 * NW, TILEB = BN * ROWB;
  extern __shared__ __align__(128) unsigned char sm[];
  uint64_t* full = (uint64_t*)sm; uint64_t* empty = full + STAGES;
  unsigned char* vbuf = sm + 1024;
  constexpr bool ALIAS = (size_t)NW * (2 + D) * GQA * 4 <= (size_t)STAGES * TILEB;
  float* mrg = ALIAS ? (float*)vbuf : (float*)(vbuf + (size_t)STAGES * TILEB);
  const int h = blockIdx.x, b = blockIdx.y, sp = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int seqlen = SL[b];
  const int ntile_all = (seqlen + BN - 1) / BN, per = (ntile_all + splits - 1) / splits;
  const int t0 = sp * per, ntile = max(0, min(ntile_all, t0 + per) - t0);
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (warp == NW) {   // producer: V only
    for (int i = 0; i < ntile; ++i) {
      const int s = i % STAGES; const uint32_t ph = (i / STAGES) & 1;
      mbar_wait(&empty[s], ph ^ 1);
      if (lane == 0) {
        const int n0 = (t0 + i) * BN;
        const int y = PT[(size_t)b * ldpt + n0 / page] * page + (n0 % page);
        mbar_expect_tx(&full[s], (uint32_t)TILEB);
        for (int hf = 0; hf < 2; ++hf) tma2d(vbuf + (size_t)s * TILEB + hf * BN * 128, &mapV, h * D + hf * 64, y, &full[s]);
      }
      __syncwarp();
    }
    return;
  }
  const int g = lane >> 2, t = lane & 3, mi = lane >> 3, ri = lane & 7;
  const size_t rowpitch = (size_t)hk * ROWB;
  // Q^T B fragments in the permuted dim order: b0 = Q[g][32t + 4kk + 0..1], b1 = Q[g][32t + 4kk + 2..3]
  uint32_t qb[8][2];
  {
    const uint32_t* qr = reinterpret_cast<const uint32_t*>(Q + ((size_t)b * hq + (size_t)h * GQA + g) * D + 32 * t);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) { qb[kk][0] = qr[2 * kk]; qb[kk][1] = qr[2 * kk + 1]; }
  }
  // K rows of this warp's keys g and g+8 of tile i: 4 x uint4 each = physical dims [32t, 32t+32)
  auto kload = [&](int i, uint4 (&kr)[2][4]) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int n = (t0 + i) * BN + warp * 16 + g + 8 * hr;
      const int nn = n < seqlen ? n : (seqlen - 1);                   // masked later; keep the address valid
      const size_t row = (size_t)PT[(size_t)b * ldpt + nn / page] * page + (nn % page);
      const uint4* src = reinterpret_cast<const uint4*>(K + row * rowpitch + (size_t)h * ROWB + 64 * t);
#pragma unroll
      for (int u = 0; u < 4; ++u) kr[hr][u] = __ldg(src + u);
    }
  };
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  uint4 kc[2][4], kn[2][4];
  if (ntile > 0) kload(0, kc);
  for (int i = 0; i < ntile; ++i) {
    const int s = i % STAGES; const uint32_t ph = (i / STAGES) & 1;
    if (i + 1 < ntile) kload(i + 1, kn);                              // next tile's K in flight during this tile
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&kc[0][kk >> 1]);
      const uint32_t* r1 = reinterpret_cast<const uint32_t*>(&kc[1][kk >> 1]);
      const int o = (kk & 1) * 2;
      mma16816(sc, r0[o], r1[o], r0[o + 1], r1[o + 1], qb[kk][0], qb[kk][1]);
    }
    const int kbase = (t0 + i) * BN + warp * 16;
    const bool v0 = kbase + g < seqlen, v1 = kbase + g + 8 < seqlen;
    const float s0 = v0 ? sc[0] * scale_log2 : -INFINITY, s1 = v0 ? sc[1] * scale_log2 : -INFINITY;
    const float s2 = v1 ? sc[2] * scale_log2 : -INFINITY, s3 = v1 ? sc[3] * scale_log2 : -INFINITY;
    float mx0 = fmaxf(s0, s2), mx1 = fmaxf(s1, s3);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
    const float mn0 = fmaxf(m[0], mx0), mn1 = fmaxf(m[1], mx1);
    const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
    const float al0 = exp2f(m[0] - mu0), al1 = exp2f(m[1] - mu1);
    const float p0 = exp2f(s0 - mu0), p1 = exp2f(s1 - mu1), p2 = exp2f(s2 - mu0), p3 = exp2f(s3 - mu1);
    l[0] = l[0] * al0 + p0 + p2; l[1] = l[1] * al1 + p1 + p3;
    m[0] = mn0; m[1] = mn1;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) { acc[dt][0] *= al0; acc[dt][1] *= al1; acc[dt][2] *= al0; acc[dt][3] *= al1; }
    const uint32_t pb0 = movt(pack_bf16(p0, p1)), pb1 = movt(pack_bf16(p2, p3));
    mbar_wait(&full[s], ph);
    const uint32_t vst = s32(vbuf + (size_t)s * TILEB);
    const int vrow = warp * 16 + ri + (mi >> 1) * 8, vch = mi & 1;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      const int c = 2 * dt + vch;
      uint32_t a0, a1, a2, a3;
      ldsm_x4_t(a0, a1, a2, a3, vst + (uint32_t)((c >> 3) * BN * 128 + vrow * 128 + (((c & 7) ^ (vrow & 7)) << 4)));
      mma16816(acc[dt], a0, a1, a2, a3, pb0, pb1);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
#pragma unroll
    for (int hr = 0; hr < 2; ++hr)
#pragma unroll
      for (int u = 0; u < 4; ++u) kc[hr][u] = kn[hr][u];
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) { l[0] += __shfl_xor_sync(0xffffffffu, l[0], o); l[1] += __shfl_xor_sync(0xffffffffu, l[1], o); }
  if (ALIAS) asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
  float* mw = mrg + (size_t)warp * (2 + D) * GQA;
  if (g == 0) { mw[2 * t] = m[0]; mw[2 * t + 1] = m[1]; mw[GQA + 2 * t] = l[0]; mw[GQA + 2 * t + 1] = l[1]; }
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    float* o = mw + 2 * GQA;
    o[(dt * 16 + g) * GQA + 2 * t] = acc[dt][0]; o[(dt * 16 + g) * GQA + 2 * t + 1] = acc[dt][1];
    o[(dt * 16 + g + 8) * GQA + 2 * t] = acc[dt][2]; o[(dt * 16 + g + 8) * GQA + 2 * t + 1] = acc[dt][3];
  }
  asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
  for (int idx = threadIdx.x; idx < D * GQA; idx += 32 * NW) {
    const int d = idx / GQA, hh = idx % GQA;
    float M = -INFINITY;
    for (int w = 0; w < NW; ++w) M = fmaxf(M, mrg[(size_t)w * (2 + D) * GQA + hh]);
    const float Mu = M == -INFINITY ? 0.f : M;
    float num = 0.f, den = 0.f;
    for (int w = 0; w < NW; ++w) {
      const float* m2 = mrg + (size_t)w * (2 + D) * GQA;
      const float f = exp2f(m2[hh] - Mu);
      num += f * m2[2 * GQA + d * GQA + hh]; den += f * m2[GQA + hh];
    }
    const size_t head = (size_t)b * hq + (size_t)h * GQA + hh;
    if (splits == 1) Out[head * D + d] = __float2bfloat16(den > 0.f ? num / den : 0.f);
    else {
      WO[(head * splits + sp) * D + d] = den > 0.f ? num / den : 0.f;
      if (d == 0) WL[head * splits + sp] = den > 0.f ? Mu + log2f(den) : -INFINITY;
    }
  }
}

template <int NW, int STAGES, int MINB>
static int launch8(const void* q, const void* k, const void* v, const int* pt, const int* sl, void* out, float* wo, float* wl,
                   int bs, int hq, int hk, int ldpt, int page, int splits, float scale_log2, long long rows, cudaStream_t st) {
  constexpr int BN = 16 * NW, TILEB = BN * ROWB;
  constexpr bool ALIAS = (size_t)NW * (2 + D) * GQA * 4 <= (size_t)STAGES * TILEB;
  size_t smem = 1024 + (size_t)STAGES * TILEB + (ALIAS ? 0 : (size_t)NW * (2 + D) * GQA * sizeof(float));
  static bool attr = false;
  if (!attr) { if (cudaFuncSetAttribute(vp8_kernel<NW, STAGES, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 3000; attr = true; }
  CUtensorMap mv = make_map(v, rows, hk, BN);
  dim3 grid(hk, bs, splits);
  vp8_kernel<NW, STAGES, MINB><<<grid, 32 * (NW + 1), smem, st>>>(mv, (const __nv_bfloat16*)q, (const char*)k, pt, sl,
      (__nv_bfloat16*)out, wo, wl, hq, hk, ldpt, page, splits, scale_log2, bs);
  if (splits > 1) vp6_combine<<<bs * hq, D, 0, st>>>(wo, wl, (__nv_bfloat16*)out, splits);
  return (int)cudaGetLastError();
}

// vp8_decode: cfg = MINB * 1000 + NW * 100 + STAGES (BN = 16*NW; MINB = __launch_bounds__ min blocks per SM)
extern "C" int vp8_decode(unsigned long long q, unsigned long long k, unsigned long long v, unsigned long long pt,
                          unsigned long long sl, unsigned long long out, unsigned long long wo, unsigned long long wl,
                          int bs, int hq, int hk, int ldpt, int page, int splits, float scale_log2, int cfg,
                          unsigned long long stream, long long rows) {
  if (hq != hk * GQA) return -1;
  auto Q = (const void*)q; auto Kp = (const void*)k; auto Vp = (const void*)v;
  auto P = (const int*)pt; auto S = (const int*)sl; auto O = (void*)out; auto st = (cudaStream_t)stream;
  switch (cfg) {
#define C8(mb, nw, stg) case mb * 1000 + nw * 100 + stg: return launch8<nw, stg, mb>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st);
    C8(1, 4, 2) C8(1, 4, 4) C8(3, 4, 4) C8(3, 4, 3) C8(4, 4, 3) C8(1, 2, 4) C8(5, 2, 4) C8(6, 2, 3) C8(1, 8, 2) C8(2, 8, 2)
#undef C8
    default: return -2;
  }
}

// ======================================================================================================================
// vp9: v6 (2-D TMA boxes, K / V on separate full barriers, one kv head per item) as a PERSISTENT kernel with DYNAMIC
// work claiming, to remove the last-wave tail (X3 cont. 12: 512 CTAs on 120 slots = 4.27 waves, tail occupancy 20%).
// Work item = (kv head, request, split); the producer claims items with atomicAdd on ctr[0] (host zeroes it before
// every launch, cudaMemsetAsync -> graph-capturable) and tags every ring stage with (item, tile, ntile) in smem, so the
// consumers follow the producer's order without a second queue; the ring keeps running across items. Items with no
// tiles (seqlen 0 or an empty split) are finished by the producer warp itself (zeros / lse = -inf).
template <int NW, int STAGES, int J>
__global__ void __launch_bounds__(32 * (NW + 1))
vp9_kernel(const __grid_constant__ CUtensorMap mapK, const __grid_constant__ CUtensorMap mapV,
           const __nv_bfloat16* __restrict__ Q, const int* __restrict__ PT, const int* __restrict__ SL,
           __nv_bfloat16* __restrict__ Out, float* __restrict__ WO, float* __restrict__ WL, unsigned* __restrict__ ctr,
           int hq, int hk, int ldpt, int page, int splits, float scale_log2, int bs) {
  constexpr int BN = 16 * NW * J, TILEB = BN * ROWB;
  extern __shared__ __align__(128) unsigned char sm[];
  uint64_t* full = (uint64_t*)sm; uint64_t* empty = full + STAGES; uint64_t* fullv = empty + STAGES;
  int* meta = (int*)(fullv + STAGES);                                // [STAGES][2]: item, tile | ntile << 16
  unsigned char* kbuf = sm + 1024;
  unsigned char* vbuf = kbuf + (size_t)STAGES * TILEB;
  float* mrg = (float*)(vbuf + (size_t)STAGES * TILEB);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nitems = hk * bs * splits;
  auto item = [&](int w, int& h, int& b, int& sp, int& t0, int& ntile, int& seqlen) {
    h = w % hk; b = (w / hk) % bs; sp = w / (hk * bs);
    seqlen = SL[b];
    const int ntile_all = (seqlen + BN - 1) / BN, per = (ntile_all + splits - 1) / splits;
    t0 = sp * per; ntile = max(0, min(ntile_all, t0 + per) - t0);
  };
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&fullv[s], 1); mbar_init(&empty[s], NW); }
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (warp == NW) {   // ---------------- producer: claims items, streams their tiles, then posts a stop marker
    int it = 0;
    while (true) {
      int w = 0;
      if (lane == 0) w = (int)atomicAdd(ctr, 1u);
      w = __shfl_sync(0xffffffffu, w, 0);
      if (w >= nitems) break;
      int h, b, sp, t0, ntile, seqlen; item(w, h, b, sp, t0, ntile, seqlen);
      if (ntile == 0) {   // finish an empty item here
        for (int idx = lane; idx < GQA * D; idx += 32) {
          const size_t head = (size_t)b * hq + (size_t)h * GQA + idx / D;
          if (splits == 1) Out[head * D + idx % D] = __float2bfloat16(0.f);
          else { WO[(head * splits + sp) * D + idx % D] = 0.f; if (idx % D == 0) WL[head * splits + sp] = -INFINITY; }
        }
        continue;
      }
      for (int i = 0; i < ntile; ++i, ++it) {
        const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        if (lane == 0) {
          meta[2 * s] = w; meta[2 * s + 1] = i | (ntile << 16);
          const int n0 = (t0 + i) * BN;
          const int y = PT[(size_t)b * ldpt + n0 / page] * page + (n0 % page);
          mbar_expect_tx(&full[s], (uint32_t)TILEB); mbar_expect_tx(&fullv[s], (uint32_t)TILEB);
          for (int hf = 0; hf < 2; ++hf) tma2d(kbuf + (size_t)s * TILEB + hf * BN * 128, &mapK, h * D + hf * 64, y, &full[s]);
          for (int hf = 0; hf < 2; ++hf) tma2d(vbuf + (size_t)s * TILEB + hf * BN * 128, &mapV, h * D + hf * 64, y, &fullv[s]);
        }
        __syncwarp();
      }
    }
    // stop marker: one more stage with item = -1 (no TMA; arrive on both full barriers without tx)
    {
      const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
      mbar_wait(&empty[s], ph ^ 1);
      if (lane == 0) { meta[2 * s] = -1; mbar_arrive(&full[s]); mbar_arrive(&fullv[s]); }
    }
    return;
  }
  // ---------------- consumers
  const int g = lane >> 2, t = lane & 3, mi = lane >> 3, ri = lane & 7;
  uint32_t qb[8][2];
  float acc[8][4], m[2], l[2];
  int h = 0, b = 0, sp = 0, seqlen = 0, t0 = 0;
  for (int it = 0;; ++it) {
    const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
    mbar_wait(&full[s], ph);
    const int w = meta[2 * s];
    if (w < 0) break;
    const int ti = meta[2 * s + 1] & 0xffff, nt = meta[2 * s + 1] >> 16;
    if (ti == 0) {   // new item: its Q fragments and a fresh softmax state
      int ntile_; item(w, h, b, sp, t0, ntile_, seqlen);
      const __nv_bfloat16* qrow = Q + ((size_t)b * hq + (size_t)h * GQA + g) * D;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        qb[kk][0] = *reinterpret_cast<const uint32_t*>(qrow + kk * 16 + 2 * t);
        qb[kk][1] = *reinterpret_cast<const uint32_t*>(qrow + kk * 16 + 2 * t + 8);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
      m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f;
    }
    const int key0 = warp * 16 * J;
    const uint32_t kst = s32(kbuf + (size_t)s * TILEB), vst = s32(vbuf + (size_t)s * TILEB);
    auto addr = [&](uint32_t st, int r, int c) -> uint32_t { return st + (uint32_t)((c >> 3) * BN * 128 + r * 128 + (((c & 7) ^ (r & 7)) << 4)); };
    float sc[J][4];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
      const int krow = key0 + 16 * j + ri + (mi & 1) * 8, kch = mi >> 1;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        uint32_t a0, a1, a2, a3; ldsm_x4(a0, a1, a2, a3, addr(kst, krow, 2 * kk + kch));
        mma16816(sc[j], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
      }
    }
    const int kbase = (t0 + ti) * BN + key0;
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const bool v0 = kbase + 16 * j + g < seqlen, v1 = kbase + 16 * j + g + 8 < seqlen;
      sc[j][0] = v0 ? sc[j][0] * scale_log2 : -INFINITY; sc[j][1] = v0 ? sc[j][1] * scale_log2 : -INFINITY;
      sc[j][2] = v1 ? sc[j][2] * scale_log2 : -INFINITY; sc[j][3] = v1 ? sc[j][3] * scale_log2 : -INFINITY;
      mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][2])); mx1 = fmaxf(mx1, fmaxf(sc[j][1], sc[j][3]));
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
    const float mn0 = fmaxf(m[0], mx0), mn1 = fmaxf(m[1], mx1);
    const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
    const float al0 = exp2f(m[0] - mu0), al1 = exp2f(m[1] - mu1);
    l[0] *= al0; l[1] *= al1;
    uint32_t pb[J][2];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const float p0 = exp2f(sc[j][0] - mu0), p1 = exp2f(sc[j][1] - mu1), p2 = exp2f(sc[j][2] - mu0), p3 = exp2f(sc[j][3] - mu1);
      l[0] += p0 + p2; l[1] += p1 + p3;
      pb[j][0] = movt(pack_bf16(p0, p1)); pb[j][1] = movt(pack_bf16(p2, p3));
    }
    m[0] = mn0; m[1] = mn1;
    mbar_wait(&fullv[s], ph);
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) { acc[dt][0] *= al0; acc[dt][1] *= al1; acc[dt][2] *= al0; acc[dt][3] *= al1; }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt)
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int vrow = key0 + 16 * j + ri + (mi >> 1) * 8, vch = mi & 1;
        uint32_t a0, a1, a2, a3; ldsm_x4_t(a0, a1, a2, a3, addr(vst, vrow, 2 * dt + vch));
        mma16816(acc[dt], a0, a1, a2, a3, pb[j][0], pb[j][1]);
      }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    if (ti == nt - 1) {   // item done: merge the NW warps through smem (the ring keeps filling meanwhile)
      float lr0 = l[0], lr1 = l[1];
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) { lr0 += __shfl_xor_sync(0xffffffffu, lr0, o); lr1 += __shfl_xor_sync(0xffffffffu, lr1, o); }
      float* mw = mrg + (size_t)warp * (2 + D) * GQA;
      if (g == 0) { mw[2 * t] = m[0]; mw[2 * t + 1] = m[1]; mw[GQA + 2 * t] = lr0; mw[GQA + 2 * t + 1] = lr1; }
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        float* o = mw + 2 * GQA;
        o[(dt * 16 + g) * GQA + 2 * t] = acc[dt][0]; o[(dt * 16 + g) * GQA + 2 * t + 1] = acc[dt][1];
        o[(dt * 16 + g + 8) * GQA + 2 * t] = acc[dt][2]; o[(dt * 16 + g + 8) * GQA + 2 * t + 1] = acc[dt][3];
      }
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
      for (int idx = threadIdx.x; idx < D * GQA; idx += 32 * NW) {
        const int d = idx / GQA, hh = idx % GQA;
        float M = -INFINITY;
        for (int ww = 0; ww < NW; ++ww) M = fmaxf(M, mrg[(size_t)ww * (2 + D) * GQA + hh]);
        const float Mu = M == -INFINITY ? 0.f : M;
        float num = 0.f, den = 0.f;
        for (int ww = 0; ww < NW; ++ww) {
          const float* m2 = mrg + (size_t)ww * (2 + D) * GQA;
          const float f = exp2f(m2[hh] - Mu);
          num += f * m2[2 * GQA + d * GQA + hh]; den += f * m2[GQA + hh];
        }
        const size_t head = (size_t)b * hq + (size_t)h * GQA + hh;
        if (splits == 1) Out[head * D + d] = __float2bfloat16(den > 0.f ? num / den : 0.f);
        else {
          WO[(head * splits + sp) * D + d] = den > 0.f ? num / den : 0.f;
          if (d == 0) WL[head * splits + sp] = den > 0.f ? Mu + log2f(den) : -INFINITY;
        }
      }
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
    }
  }
}

template <int NW, int STAGES, int J>
static int launch9(const void* q, const void* k, const void* v, const int* pt, const int* sl, void* out, float* wo, float* wl,
                   unsigned* ctr, int bs, int hq, int hk, int ldpt, int page, int splits, float scale_log2, long long rows,
                   cudaStream_t st, int pgrid) {
  constexpr int BN = 16 * NW * J, TILEB = BN * ROWB;
  size_t smem = 1024 + 2 * (size_t)STAGES * TILEB + (size_t)NW * (2 + D) * GQA * sizeof(float);
  static bool attr = false;
  if (!attr) { if (cudaFuncSetAttribute(vp9_kernel<NW, STAGES, J>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 3000; attr = true; }
  CUtensorMap mk = make_map(k, rows, hk, BN), mv = make_map(v, rows, hk, BN);
  if (cudaMemsetAsync(ctr, 0, sizeof(unsigned), st) != cudaSuccess) return 3001;
  const int items = hk * bs * splits;
  vp9_kernel<NW, STAGES, J><<<dim3(min(pgrid > 0 ? pgrid : 1, items)), 32 * (NW + 1), smem, st>>>(mk, mv, (const __nv_bfloat16*)q, pt, sl,
      (__nv_bfloat16*)out, wo, wl, ctr, hq, hk, ldpt, page, splits, scale_log2, bs);
  if (splits > 1) vp6_combine<<<bs * hq, D, 0, st>>>(wo, wl, (__nv_bfloat16*)out, splits);
  return (int)cudaGetLastError();
}

// vp9_decode: cfg = J * 10000 + NW * 100 + STAGES; ctr = 4-byte device counter (zeroed in-stream per launch);
// pgrid = persistent CTAs (partition SMs x CTAs per SM).
extern "C" int vp9_decode(unsigned long long q, unsigned long long k, unsigned long long v, unsigned long long pt,
                          unsigned long long sl, unsigned long long out, unsigned long long wo, unsigned long long wl,
                          int bs, int hq, int hk, int ldpt, int page, int splits, float scale_log2, int cfg,
                          unsigned long long stream, long long rows, unsigned long long ctr, int pgrid) {
  if (hq != hk * GQA) return -1;
  auto Q = (const void*)q; auto Kp = (const void*)k; auto Vp = (const void*)v;
  auto P = (const int*)pt; auto S = (const int*)sl; auto O = (void*)out; auto st = (cudaStream_t)stream;
  switch (cfg) {
#define C9(j, nw, stg) case j * 10000 + nw * 100 + stg: return launch9<nw, stg, j>(Q, Kp, Vp, P, S, O, (float*)wo, (float*)wl, (unsigned*)ctr, bs, hq, hk, ldpt, page, splits, scale_log2, rows, st, pgrid);
    C9(1, 4, 2) C9(1, 2, 2) C9(1, 2, 3) C9(2, 2, 2) C9(2, 2, 3) C9(1, 4, 3) C9(2, 1, 3) C9(2, 1, 4)
#undef C9
    default: return -2;
  }
}
