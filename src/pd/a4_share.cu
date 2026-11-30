// a4_share.cu -- A4 feasibility microbench: can a decode CTA's weight tile be shared with prefill CTAs of the same
// MoE expert via TMA multicast, without decode waiting for prefill?  One MoE "layer" = the w13 GEMM of NE experts
// (W: NE x [1536 x 2048] FP8 e4m3, 3.15 MB per expert), decode MD rows / expert, prefill 128 rows / expert.
// Real FP8 tensor-core math (mma.sync m16n8k32 e4m3, fp32 accumulate, bf16 out); no block scales (noted in MEASURE).
// Work unit = (expert, 128-col n-tile): 16 K-tiles of [128 n x 128 k] = 16 KB, TMA 2D, 128B swizzle.
//
// Kernels
//   k_solo<MT>  : every CTA does MT*16 rows of each unit it owns (persistent, units b, b+grid, ...); loads its own W
//                 and A tiles.  Used for decode alone (MT=1), prefill alone (MT=8), mixed batch M (MT=9: 128 prefill
//                 + 8 decode rows + 8 pad), each on a green context or the whole GPU.
//   k_clu<MTP>  : cluster of 1+K CTAs. Rank 0 = decode CTA (16 rows), ranks 1..K = prefill CTAs (MTP*16 rows each,
//                 together >= 128 prefill rows) on the SAME units in the SAME order.  Rank 0's producer issues every
//                 W tile with .multicast::cluster to itself + the prefill ranks that asked for exactly that tile.
//     mode 0 ctl   : no multicast; prefill ranks load W themselves (same timing / L2 only).
//     mode 1 nowait: decode never waits. A prefill rank posts "I want tile seq" (its slot is free and armed); rank 0,
//                    when it issues seq, claims the request with a CAS and adds the rank to the mask.  If rank 0
//                    already passed seq, the prefill rank loads the tile itself.  A prefill rank that is AHEAD of
//                    rank 0 waits for it up to budget_ns, then cancels (CAS) and loads itself.
//     mode 2 lock  : rank 0 waits until every prefill rank asked for seq (decode coupled to prefill).
// Output CSV rows: arm,rep,dec_us,pre_us,span_us,mc_tiles,self_tiles,ok
// Build: nvcc -O3 -arch=sm_90a -std=c++17 a4_share.cu -lcuda -o a4_share
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <ctime>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define CD(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(e_, &s_); fprintf(stderr, "CU %s at %d: %s\n", #x, __LINE__, s_); exit(1); } } while (0)
typedef unsigned long long u64;
static const int BN = 128, BK = 128, NN = 1536, KK = 2048, NTN = NN / BN, KT = KK / BK, WT = BN * BK;   // WT = 16 KB
static const int MTMAX = 9, STG = ((WT + MTMAX * 16 * BK) + 1023) / 1024 * 1024;                     // stage bytes
static const unsigned CLAIM = 0x80000000u, CANCEL = 0x40000000u;

__device__ __forceinline__ unsigned s32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void bar_init(unsigned b, unsigned n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void bar_expect(unsigned b, unsigned tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void bar_arrive(unsigned b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void bar_wait(unsigned b, unsigned ph) {
  unsigned ok = 0;
  while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma2d(unsigned dst, const CUtensorMap* m, int x, int y, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(m), "r"(x), "r"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d_mc(unsigned dst, const CUtensorMap* m, int x, int y, unsigned bar, unsigned short mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(m), "r"(x), "r"(y), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ unsigned mapa(unsigned a, unsigned rank) { unsigned r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ unsigned rcas(unsigned a, unsigned cmp, unsigned v) { unsigned o; asm volatile("atom.relaxed.cluster.shared::cluster.cas.b32 %0, [%1], %2, %3;" : "=r"(o) : "r"(a), "r"(cmp), "r"(v) : "memory"); return o; }
__device__ __forceinline__ unsigned rexch(unsigned a, unsigned v) { unsigned o; asm volatile("atom.relaxed.cluster.shared::cluster.exch.b32 %0, [%1], %2;" : "=r"(o) : "r"(a), "r"(v) : "memory"); return o; }
// all handshake words use RELAXED cluster-scope ops: a release store per tile made the decode producer ~3x slower in
// the first smoke (891244). Exactly-once delivery does not depend on ordering: rank 0 claims a request with a CAS,
// a prefill rank cancels it with a CAS, and only the winner's path touches the slot.
__device__ __forceinline__ unsigned rld(unsigned a) { unsigned v; asm volatile("ld.relaxed.cluster.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void rst(unsigned a, unsigned v) { asm volatile("st.relaxed.cluster.shared::cluster.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ bool bar_test(unsigned b, unsigned ph) {
  unsigned ok; asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b), "r"(ph) : "memory"); return ok;
}
__device__ __forceinline__ unsigned lld(unsigned a) { unsigned v; asm volatile("ld.volatile.shared::cta.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ unsigned lcas(unsigned a, unsigned cmp, unsigned v) { unsigned o; asm volatile("atom.shared::cta.cas.b32 %0, [%1], %2, %3;" : "=r"(o) : "r"(a), "r"(cmp), "r"(v) : "memory"); return o; }
__device__ __forceinline__ unsigned csz0() { unsigned r; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void remote_arrive(unsigned a) { asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ unsigned crank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned cid() { unsigned r; asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned ncl() { unsigned r; asm volatile("mov.u32 %0, %%nclusterid.x;" : "=r"(r)); return r; }

__device__ __forceinline__ void ldsm4(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// release a slot after reading it with ldmatrix (generic proxy) before the producer's TMA (async proxy) overwrites it.
// 891333/891391: without the proxy fence, warp 0's last m-tiles occasionally read a slot that was already being
// refilled (only in k_clu<3>/<4>, the builds with register spills). A4_NOFENCE=1 at build time removes the fence.
__device__ __forceinline__ void release_slot(unsigned empty_bar, int lane) {
#ifndef A4_NOFENCE
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
  __syncwarp();
  if (lane == 0) bar_arrive(empty_bar);
}
// one 128-k tile: warp w covers n [32w, 32w+32) of the 128-col tile, all MT*16 rows. Tiles are 128 B rows, 128B swizzle.
template <int MT>
__device__ __forceinline__ void consume(unsigned wsm, unsigned asm_, float (&acc)[MT][4][4], int warp, int lane) {
  const int rr = lane & 7, mat = lane >> 3;
#pragma unroll
  for (int ks = 0; ks < BK / 32; ++ks) {
    unsigned b[4][2];
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const int n = warp * 32 + jj * 16 + (mat >> 1) * 8 + rr, ch = 2 * ks + (mat & 1);
      ldsm4(wsm + n * 128 + ((ch ^ (n & 7)) << 4), b[2 * jj][0], b[2 * jj][1], b[2 * jj + 1][0], b[2 * jj + 1][1]);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = mt * 16 + (mat & 1) * 8 + rr, ch = 2 * ks + (mat >> 1);
      unsigned a[4]; ldsm4(asm_ + row * 128 + ((ch ^ (row & 7)) << 4), a[0], a[1], a[2], a[3]);
#pragma unroll
      for (int j = 0; j < 4; ++j) mma8(acc[mt][j], a, b[j][0], b[j][1]);
    }
  }
}
template <int MT>
__device__ __forceinline__ void epilogue(float (&acc)[MT][4][4], __nv_bfloat16* out, size_t row0, int col0, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = col0 + warp * 32 + j * 8 + 2 * t;
      const size_t r = row0 + mt * 16 + g;
      *(__nv_bfloat162*)(out + r * NN + col) = __floats2bfloat162_rn(acc[mt][j][0], acc[mt][j][1]);
      *(__nv_bfloat162*)(out + (r + 8) * NN + col) = __floats2bfloat162_rn(acc[mt][j][2], acc[mt][j][3]);
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[mt][j][q] = 0.f;
    }
}

// smem: [S stages of STG: W (16 KB) then A] | full[S] | empty[S] | req[16 ranks][8 slots] | issued  (same offsets in every CTA)
struct Lay { unsigned base, full, empty, req, issued, mail, prog; };
__device__ __forceinline__ Lay lay(unsigned char* sm, int S) {
  Lay L; L.base = (s32(sm) + 1023) & ~1023u; L.full = L.base + S * STG; L.empty = L.full + 8 * S; L.req = L.empty + 8 * S; L.issued = L.req + 512; L.mail = L.issued + 16; L.prog = L.mail + 32; return L;
}

// ---------------------------------------------------------------- solo: one role per kernel
// A rows of expert e for this kernel: A map row e*arpe + aoff .. + MT*16; output rows e*orpe + ...
template <int MT>
__global__ void __launch_bounds__(160, 1) k_solo(const __grid_constant__ CUtensorMap mW, const __grid_constant__ CUtensorMap mA,
                                                 int nunits, int S, int arpe, int aoff, __nv_bfloat16* out, int orpe, u64* tlog) {
  extern __shared__ unsigned char sm[];
  const Lay L = lay(sm, S);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) { for (int s = 0; s < S; ++s) { bar_init(L.full + 8 * s, 1); bar_init(L.empty + 8 * s, 4); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  const u64 t0 = gtime();
  const unsigned ABYTES = MT * 16 * BK;
  if (warp == 4) {
    if (lane == 0) {
      unsigned seq = 0;
      for (int u = blockIdx.x; u < nunits; u += gridDim.x) {
        const int e = u / NTN, nt = u % NTN;
        for (int kt = 0; kt < KT; ++kt, ++seq) {
          const unsigned s = seq % S, st = L.base + s * STG;
          if (seq >= (unsigned)S) bar_wait(L.empty + 8 * s, ((seq / S) + 1) & 1);
          bar_expect(L.full + 8 * s, WT + ABYTES);
          tma2d(st, &mW, kt * BK, e * NN + nt * BN, L.full + 8 * s);
          tma2d(st + WT, &mA, kt * BK, e * arpe + aoff, L.full + 8 * s);
        }
      }
    }
  } else {
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) for (int j = 0; j < 4; ++j) for (int q = 0; q < 4; ++q) acc[mt][j][q] = 0.f;
    unsigned seq = 0;
    for (int u = blockIdx.x; u < nunits; u += gridDim.x) {
      const int e = u / NTN, nt = u % NTN;
      for (int kt = 0; kt < KT; ++kt, ++seq) {
        const unsigned s = seq % S, st = L.base + s * STG;
        bar_wait(L.full + 8 * s, (seq / S) & 1);
        consume<MT>(st, st + WT, acc, warp, lane);
        release_slot(L.empty + 8 * s, lane);
      }
      epilogue<MT>(acc, out, (size_t)e * orpe, nt * BN, warp, lane);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) { tlog[2 * blockIdx.x] = t0; tlog[2 * blockIdx.x + 1] = gtime(); }
}

// ---------------------------------------------------------------- cluster: rank 0 decode, ranks 1..K prefill
// stats[0] tiles multicast-received by prefill ranks, [1] tiles self-loaded by prefill ranks, [2] rank-0 lock waits (ns)
template <int MTP>
__global__ void __launch_bounds__(160, 1) k_clu(const __grid_constant__ CUtensorMap mW, const __grid_constant__ CUtensorMap mAd,
                                                const __grid_constant__ CUtensorMap mAp, int nunits, int S, int mode, long long budget_ns,
                                                int arpe_d, int arpe_p, __nv_bfloat16* outD, __nv_bfloat16* outP, int orpe_d, int orpe_p,
                                                u64* tlog, unsigned long long* stats) {
  extern __shared__ unsigned char sm[];
  const Lay L = lay(sm, S);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned rank = crank(), K = blockDim.x ? 0 : 0;  (void)K;
  unsigned csize; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(csize));
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { bar_init(L.full + 8 * s, 1); bar_init(L.empty + 8 * s, ((mode == 5 || mode == 6) && crank() == 0) ? 4 * csz0() : 4); }
    for (int r = 0; r < 128; ++r) *(volatile unsigned*)(sm + (L.req - s32(sm)) + 4 * r) = 0;
    *(volatile unsigned*)(sm + (L.issued - s32(sm))) = 0;
    for (int r = 0; r < 9; ++r) *(volatile unsigned*)(sm + (L.mail - s32(sm)) + 4 * r) = 0;   // mail[8], prog
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_sync();
  const u64 t0 = gtime();
  const bool dec = rank == 0;
  const unsigned ABYTES = dec ? 16 * BK : MTP * 16 * BK;
  unsigned long long n_mc = 0, n_self = 0, lockwait = 0;
  if (warp == 4) {
    if (lane == 0) {
      const unsigned req0 = mapa(L.req, 0), iss0 = mapa(L.issued, 0);
      const unsigned nun = (unsigned)((nunits - (int)cid() + (int)ncl() - 1) / (int)ncl()), T = nun * KT;
      auto coord = [&](unsigned q, int& e, int& nt, int& kt) { const int u = (int)cid() + (int)(q / KT) * (int)ncl(); e = u / NTN; nt = u % NTN; kt = (int)(q % KT); };
      // v3 handshake (after 891333: per-tile shared::cluster atomics on the critical path cost ~1 us per tile):
      //   prefill rank r -> rank 0 : req[r][slot] = seq+1          (remote relaxed store, fire-and-forget)
      //   rank 0, local            : CAS req[r][slot] seq+1 -> seq+1|CLAIM, then mail[slot] = seq+1 in rank r
      //   rank 0 -> every rank     : prog = seq+1 after each issue  (remote relaxed store)
      //   rank r, behind (prog > seq when it is about to post): loads the tile itself, posts nothing;
      //   rank r, posted but rank 0 passed without a mail (or budget over): CAS req seq+1 -> CANCEL decides (rare).
      // mode 3 (diagnostic): ctl, prefill producer written exactly like k_solo's (blocking waits)
      // mode 4 (diagnostic): ctl, rank 0 does no work
      if (dec) {
        if (mode != 4)
        for (unsigned seq = 0; seq < T; ++seq) {
          int e, nt, kt; coord(seq, e, nt, kt);
          const unsigned s = seq % S, st = L.base + s * STG, fb = L.full + 8 * s;
          if (seq >= (unsigned)S) bar_wait(L.empty + 8 * s, ((seq / S) + 1) & 1);
          bar_expect(fb, WT + ABYTES);
          tma2d(st + WT, &mAd, kt * BK, e * arpe_d, fb);
          unsigned short mask = mode == 5 ? (unsigned short)((1u << csize) - 1) : 1;
          const unsigned want = seq + 1;
          if (mode == 1 || mode == 2) {
            for (unsigned r = 1; r < csize; ++r) {
              const unsigned ra = L.req + 4 * (r * 8 + s);
              if (mode == 2 && lld(ra) != want) { const u64 w0 = gtime(); while (lld(ra) != want) { } lockwait += gtime() - w0; }
              if (lcas(ra, want, want | CLAIM) == want) { mask |= (unsigned short)(1u << r); rst(mapa(L.mail + 4 * s, r), want); }
            }
          }
          if (mask == 1) tma2d(st, &mW, kt * BK, e * NN + nt * BN, fb);
          else tma2d_mc(st, &mW, kt * BK, e * NN + nt * BN, fb, mask);
          if (mode == 1 || mode == 2 || mode == 6) for (unsigned r = 1; r < csize; ++r) rst(mapa(L.prog, r), want);
        }
      } else if (mode == 5) {   // CUTLASS-style multicast pipeline: W arrives from rank 0; consumers release to rank 0's empty
        for (unsigned seq = 0; seq < T; ++seq) {
          int e, nt, kt; coord(seq, e, nt, kt);
          const unsigned s = seq % S, st = L.base + s * STG, fb = L.full + 8 * s;
          if (seq >= (unsigned)S) bar_wait(L.empty + 8 * s, ((seq / S) + 1) & 1);
          bar_expect(fb, WT + ABYTES);
          tma2d(st + WT, &mAp, kt * BK, e * arpe_p + (rank - 1) * MTP * 16, fb);
          ++n_mc;
        }
      } else if (mode == 6) {   // control: lock2 pacing, prefill self-loads each tile right after rank 0 issued it
        for (unsigned seq = 0; seq < T; ++seq) {
          int e, nt, kt; coord(seq, e, nt, kt);
          const unsigned s = seq % S, st = L.base + s * STG, fb = L.full + 8 * s;
          if (seq >= (unsigned)S) bar_wait(L.empty + 8 * s, ((seq / S) + 1) & 1);
          bar_expect(fb, WT + ABYTES);
          tma2d(st + WT, &mAp, kt * BK, e * arpe_p + (rank - 1) * MTP * 16, fb);
          while (lld(L.prog) <= seq) { }
          tma2d(st, &mW, kt * BK, e * NN + nt * BN, fb);
          ++n_self;
        }
      } else if (mode == 3) {
        for (unsigned seq = 0; seq < T; ++seq) {
          int e, nt, kt; coord(seq, e, nt, kt);
          const unsigned s = seq % S, st = L.base + s * STG, fb = L.full + 8 * s;
          if (seq >= (unsigned)S) bar_wait(L.empty + 8 * s, ((seq / S) + 1) & 1);
          bar_expect(fb, WT + ABYTES);
          tma2d(st, &mW, kt * BK, e * NN + nt * BN, fb);
          tma2d(st + WT, &mAp, kt * BK, e * arpe_p + (rank - 1) * MTP * 16, fb);
          ++n_self;
        }
      } else {
        unsigned post = 0, res = 0; u64 tpost[8]; unsigned pend = 0;   // pend bit s: slot s waits for a verdict
        while (res < T) {
          if (post < T && post < res + (unsigned)S) {
            const unsigned s = post % S;
            if (post < (unsigned)S || bar_test(L.empty + 8 * s, ((post / S) + 1) & 1)) {
              int e, nt, kt; coord(post, e, nt, kt);
              const unsigned st = L.base + s * STG, fb = L.full + 8 * s;
              bar_expect(fb, WT + ABYTES);
              tma2d(st + WT, &mAp, kt * BK, e * arpe_p + (rank - 1) * MTP * 16, fb);
              if ((mode == 1 || mode == 2) && !(mode == 1 && lld(L.prog) > post)) { rst(req0 + 4 * (rank * 8 + s), post + 1); tpost[s] = gtime(); pend |= 1u << s; }
              else { ++n_self; tma2d(st, &mW, kt * BK, e * NN + nt * BN, fb); }
              ++post;
              while (res < post && !(pend >> (res % S) & 1)) ++res;
              continue;
            }
          }
          if (res < post) {   // res is pending
            const unsigned s = res % S, want = res + 1;
            int d = -1;
            if (lld(L.mail + 4 * s) == want) d = 1;
            else if (mode == 1 && (lld(L.prog) > res || (long long)(gtime() - tpost[s]) > budget_ns))
              d = rcas(req0 + 4 * (rank * 8 + s), want, want | CANCEL) == (want | CLAIM);
            if (d >= 0) {
              if (d == 1) ++n_mc;
              else { int e, nt, kt; coord(res, e, nt, kt); ++n_self; tma2d(L.base + s * STG, &mW, kt * BK, e * NN + nt * BN, L.full + 8 * s); }
              pend &= ~(1u << s); ++res;
              while (res < post && !(pend >> (res % S) & 1)) ++res;
            }
          }
        }
      }
    }
  } else {
    unsigned seq = 0;
    if (dec && mode == 4) {
    } else if (dec) {
      float acc[1][4][4];
      for (int j = 0; j < 4; ++j) for (int q = 0; q < 4; ++q) acc[0][j][q] = 0.f;
      for (int u = cid(); u < nunits; u += ncl()) {
        const int e = u / NTN, nt = u % NTN;
        for (int kt = 0; kt < KT; ++kt, ++seq) {
          const unsigned s = seq % S, st = L.base + s * STG;
          bar_wait(L.full + 8 * s, (seq / S) & 1);
          consume<1>(st, st + WT, acc, warp, lane);
          release_slot(L.empty + 8 * s, lane);
        }
        epilogue<1>(acc, outD, (size_t)e * orpe_d, nt * BN, warp, lane);
      }
    } else {
      float acc[MTP][4][4];
#pragma unroll
      for (int mt = 0; mt < MTP; ++mt) for (int j = 0; j < 4; ++j) for (int q = 0; q < 4; ++q) acc[mt][j][q] = 0.f;
      for (int u = cid(); u < nunits; u += ncl()) {
        const int e = u / NTN, nt = u % NTN;
        for (int kt = 0; kt < KT; ++kt, ++seq) {
          const unsigned s = seq % S, st = L.base + s * STG;
          bar_wait(L.full + 8 * s, (seq / S) & 1);
          consume<MTP>(st, st + WT, acc, warp, lane);
          release_slot(L.empty + 8 * s, lane);
          if ((mode == 5 || mode == 6) && lane == 0) remote_arrive(mapa(L.empty + 8 * s, 0));
        }
        epilogue<MTP>(acc, outP, (size_t)e * orpe_p + (rank - 1) * MTP * 16, nt * BN, warp, lane);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) { tlog[2 * blockIdx.x] = t0; tlog[2 * blockIdx.x + 1] = gtime(); }
  if (warp == 4 && lane == 0) { if (n_mc) atomicAdd(&stats[0], n_mc); if (n_self) atomicAdd(&stats[1], n_self); if (lockwait) atomicAdd(&stats[2], lockwait); }
  cluster_sync();   // nobody leaves while a peer may still touch its shared memory
}

// ================================================================ host
static CUdevice g_dev; static int g_total; static CUdevResource g_grp[64], g_rem; static unsigned g_ng = 64;
static cudaStream_t gc_stream(int g0, int ngroups, bool with_rem, int* nsm) {
  std::vector<CUdevResource> r(g_grp + g0, g_grp + g0 + ngroups);
  if (with_rem && g_rem.sm.smCount > 0) r.push_back(g_rem);
  CUdevResourceDesc d; CD(cuDevResourceGenerateDesc(&d, r.data(), (unsigned)r.size()));
  CUgreenCtx gc; CD(cuGreenCtxCreate(&gc, d, g_dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CUstream s; CD(cuGreenCtxStreamCreate(&s, gc, CU_STREAM_NON_BLOCKING, 0));
  int n = 0; for (auto& x : r) n += x.sm.smCount; *nsm = n; return (cudaStream_t)s;
}
static CUtensorMap tmap(void* p, size_t rows, int boxrows) {
  CUtensorMap m; cuuint64_t dims[2] = {(cuuint64_t)KK, (cuuint64_t)rows}; cuuint64_t str[1] = {(cuuint64_t)KK};
  cuuint32_t box[2] = {(cuuint32_t)BK, (cuuint32_t)boxrows}; cuuint32_t es[2] = {1, 1};
  CD(cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, p, dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return m;
}
static float e4m3(unsigned char b) {   // host decode
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
  return s ? -v : v;
}
static unsigned char rnd8(unsigned& x) { x = x * 1664525u + 1013904223u; unsigned r = x >> 8; return (unsigned char)(((r & 1) << 7) | ((4 + (r >> 1) % 6) << 3) | ((r >> 4) & 7)); }  // |v| in [2^-3, 2^3)
static float bf(__nv_bfloat16 h) { return __bfloat162float(h); }

int main(int argc, char** argv) {
  const int NE = getenv("A4_NE") ? atoi(getenv("A4_NE")) : 96;
  const int S = getenv("A4_S") ? atoi(getenv("A4_S")) : 6;
  const int REPS = getenv("A4_REPS") ? atoi(getenv("A4_REPS")) : 3, ITERS = getenv("A4_ITERS") ? atoi(getenv("A4_ITERS")) : 5;
  const int DG = getenv("A4_DG") ? atoi(getenv("A4_DG")) : 4;           // decode partition = first DG 8-SM groups in S arms
  const long long BUD = getenv("A4_BUDGET") ? atoll(getenv("A4_BUDGET")) : 1000000000LL;
  std::string arms = getenv("A4_ARMS") ? getenv("A4_ARMS") : "all";
  CK(cudaFree(0)); CD(cuCtxGetDevice(&g_dev));
  CK(cudaDeviceGetAttribute(&g_total, cudaDevAttrMultiProcessorCount, 0));
  CUdevResource all; CD(cuDeviceGetDevResource(g_dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  CD(cuDevSmResourceSplitByCount(g_grp, &g_ng, &all, &g_rem, 0, 8));
  const int nunits = NE * NTN;
  // decode rows per expert: 8 real + 8 zero (16-row m tile); prefill 128 real + 16 zero (room for 3 x 48 slices);
  // mixed: 128 prefill + 8 decode + 8 zero.
  const int RD = 16, RP = 144, RM = 144;
  const size_t wsz = (size_t)NE * NN * KK;
  std::vector<unsigned char> hW(wsz), hAd((size_t)NE * RD * KK, 0), hAp((size_t)NE * RP * KK, 0), hAm((size_t)NE * RM * KK, 0);
  unsigned x = 12345;
  for (auto& b : hW) b = rnd8(x);
  for (int e = 0; e < NE; ++e) {
    for (int r = 0; r < 8; ++r) for (int k = 0; k < KK; ++k) hAd[((size_t)e * RD + r) * KK + k] = rnd8(x);
    for (int r = 0; r < 128; ++r) for (int k = 0; k < KK; ++k) hAp[((size_t)e * RP + r) * KK + k] = rnd8(x);
    memcpy(&hAm[(size_t)e * RM * KK], &hAp[(size_t)e * RP * KK], (size_t)128 * KK);
    memcpy(&hAm[((size_t)e * RM + 128) * KK], &hAd[(size_t)e * RD * KK], (size_t)8 * KK);
  }
  unsigned char *W, *W2, *Ad, *Ap, *Am; __nv_bfloat16 *oD, *oP, *oM; char* flush;
  CK(cudaMalloc(&W, wsz)); CK(cudaMalloc(&W2, wsz)); CK(cudaMalloc(&Ad, hAd.size())); CK(cudaMalloc(&Ap, hAp.size())); CK(cudaMalloc(&Am, hAm.size()));
  CK(cudaMemcpy(W, hW.data(), wsz, cudaMemcpyHostToDevice)); CK(cudaMemcpy(W2, W, wsz, cudaMemcpyDeviceToDevice));
  CK(cudaMemcpy(Ad, hAd.data(), hAd.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(Ap, hAp.data(), hAp.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(Am, hAm.data(), hAm.size(), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&oD, (size_t)NE * RD * NN * 2)); CK(cudaMalloc(&oP, (size_t)NE * RP * NN * 2)); CK(cudaMalloc(&oM, (size_t)NE * RM * NN * 2));
  CK(cudaMalloc(&flush, 256 << 20));
  u64 *tl1, *tl2; unsigned long long* stats; CK(cudaMalloc(&tl1, 4096 * 8)); CK(cudaMalloc(&tl2, 4096 * 8)); CK(cudaMalloc(&stats, 64));
  const CUtensorMap mW = tmap(W, (size_t)NE * NN, BN), mW2 = tmap(W2, (size_t)NE * NN, BN);
  const CUtensorMap mAd = tmap(Ad, (size_t)NE * RD, 16), mAp8 = tmap(Ap, (size_t)NE * RP, 128), mAm = tmap(Am, (size_t)NE * RM, 144);
  const CUtensorMap mAp2 = tmap(Ap, (size_t)NE * RP, 32), mAp3 = tmap(Ap, (size_t)NE * RP, 48), mAp4 = tmap(Ap, (size_t)NE * RP, 64);
  const size_t SMEM = 1024 + (size_t)S * STG + 16 * S + 512 + 16 + 64;
  CK(cudaFuncSetAttribute(k_solo<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
  CK(cudaFuncSetAttribute(k_solo<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
  CK(cudaFuncSetAttribute(k_solo<9>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
  CK(cudaFuncSetAttribute(k_clu<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
  CK(cudaFuncSetAttribute(k_clu<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
  CK(cudaFuncSetAttribute(k_clu<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
  fprintf(stderr, "SMs %d, groups %u + rem %d; NE %d units %d; S %d stage %d B smem %zu; W %.1f MB\n", g_total, g_ng, g_rem.sm.smCount, NE, nunits, S, STG, SMEM, wsz / 1e6);

  int nD, nP; cudaStream_t sD = gc_stream(0, DG, false, &nD), sP = gc_stream(DG, g_ng - DG, true, &nP);
  cudaStream_t sF; CK(cudaStreamCreateWithFlags(&sF, cudaStreamNonBlocking));
  fprintf(stderr, "S partitions: decode %d SM, prefill %d SM\n", nD, nP);
  auto solo = [&](int mt, cudaStream_t st, int grid, const CUtensorMap& w, const CUtensorMap& a, int arpe, __nv_bfloat16* out, int orpe, u64* tl) {
    if (mt == 1) k_solo<1><<<grid, 160, SMEM, st>>>(w, a, nunits, S, arpe, 0, out, orpe, tl);
    else if (mt == 8) k_solo<8><<<grid, 160, SMEM, st>>>(w, a, nunits, S, arpe, 0, out, orpe, tl);
    else k_solo<9><<<grid, 160, SMEM, st>>>(w, a, nunits, S, arpe, 0, out, orpe, tl);
    CK(cudaGetLastError());
  };
  auto clu_cfg = [&](int K, int ncl_, cudaLaunchConfig_t& cfg, cudaLaunchAttribute* at) {
    cfg = {}; cfg.gridDim = dim3(ncl_ * (K + 1)); cfg.blockDim = dim3(160); cfg.dynamicSmemBytes = SMEM; cfg.stream = sF;
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = K + 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
  };
  auto max_clusters = [&](int K) {
    cudaLaunchConfig_t cfg; cudaLaunchAttribute at[1]; clu_cfg(K, 1, cfg, at); int n = 0;
    if (K == 2) CK(cudaOccupancyMaxActiveClusters(&n, (void*)k_clu<4>, &cfg));
    else if (K == 3) CK(cudaOccupancyMaxActiveClusters(&n, (void*)k_clu<3>, &cfg));
    else CK(cudaOccupancyMaxActiveClusters(&n, (void*)k_clu<2>, &cfg));
    return n;
  };
  auto clu = [&](int K, int mode) {
    const int n = max_clusters(K);
    cudaLaunchConfig_t cfg; cudaLaunchAttribute at[1]; clu_cfg(K, n, cfg, at);
    if (K == 2) CK(cudaLaunchKernelEx(&cfg, k_clu<4>, mW, mAd, mAp4, nunits, S, mode, BUD, RD, RP, oD, oP, RD, RP, tl1, stats));
    else if (K == 3) CK(cudaLaunchKernelEx(&cfg, k_clu<3>, mW, mAd, mAp3, nunits, S, mode, BUD, RD, RP, oD, oP, RD, RP, tl1, stats));
    else CK(cudaLaunchKernelEx(&cfg, k_clu<2>, mW, mAd, mAp2, nunits, S, mode, BUD, RD, RP, oD, oP, RD, RP, tl1, stats));
    return n;
  };
  for (int K : {2, 3, 4}) fprintf(stderr, "cluster 1+%d: max active clusters %d (%d SMs)\n", K, max_clusters(K), max_clusters(K) * (K + 1));

  // timing helpers: globaltimer per CTA -> decode end, prefill end relative to the earliest start
  auto tread = [&](u64* tl, int n, std::vector<u64>& h) { h.resize(2 * n); CK(cudaMemcpy(h.data(), tl, 16 * n, cudaMemcpyDeviceToHost)); };
  // reference outputs for checks: decode (solo, whole GPU), prefill (solo), mixed
  std::vector<__nv_bfloat16> refD((size_t)NE * RD * NN), refP((size_t)NE * RP * NN), cur;
  auto clear_out = [&]() { CK(cudaMemset(oD, 0, (size_t)NE * RD * NN * 2)); CK(cudaMemset(oP, 0, (size_t)NE * RP * NN * 2)); CK(cudaMemset(oM, 0, (size_t)NE * RM * NN * 2)); };
  clear_out();
  solo(1, sF, g_total, mW, mAd, RD, oD, RD, tl1); solo(8, sF, g_total, mW, mAp8, RP, oP, RP, tl2); CK(cudaStreamSynchronize(sF));
  CK(cudaMemcpy(refD.data(), oD, refD.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(refP.data(), oP, refP.size() * 2, cudaMemcpyDeviceToHost));
  {   // host spot check of the reference GEMM (fp8 decode, fp32 sum)
    int bad = 0; double maxrel = 0; unsigned y = 777;
    for (int i = 0; i < 400; ++i) {
      y = y * 1664525u + 1013904223u; const int e = (y >> 8) % NE; y = y * 1664525u + 1013904223u; const int n = (y >> 8) % NN;
      y = y * 1664525u + 1013904223u; const bool isd = (y >> 8) & 1; y = y * 1664525u + 1013904223u; const int r = (y >> 8) % (isd ? 8 : 128);
      double ref = 0; const unsigned char* a = isd ? &hAd[((size_t)e * RD + r) * KK] : &hAp[((size_t)e * RP + r) * KK];
      const unsigned char* w = &hW[((size_t)e * NN + n) * KK];
      for (int k = 0; k < KK; ++k) ref += (double)e4m3(a[k]) * e4m3(w[k]);
      const float got = bf(isd ? refD[((size_t)e * RD + r) * NN + n] : refP[((size_t)e * RP + r) * NN + n]);
      const double rel = fabs(got - ref) / std::max(1.0, fabs(ref)); maxrel = std::max(maxrel, rel); if (rel > 1e-2) ++bad;
    }
    fprintf(stderr, "host check of solo GEMM: 400 samples, bad %d, max rel err %.2e\n", bad, maxrel);
    printf("check,host,bad=%d,maxrel=%.3e\n", bad, maxrel);
  }
  auto cmp = [&](const __nv_bfloat16* dptr, const std::vector<__nv_bfloat16>& ref, int rpe, int rows) {   // bitwise on real rows
    cur.resize(ref.size()); CK(cudaMemcpy(cur.data(), dptr, ref.size() * 2, cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (int e = 0; e < NE; ++e) for (int r = 0; r < rows; ++r) diff += memcmp(&cur[((size_t)e * rpe + r) * NN], &ref[((size_t)e * rpe + r) * NN], NN * 2) != 0;
    return diff;
  };
  // ---- sustained arms: each arm runs back-to-back launches for ~SECS s (power reaches its steady state, as in the
  // x3_graphpd arms); per-iteration times come from the per-CTA globaltimer logs (slot it*512 of the log buffer).
  const double SECS = getenv("A4_SECS") ? atof(getenv("A4_SECS")) : 1.5;
  const int NITMAX = 20000;
  u64 *T1, *T2; CK(cudaMalloc(&T1, (size_t)NITMAX * 512 * 8)); CK(cudaMalloc(&T2, (size_t)NITMAX * 512 * 8));
  int ncK[5] = {0, 0, max_clusters(2), max_clusters(3), max_clusters(4)};
  auto cluL = [&](int K, int mode, u64* tl) {
    cudaLaunchConfig_t cfg; cudaLaunchAttribute at[1]; clu_cfg(K, ncK[K], cfg, at);
    if (K == 2) CK(cudaLaunchKernelEx(&cfg, k_clu<4>, mW, mAd, mAp4, nunits, S, mode, BUD, RD, RP, oD, oP, RD, RP, tl, stats));
    else if (K == 3) CK(cudaLaunchKernelEx(&cfg, k_clu<3>, mW, mAd, mAp3, nunits, S, mode, BUD, RD, RP, oD, oP, RD, RP, tl, stats));
    else CK(cudaLaunchKernelEx(&cfg, k_clu<2>, mW, mAd, mAp2, nunits, S, mode, BUD, RD, RP, oD, oP, RD, RP, tl, stats));
  };
  auto diag = [&](const char* nm, const __nv_bfloat16* dptr, const std::vector<__nv_bfloat16>& ref, int rpe, int rows, int mtp) {
    cur.resize(ref.size()); CK(cudaMemcpy(cur.data(), dptr, ref.size() * 2, cudaMemcpyDeviceToHost));
    size_t nb = 0; std::vector<std::pair<long, int>> grp; int fe = -1, fr = -1, fn = -1;
    for (int e = 0; e < NE; ++e) for (int r = 0; r < rows; ++r) for (int n = 0; n < NN; ++n) {
      const size_t i = ((size_t)e * rpe + r) * NN + n;
      if (memcmp(&cur[i], &ref[i], 2)) {
        ++nb; if (fe < 0) { fe = e; fr = r; fn = n; }
        const long key = (((long)e * NTN + n / BN) * 4 + (n % BN) / 32) * 64 + r / 16;   // e, n-tile, warp, 16-row tile
        if (grp.empty() || grp.back().first != key) grp.push_back({key, 1}); else grp.back().second++;
      }
    }
    std::sort(grp.begin(), grp.end()); std::vector<std::pair<long, int>> g2;
    for (auto& g : grp) { if (!g2.empty() && g2.back().first == g.first) g2.back().second += g.second; else g2.push_back(g); }
    fprintf(stderr, "  %s: %zu mismatching elements in %zu (expert, ntile, warp, 16-row) groups (mtp %d):", nm, nb, g2.size(), mtp);
    for (size_t k = 0; k < g2.size() && k < 12; ++k) { const long x = g2[k].first; fprintf(stderr, " [e%ld nt%ld w%ld r%ld..: %d]", x / 64 / 4 / NTN, x / 64 / 4 % NTN, x / 64 % 4, (x % 64) * 16, g2[k].second); }
    fprintf(stderr, "\n");
    if (fe >= 0) {   // which k-tile is off?
      const bool isd = rpe == RD; const unsigned char* a = isd ? &hAd[((size_t)fe * RD + fr) * KK] : &hAp[((size_t)fe * RP + fr) * KK];
      const unsigned char* w = &hW[((size_t)fe * NN + fn) * KK];
      double c[KT], tot = 0; for (int k = 0; k < KT; ++k) { c[k] = 0; for (int q = 0; q < BK; ++q) c[k] += (double)e4m3(a[k * BK + q]) * e4m3(w[k * BK + q]); tot += c[k]; }
      fprintf(stderr, "  first e%d row%d col%d: got %g ref %g (host %g) diff %g; per-k-tile:", fe, fr, fn, bf(cur[((size_t)fe * rpe + fr) * NN + fn]), bf(ref[((size_t)fe * rpe + fr) * NN + fn]), tot,
              bf(ref[((size_t)fe * rpe + fr) * NN + fn]) - bf(cur[((size_t)fe * rpe + fr) * NN + fn]));
      for (int k = 0; k < KT; ++k) fprintf(stderr, " %.0f", c[k]);
      fprintf(stderr, "\n");
    }
  };
  printf("arm,rep,n_it,dec_us,pre_us,period_d_us,period_p_us,dec_p10,dec_p90,pre_p10,pre_p90,mc_per_it,self_per_it,lockwait_us_per_it,ok,wall0,wall1\n");
  auto want = [&](const char* a) { return arms == "all" || ("," + arms + ",").find(std::string(",") + a + ",") != std::string::npos; };
  auto med = [](std::vector<double> v, double q) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[(size_t)std::min<double>(v.size() - 1, q * v.size())]; };
  for (int rep = 0; rep < REPS; ++rep) {
    struct Arm { const char* name; int kind; int K; int mode; };
    // kind: 0 D132, 1 P132, 2 M132, 3 Dg alone, 4 Pg alone, 5 S aligned (same W), 6 S disjoint (prefill reads W2), 7 cluster
    std::vector<Arm> list = {{"D132", 0, 0, 0}, {"P132", 1, 0, 0}, {"M132", 2, 0, 0}, {"Dg", 3, 0, 0}, {"Pg", 4, 0, 0},
                             {"S_dis", 6, 0, 0}, {"S_ali", 5, 0, 0}};
    static char nm[3][3][16];
    static char nm2[3][2][16], nm5[3][16];
    static char nm6[3][16];
    for (int K : {2, 3, 4}) { snprintf(nm5[K - 2], 16, "C%d_lock2", K); list.push_back({nm5[K - 2], 7, K, 5}); }
    for (int K : {2, 3, 4}) { snprintf(nm6[K - 2], 16, "C%d_lockL", K); list.push_back({nm6[K - 2], 7, K, 6}); }
    for (int K : {2, 3, 4}) for (int mode : {0, 1, 2}) {
      snprintf(nm[K - 2][mode], 16, "C%d_%s", K, mode == 0 ? "ctl" : mode == 1 ? "nowait" : "lock");
      list.push_back({nm[K - 2][mode], 7, K, mode});
    }
    for (int K : {2, 3, 4}) for (int mode : {3, 4}) {   // diagnostics, only when named in A4_ARMS
      snprintf(nm2[K - 2][mode - 3], 16, "C%d_%s", K, mode == 3 ? "solop" : "noD");
      if (arms != "all") list.push_back({nm2[K - 2][mode - 3], 7, K, mode});
    }
    for (auto& a : list) {
      if (!want(a.name)) continue;
      clear_out(); CK(cudaMemset(stats, 0, 64));
      CK(cudaMemsetAsync(flush, rep & 0xff, 256 << 20, sF)); CK(cudaDeviceSynchronize());
      // launchers for "stream 1" (decode / single kernel) and "stream 2" (prefill in S arms)
      auto L1 = [&](int it) {
        u64* tl = T1 + (size_t)it * 512;
        switch (a.kind) {
          case 0: solo(1, sF, g_total, mW, mAd, RD, oD, RD, tl); break;
          case 1: solo(8, sF, g_total, mW, mAp8, RP, oP, RP, tl); break;
          case 2: solo(9, sF, g_total, mW, mAm, RM, oM, RM, tl); break;
          case 3: case 5: case 6: solo(1, sD, nD, mW, mAd, RD, oD, RD, tl); break;
          case 4: solo(8, sP, nP, mW, mAp8, RP, oP, RP, tl); break;
          case 7: cluL(a.K, a.mode, tl); break;
        }
      };
      auto L2 = [&](int it) { u64* tl = T2 + (size_t)it * 512; solo(8, sP, nP, a.kind == 6 ? mW2 : mW, mAp8, RP, oP, RP, tl); };
      const bool two = a.kind == 5 || a.kind == 6;
      const int n1c = a.kind == 7 ? ncK[a.K] * (a.K + 1) : (a.kind == 3 || a.kind >= 5) ? nD : a.kind == 4 ? nP : g_total, n2c = nP;
      // estimate per-launch time (2 warm-up launches each, synchronous)
      auto wall = []() { timespec ts; clock_gettime(CLOCK_REALTIME, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; };
      double w0 = wall(); L1(0); L1(1); CK(cudaDeviceSynchronize()); const double t1e = (wall() - w0) / 2;
      double t2e = 1;
      if (two) { w0 = wall(); L2(0); L2(1); CK(cudaDeviceSynchronize()); t2e = (wall() - w0) / 2; }
      int N1 = std::max(4, std::min(NITMAX, (int)(SECS / t1e))), N2 = two ? std::max(4, std::min(NITMAX, (int)(SECS / t2e))) : 0;
      if (getenv("A4_N1")) { N1 = atoi(getenv("A4_N1")); if (two) N2 = N1; }
      CK(cudaMemset(stats, 0, 64)); CK(cudaDeviceSynchronize());
      const double wall0 = wall();
      int i1 = 0, i2 = 0;
      while (i1 < N1 || i2 < N2) {   // interleave enqueue by expected start time so neither stream starves
        if (i2 >= N2 || (i1 < N1 && i1 * t1e <= i2 * t2e)) L1(i1++); else L2(i2++);
      }
      CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
      const double wall1 = wall();
      std::vector<u64> h1((size_t)N1 * 1024), h2((size_t)std::max(N2, 1) * 1024);
      CK(cudaMemcpy(h1.data(), T1, (size_t)N1 * 512 * 8, cudaMemcpyDeviceToHost));
      if (two) CK(cudaMemcpy(h2.data(), T2, (size_t)N2 * 512 * 8, cudaMemcpyDeviceToHost));
      // per iteration: start = min CTA start; decode end / prefill end
      struct It { u64 s, d, p; };
      auto per = [&](const std::vector<u64>& h, int N, int nc, bool clu, int K) {
        std::vector<It> v(N);
        for (int i = 0; i < N; ++i) {
          u64 s0 = ~0ull, de = 0, pe = 0; const u64* x = &h[(size_t)i * 512];
          for (int b = 0; b < nc; ++b) { s0 = std::min(s0, x[2 * b]); if (!clu || b % (K + 1) == 0) de = std::max(de, x[2 * b + 1]); else pe = std::max(pe, x[2 * b + 1]); }
          v[i] = {s0, de, pe};
        }
        return v;
      };
      auto v1 = per(h1, N1, n1c, a.kind == 7, a.K);
      auto v2 = two ? per(h2, N2, n2c, false, 0) : std::vector<It>();
      // steady window: the middle 60% of the time both streams were busy
      u64 lo = v1.front().s, hi = std::max(v1.back().d, v1.back().p);
      if (two) { lo = std::max(lo, v2.front().s); hi = std::min(hi, v2.back().d); }
      const u64 W0 = lo + (hi - lo) / 5, W1 = hi - (hi - lo) / 5;
      std::vector<double> dd, pd, p1, p2;
      for (int i = 0; i + 1 < N1; ++i) if (v1[i].s >= W0 && v1[i + 1].s <= W1) {
        p1.push_back((v1[i + 1].s - v1[i].s) / 1e3);
        if (a.kind == 1 || a.kind == 4) pd.push_back((v1[i].d - v1[i].s) / 1e3);
        else dd.push_back((v1[i].d - v1[i].s) / 1e3);
        if (a.kind == 7) pd.push_back((v1[i].p - v1[i].s) / 1e3);
      }
      for (int i = 0; i + 1 < N2; ++i) if (v2[i].s >= W0 && v2[i + 1].s <= W1) { p2.push_back((v2[i + 1].s - v2[i].s) / 1e3); pd.push_back((v2[i].d - v2[i].s) / 1e3); }
      unsigned long long hs[3]; CK(cudaMemcpy(hs, stats, 24, cudaMemcpyDeviceToHost));
      // correctness (outputs of the last launch): bitwise equal to the whole-GPU solo reference on the real rows
      size_t bad = 0;
      const bool hasD = a.kind == 0 || a.kind == 3 || a.kind >= 5, hasP = a.kind == 1 || a.kind == 4 || a.kind >= 5;
      size_t badD = hasD ? cmp(oD, refD, RD, 8) : 0, badP = hasP ? cmp(oP, refP, RP, 128) : 0;
      bad = badD + badP;
      if (a.kind == 2) {
        cur.resize((size_t)NE * RM * NN); CK(cudaMemcpy(cur.data(), oM, cur.size() * 2, cudaMemcpyDeviceToHost));
        for (int e = 0; e < NE; ++e) {
          for (int r = 0; r < 128; ++r) bad += memcmp(&cur[((size_t)e * RM + r) * NN], &refP[((size_t)e * RP + r) * NN], NN * 2) != 0;
          for (int r = 0; r < 8; ++r) bad += memcmp(&cur[((size_t)e * RM + 128 + r) * NN], &refD[((size_t)e * RD + r) * NN], NN * 2) != 0;
        }
      }
      if (bad) {
        fprintf(stderr, "%s rep %d: %zu mismatching rows (decode %zu, prefill %zu)\n", a.name, rep, bad, badD, badP);
        if (badD) diag("decode", oD, refD, RD, 8, 1);
        if (badP) diag("prefill", oP, refP, RP, 128, a.K == 2 ? 4 : a.K == 3 ? 3 : 2);
      }
      const double nit = a.kind == 7 ? N1 + 2 : 1;   // stats accumulate over warm-up (2) + N1 launches... reset after warm-up
      (void)nit;
      printf("%s,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f,%.1f,%.2f,%s,%.3f,%.3f\n", a.name, rep, N1 + N2, med(dd, .5), med(pd, .5), med(p1, .5), two ? med(p2, .5) : 0.0,
             med(dd, .1), med(dd, .9), med(pd, .1), med(pd, .9), (double)hs[0] / N1, (double)hs[1] / N1, hs[2] / 1e3 / N1, bad ? "BAD" : "ok", wall0, wall1);
      fflush(stdout);
    }
  }
  fprintf(stderr, "done\n");
  return 0;
}
