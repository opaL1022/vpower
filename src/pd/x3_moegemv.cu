// x3_moegemv.cu -- X3 (cont. 13) item 3: decode MoE up-projection as a grouped GEMV-shaped kernel (FP8 W8A8,
// block scale 128x128), for SGLang's sorted / block-padded layout (moe_align_block_size, BLOCK_M = 16).
// Swap-AB: C^T[n, slot] = W[e][n, :] . A[token(slot), :]^T with mma.sync.m16n8k32 e4m3 -- the 16 slots of an expert
// block are the MMA N (2 x n8), the weight rows are the MMA M, so nothing is padded beyond the block's 16 slots.
// Work unit = (expert block m, N tile of BN weight rows): BN x K FP8 weight bytes, streamed by a producer warp with 2-D
// TMA boxes (128 B x BN rows, SWIZZLE_128B, two issuing lanes) through a STAGES-deep ring; NW = BN/16 consumer warps.
// Persistent grid; each CTA takes a contiguous range of units (units are m-major, so a CTA reloads the block's
// activations -- 16 x K FP8 + scales, into smem -- only when m changes). Block-scale handling as Triton's kernel:
// per 128-wide k block, partial dot * a_scale[token, kb] * w_scale[e, n/128, kb] added to an fp32 accumulator.
// Output: bf16 C[slot, n] (c_sorted layout), padding slots (sorted id >= M*top_k) are not written; expert -1 blocks
// are written as zeros.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <map>
#include <tuple>

#define KDIM 2048
#define BKB 128                   // bytes (= fp8 elements) per TMA box along K = one scale block
#define ACTP (KDIM + 16)          // padded smem row (bytes) of the activation tile

__device__ __forceinline__ uint32_t s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(s32(b)), "r"(n)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(s32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(s32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  uint32_t done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(s32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(s32(dst)), "l"(map), "r"(x), "r"(y), "r"(s32(bar)) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }

template <int NW, int STAGES>
__global__ void __launch_bounds__(32 * (NW + 1))
moe_up_kernel(const __grid_constant__ CUtensorMap mapW, const uint8_t* __restrict__ A, const float* __restrict__ As,
              const float* __restrict__ Ws, const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids,
              const int* __restrict__ ntp, __nv_bfloat16* __restrict__ C, int N, int num_valid, int top_k,
              int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk, int nocomp) {
  constexpr int BN = 16 * NW, TILEB = BN * BKB * 2;                 // a stage = 2 k blocks (256 B of K) x BN rows
  constexpr int KC = KDIM / (2 * BKB);                              // stages per unit
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* full = (uint64_t*)sm; uint64_t* empty = full + STAGES;
  unsigned char* wbuf = sm + 1024;                                  // [STAGES][2][BN][128] swizzled
  unsigned char* act = wbuf + (size_t)STAGES * TILEB;               // [16][ACTP]
  float* sas = (float*)(act + 16 * ACTP);                           // [16][16] a scales
  int* slot_tok = (int*)(sas + 256);                                // [16] token of each slot (-1 padding)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nblk = ntp[0] / 16, ntn = N / BN, units = nblk * ntn;
  const int u0 = (int)((long long)units * blockIdx.x / gridDim.x), u1 = (int)((long long)units * (blockIdx.x + 1) / gridDim.x);
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (warp == NW) {   // ---------------- producer
    int it = 0;
    for (int u = u0; u < u1; ++u) {
      const int m = u / ntn, nt = u % ntn, e = expert_ids[m];
      if (e < 0) continue;
      const int y = e * N + nt * BN;
      for (int kc = 0; kc < KC; ++kc, ++it) {
        const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        if (lane == 0) mbar_expect_tx(&full[s], (uint32_t)TILEB);
        __syncwarp();
        if (lane < 2) tma2d(wbuf + (size_t)s * TILEB + lane * BN * BKB, &mapW, kc * 2 * BKB + lane * BKB, y, &full[s]);
      }
    }
    return;
  }
  // ---------------- consumers
  const int g = lane >> 2, t = lane & 3, mi = lane >> 3, ri = lane & 7;
  int it = 0, cur_m = -1;
  for (int u = u0; u < u1; ++u) {
    const int m = u / ntn, nt = u % ntn, e = expert_ids[m];
    if (m != cur_m) {   // load the block's activations and scales (consumers only)
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));               // previous unit done with act
      if (threadIdx.x < 16) {
        const int sid = sorted_ids[m * 16 + threadIdx.x];
        slot_tok[threadIdx.x] = sid < num_valid ? sid / top_k : -1;
      }
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
      for (int idx = threadIdx.x; idx < 16 * (KDIM / 16); idx += 32 * NW) {
        const int r = idx / (KDIM / 16), c = idx % (KDIM / 16); const int tk = slot_tok[r];
        uint4 v = make_uint4(0, 0, 0, 0);
        if (tk >= 0) v = *reinterpret_cast<const uint4*>(A + (size_t)tk * KDIM + c * 16);
        *reinterpret_cast<uint4*>(act + r * ACTP + c * 16) = v;
      }
      for (int idx = threadIdx.x; idx < 256; idx += 32 * NW) {
        const int r = idx / 16, kb = idx % 16; const int tk = slot_tok[r];
        sas[idx] = tk >= 0 ? As[(size_t)tk * as_sm + (size_t)kb * as_sk] : 0.f;
      }
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
      cur_m = m;
    }
    const int nrow0 = nt * BN + warp * 16;                          // this warp's 16 weight rows
    if (e < 0) {   // expert -1: zeros for the valid slots (as Triton's write_zeros_to_output)
      for (int idx = lane; idx < 16 * 16; idx += 32) {
        const int r = idx / 16, n = nrow0 + idx % 16;
        if (slot_tok[r] >= 0) C[(size_t)(m * 16 + r) * N + n] = __float2bfloat16(0.f);
      }
      continue;
    }
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const float* wsr = Ws + (size_t)e * ws_se + (size_t)(nrow0 / 128) * ws_sn;
    // all 16 k-block weight scales of this unit up front (one batch of independent loads): a scale load inside the
    // stage loop sits on the consumer's critical path and keeps the stage held for an extra L2 round trip
    float wsv[KDIM / BKB];
#pragma unroll
    for (int kb = 0; kb < KDIM / BKB; ++kb) wsv[kb] = __ldg(wsr + (size_t)kb * ws_sk);
#pragma unroll
    for (int kc = 0; kc < KC; ++kc, ++it) {
      const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
      mbar_wait(&full[s], ph);
      if (nocomp) { __syncwarp(); if (lane == 0) mbar_arrive(&empty[s]); continue; }   // diagnostic: loader only
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int kb = kc * 2 + hf;
        const uint32_t wb = s32(wbuf + (size_t)s * TILEB + hf * BN * BKB);
        float p[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // k32 steps inside the 128-B box
          const int row = warp * 16 + ri + (mi & 1) * 8, ch = 2 * j + (mi >> 1);
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, wb + (uint32_t)(row * 128 + ((ch ^ (row & 7)) << 4)));
#pragma unroll
          for (int h8 = 0; h8 < 2; ++h8) {
            const unsigned char* ar = act + (h8 * 8 + g) * ACTP + kb * BKB + 32 * j + 4 * t;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(ar), b1 = *reinterpret_cast<const uint32_t*>(ar + 16);
            mma_fp8(p[h8], a0, a1, a2, a3, b0, b1);
          }
        }
        float sw = wsv[0];
#pragma unroll
        for (int q = 1; q < KDIM / BKB; ++q) if (q == kb) sw = wsv[q];   // kb is not a compile-time index
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8) {
          const float sa0 = sas[(h8 * 8 + 2 * t) * 16 + kb] * sw, sa1 = sas[(h8 * 8 + 2 * t + 1) * 16 + kb] * sw;
          acc[h8][0] += p[h8][0] * sa0; acc[h8][1] += p[h8][1] * sa1; acc[h8][2] += p[h8][2] * sa0; acc[h8][3] += p[h8][3] * sa1;
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
    }
    // C^T fragment: acc[h8][0..1] = row nrow0+g, slots h8*8+2t, +1 ; [2..3] = row nrow0+g+8
#pragma unroll
    for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int r = h8 * 8 + 2 * t + (c & 1), n = nrow0 + g + (c >> 1) * 8;
        if (slot_tok[r] >= 0) C[(size_t)(m * 16 + r) * N + n] = __float2bfloat16(acc[h8][c]);
      }
  }
}

static CUtensorMap wmap(const void* w, int E, int N, int bn, int& err) {
  static std::map<std::tuple<const void*, int, int, int>, CUtensorMap> cache;
  auto key = std::make_tuple(w, E, N, bn);
  auto it = cache.find(key); if (it != cache.end()) return it->second;
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)KDIM, (cuuint64_t)E * N};
  cuuint64_t strides[1] = {(cuuint64_t)KDIM};
  cuuint32_t box[2] = {BKB, (cuuint32_t)bn}, es[2] = {1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(w), dims, strides, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) err = (int)r;
  cache[key] = m; return m;
}

template <int NW, int STAGES>
static int launch(const void* A, const float* As, const void* W, const float* Ws, const int* sid, const int* eid, const int* ntp,
                  void* C, int E, int N, int num_valid, int top_k, int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk,
                  int grid, cudaStream_t st, int nocomp) {
  constexpr int BN = 16 * NW, TILEB = BN * BKB * 2;
  size_t smem = 1024 + (size_t)STAGES * TILEB + 16 * ACTP + 256 * 4 + 64;
  static bool attr = false;
  if (!attr) { if (cudaFuncSetAttribute(moe_up_kernel<NW, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 3000; attr = true; }
  int err = 0; CUtensorMap mw = wmap(W, E, N, BN, err); if (err) return 1000 + err;
  moe_up_kernel<NW, STAGES><<<grid, 32 * (NW + 1), smem, st>>>(mw, (const uint8_t*)A, As, Ws, sid, eid, ntp, (__nv_bfloat16*)C, N,
                                                             num_valid, top_k, as_sm, as_sk, ws_se, ws_sn, ws_sk, nocomp);
  return (int)cudaGetLastError();
}

// cfg = NW * 10 + STAGES (BN = 16*NW); grid = persistent CTAs
extern "C" int moe_up(unsigned long long A, unsigned long long As, unsigned long long W, unsigned long long Ws,
                      unsigned long long sid, unsigned long long eid, unsigned long long ntp, unsigned long long C,
                      int E, int N, int num_valid, int top_k, int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk,
                      int cfg, int grid, unsigned long long stream) {
  auto st = (cudaStream_t)stream; const int nc = cfg >= 1000; cfg %= 1000;   // cfg + 1000: no-compute diagnostic
#define CU(nw, stg) case nw * 10 + stg: return launch<nw, stg>((const void*)A, (const float*)As, (const void*)W, (const float*)Ws, (const int*)sid, (const int*)eid, (const int*)ntp, (void*)C, E, N, num_valid, top_k, as_sm, as_sk, ws_se, ws_sn, ws_sk, grid, st, nc);
  switch (cfg) {
    CU(4, 2) CU(4, 3) CU(4, 4) CU(4, 6) CU(8, 2) CU(8, 3) CU(2, 4) CU(2, 6) CU(2, 8)
    default: return -2;
  }
#undef CU
}

// ======================================================================================================================
// moe_up2: contiguous weight rows. One stage = 16 whole weight rows (16 x 2048 B = 32 KB) fetched by ONE 3-D TMA box
// (dims: 128 B, rows, 16 k blocks; strides 2048 / 128 -> box (128, 16, 16), smem [16 kb][16 rows][128 B] so the 128-B
// swizzle line index is kb*16 + row and ldmatrix stays conflict-free). moe_up loads 128-B x BN-row boxes, i.e. 128 B
// out of every 2 KB row per op, and its loader alone reaches only 49-61 GB/s/SM at 40 SM (job 851479).
// Work unit = (expert block m, 16 weight rows); NW consumer warps split the 16 k blocks (KPW = 16/NW each) and reduce
// their partial C^T tiles through smem at the end of the unit.
template <int NW, int STAGES>
__global__ void __launch_bounds__(32 * (NW + 1))
moe_up2_kernel(const __grid_constant__ CUtensorMap mapW, const uint8_t* __restrict__ A, const float* __restrict__ As,
               const float* __restrict__ Ws, const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids,
               const int* __restrict__ ntp, __nv_bfloat16* __restrict__ C, int N, int num_valid, int top_k,
               int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk, int nocomp) {
  constexpr int TILEB = 16 * KDIM, NKB = KDIM / BKB, KPW = NKB / NW;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* full = (uint64_t*)sm; uint64_t* empty = full + STAGES;
  unsigned char* wbuf = sm + 1024;
  unsigned char* act = wbuf + (size_t)STAGES * TILEB;
  float* sas = (float*)(act + 16 * ACTP);
  float* red = sas + 256;                                           // [NW][16 rows][16 slots]
  int* slot_tok = (int*)(red + NW * 256);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nblk = ntp[0] / 16, ntn = N / 16, units = nblk * ntn;
  const int u0 = (int)((long long)units * blockIdx.x / gridDim.x), u1 = (int)((long long)units * (blockIdx.x + 1) / gridDim.x);
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (warp == NW) {
    int it = 0;
    for (int u = u0; u < u1; ++u) {
      const int m = u / ntn, nt = u % ntn, e = expert_ids[m];
      if (e < 0) continue;
      const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
      mbar_wait(&empty[s], ph ^ 1);
      if (lane == 0) {
        mbar_expect_tx(&full[s], (uint32_t)TILEB);
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                     :: "r"(s32(wbuf + (size_t)s * TILEB)), "l"(&mapW), "r"(0), "r"(e * N + nt * 16), "r"(0), "r"(s32(&full[s])) : "memory");
      }
      __syncwarp(); ++it;
    }
    return;
  }
  const int g = lane >> 2, t = lane & 3, mi = lane >> 3, ri = lane & 7;
  int it = 0, cur_m = -1;
  for (int u = u0; u < u1; ++u) {
    const int m = u / ntn, nt = u % ntn, e = expert_ids[m];
    if (m != cur_m) {
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
      if (threadIdx.x < 16) { const int sid = sorted_ids[m * 16 + threadIdx.x]; slot_tok[threadIdx.x] = sid < num_valid ? sid / top_k : -1; }
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
      for (int idx = threadIdx.x; idx < 16 * (KDIM / 16); idx += 32 * NW) {
        const int r = idx / (KDIM / 16), c = idx % (KDIM / 16); const int tk = slot_tok[r];
        uint4 v = make_uint4(0, 0, 0, 0);
        if (tk >= 0) v = *reinterpret_cast<const uint4*>(A + (size_t)tk * KDIM + c * 16);
        *reinterpret_cast<uint4*>(act + r * ACTP + c * 16) = v;
      }
      for (int idx = threadIdx.x; idx < 256; idx += 32 * NW) {
        const int r = idx / 16, kb = idx % 16; const int tk = slot_tok[r];
        sas[idx] = tk >= 0 ? As[(size_t)tk * as_sm + (size_t)kb * as_sk] : 0.f;
      }
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
      cur_m = m;
    }
    const int nrow0 = nt * 16;
    if (e < 0) {
      for (int idx = threadIdx.x; idx < 256; idx += 32 * NW) { const int r = idx / 16; if (slot_tok[r] >= 0) C[(size_t)(m * 16 + r) * N + nrow0 + idx % 16] = __float2bfloat16(0.f); }
      continue;
    }
    float wsv[KPW];
    const float* wsr = Ws + (size_t)e * ws_se + (size_t)(nrow0 / 128) * ws_sn;
#pragma unroll
    for (int q = 0; q < KPW; ++q) wsv[q] = __ldg(wsr + (size_t)(warp * KPW + q) * ws_sk);
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
    mbar_wait(&full[s], ph);
    if (!nocomp) {
      const uint32_t wb = s32(wbuf + (size_t)s * TILEB);
      const int row = ri + (mi & 1) * 8;
#pragma unroll
      for (int q = 0; q < KPW; ++q) {
        const int kb = warp * KPW + q;
        float p[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ch = 2 * j + (mi >> 1);
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, wb + (uint32_t)((kb * 16 + row) * 128 + ((ch ^ (row & 7)) << 4)));
#pragma unroll
          for (int h8 = 0; h8 < 2; ++h8) {
            const unsigned char* ar = act + (h8 * 8 + g) * ACTP + kb * BKB + 32 * j + 4 * t;
            mma_fp8(p[h8], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(ar), *reinterpret_cast<const uint32_t*>(ar + 16));
          }
        }
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8) {
          const float sa0 = sas[(h8 * 8 + 2 * t) * 16 + kb] * wsv[q], sa1 = sas[(h8 * 8 + 2 * t + 1) * 16 + kb] * wsv[q];
          acc[h8][0] += p[h8][0] * sa0; acc[h8][1] += p[h8][1] * sa1; acc[h8][2] += p[h8][2] * sa0; acc[h8][3] += p[h8][3] * sa1;
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    ++it;
    // reduce the NW split-K partials: red[w][row][slot]
    float* rw = red + warp * 256;
#pragma unroll
    for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
      for (int c = 0; c < 4; ++c) rw[(g + (c >> 1) * 8) * 16 + h8 * 8 + 2 * t + (c & 1)] = acc[h8][c];
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
    for (int idx = threadIdx.x; idx < 256; idx += 32 * NW) {
      const int row = idx / 16, sl = idx % 16;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[w * 256 + idx];
      if (slot_tok[sl] >= 0 && !nocomp) C[(size_t)(m * 16 + sl) * N + nrow0 + row] = __float2bfloat16(v);
    }
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
  }
}

static CUtensorMap wmap3(const void* w, int E, int N, int& err) {
  static std::map<std::tuple<const void*, int, int>, CUtensorMap> cache;
  auto key = std::make_tuple(w, E, N);
  auto it = cache.find(key); if (it != cache.end()) return it->second;
  CUtensorMap m;
  cuuint64_t dims[3] = {(cuuint64_t)BKB, (cuuint64_t)E * N, (cuuint64_t)(KDIM / BKB)};
  cuuint64_t strides[2] = {(cuuint64_t)KDIM, (cuuint64_t)BKB};
  cuuint32_t box[3] = {BKB, 16, KDIM / BKB}, es[3] = {1, 1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(w), dims, strides, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) err = (int)r;
  cache[key] = m; return m;
}

template <int NW, int STAGES>
static int launch2(const void* A, const float* As, const void* W, const float* Ws, const int* sid, const int* eid, const int* ntp,
                   void* C, int E, int N, int num_valid, int top_k, int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk,
                   int grid, cudaStream_t st, int nocomp) {
  size_t smem = 1024 + (size_t)STAGES * 16 * KDIM + 16 * ACTP + 256 * 4 + NW * 256 * 4 + 64;
  static bool attr = false;
  if (!attr) { if (cudaFuncSetAttribute(moe_up2_kernel<NW, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 3000; attr = true; }
  int err = 0; CUtensorMap mw = wmap3(W, E, N, err); if (err) return 1000 + err;
  moe_up2_kernel<NW, STAGES><<<grid, 32 * (NW + 1), smem, st>>>(mw, (const uint8_t*)A, As, Ws, sid, eid, ntp, (__nv_bfloat16*)C, N,
                                                              num_valid, top_k, as_sm, as_sk, ws_se, ws_sn, ws_sk, nocomp);
  return (int)cudaGetLastError();
}

// cfg = NW * 10 + STAGES (+1000: no-compute diagnostic); grid = persistent CTAs
extern "C" int moe_up2(unsigned long long A, unsigned long long As, unsigned long long W, unsigned long long Ws,
                       unsigned long long sid, unsigned long long eid, unsigned long long ntp, unsigned long long C,
                       int E, int N, int num_valid, int top_k, int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk,
                       int cfg, int grid, unsigned long long stream) {
  auto st = (cudaStream_t)stream; const int nc = cfg >= 1000; cfg %= 1000;
#define CU2(nw, stg) case nw * 10 + stg: return launch2<nw, stg>((const void*)A, (const float*)As, (const void*)W, (const float*)Ws, (const int*)sid, (const int*)eid, (const int*)ntp, (void*)C, E, N, num_valid, top_k, as_sm, as_sk, ws_se, ws_sn, ws_sk, grid, st, nc);
  switch (cfg) {
    CU2(4, 2) CU2(4, 3) CU2(4, 4) CU2(4, 5) CU2(8, 2) CU2(8, 3) CU2(8, 4) CU2(8, 5) CU2(16, 3) CU2(16, 5) CU2(2, 2) CU2(2, 3)
    default: return -2;
  }
#undef CU2
}

// ======================================================================================================================
// moe_up3: no split-K, no per-unit barrier. Unit = (expert block m, 16 weight rows) = 2 stages of 16 rows x 1 KB
// (3-D box (128, 16, 8 k blocks), 16 KB). Units are dealt round-robin to the NW consumer warps; a warp computes its
// whole unit alone (4 independent MMA chains per k block for ILP) and writes C directly, so the ring is consumed by
// up to NW units at once while the remaining STAGES - NW slots load. The block activations live in two smem buffers
// (by m parity); all consumer warps sync once per round of NW units to swap in a new block.
// (moe_up2 with split-K and a per-unit smem reduction reached only 16-25 GB/s/SM at 40 SM: per-unit fixed cost.)
template <int NW, int STAGES>
__global__ void __launch_bounds__(32 * (NW + 1))
moe_up3_kernel(const __grid_constant__ CUtensorMap mapW, const uint8_t* __restrict__ A, const float* __restrict__ As,
               const float* __restrict__ Ws, const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids,
               const int* __restrict__ ntp, __nv_bfloat16* __restrict__ C, int N, int num_valid, int top_k,
               int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk, int nocomp) {
  constexpr int SKB = 8, TILEB = 16 * SKB * BKB;                    // stage: 16 rows x 8 k blocks = 16 KB
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* full = (uint64_t*)sm; uint64_t* empty = full + STAGES;
  unsigned char* wbuf = sm + 1024;
  unsigned char* act = wbuf + (size_t)STAGES * TILEB;               // [2][16][ACTP]
  float* sas = (float*)(act + 2 * 16 * ACTP);                       // [2][16][16]
  int* stok = (int*)(sas + 512);                                    // [2][16]
  int* bufm = stok + 32;                                            // [2]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nblk = ntp[0] / 16, ntn = N / 16, units = nblk * ntn;
  const int u0 = (int)((long long)units * blockIdx.x / gridDim.x), u1 = (int)((long long)units * (blockIdx.x + 1) / gridDim.x);
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); }
    bufm[0] = bufm[1] = -1;
    asm volatile("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (warp == NW) {
    int it = 0;
    for (int u = u0; u < u1; ++u) {
      const int m = u / ntn, nt = u % ntn, e = expert_ids[m];
      if (e < 0) continue;
      for (int hk = 0; hk < 2; ++hk, ++it) {
        const int s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        if (lane == 0) {
          mbar_expect_tx(&full[s], (uint32_t)TILEB);
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                       :: "r"(s32(wbuf + (size_t)s * TILEB)), "l"(&mapW), "r"(0), "r"(e * N + nt * 16), "r"(hk * SKB), "r"(s32(&full[s])) : "memory");
        }
        __syncwarp();
      }
    }
    return;
  }
  const int g = lane >> 2, t = lane & 3, mi = lane >> 3, ri = lane & 7;
  int vcount = 0;                                                   // valid units before the current one (ring position / 2)
  for (int r0 = u0; r0 < u1; r0 += NW) {
    // round of units [r0, r0 + NW): make sure both of its blocks are resident
    asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
    const int mlo = r0 / ntn, mhi = min(u1 - 1, r0 + NW - 1) / ntn;
    for (int mm = mlo; mm <= mhi; ++mm) {
      const int bi = mm & 1;
      if (bufm[bi] == mm) continue;
      if (threadIdx.x < 16) { const int sid = sorted_ids[mm * 16 + threadIdx.x]; stok[bi * 16 + threadIdx.x] = sid < num_valid ? sid / top_k : -1; }
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
      for (int idx = threadIdx.x; idx < 16 * (KDIM / 16); idx += 32 * NW) {
        const int rr = idx / (KDIM / 16), c = idx % (KDIM / 16); const int tk = stok[bi * 16 + rr];
        uint4 v = make_uint4(0, 0, 0, 0);
        if (tk >= 0) v = *reinterpret_cast<const uint4*>(A + (size_t)tk * KDIM + c * 16);
        *reinterpret_cast<uint4*>(act + (bi * 16 + rr) * ACTP + c * 16) = v;
      }
      for (int idx = threadIdx.x; idx < 256; idx += 32 * NW) {
        const int rr = idx / 16, kb = idx % 16; const int tk = stok[bi * 16 + rr];
        sas[bi * 256 + idx] = tk >= 0 ? As[(size_t)tk * as_sm + (size_t)kb * as_sk] : 0.f;
      }
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
      if (threadIdx.x == 0) bufm[bi] = mm;
      asm volatile("bar.sync 1, %0;" :: "n"(32 * NW));
    }
    // this warp's unit of the round, and the ring position of it (count the valid units before it)
    const int u = r0 + warp;
    int vb = vcount;
    for (int q = r0; q < u && q < u1; ++q) vb += expert_ids[q / ntn] >= 0;
    for (int q = r0; q < min(u1, r0 + NW); ++q) vcount += expert_ids[q / ntn] >= 0;
    if (u >= u1) continue;
    const int m = u / ntn, nt = u % ntn, e = expert_ids[m], bi = m & 1, nrow0 = nt * 16;
    const unsigned char* ab = act + bi * 16 * ACTP; const float* sb = sas + bi * 256; const int* tb = stok + bi * 16;
    if (e < 0) {
      for (int idx = lane; idx < 256; idx += 32) { const int sl = idx / 16; if (tb[sl] >= 0) C[(size_t)(m * 16 + sl) * N + nrow0 + idx % 16] = __float2bfloat16(0.f); }
      continue;
    }
    const float* wsr = Ws + (size_t)e * ws_se + (size_t)(nrow0 / 128) * ws_sn;
    float wsv[16];
#pragma unroll
    for (int kb = 0; kb < 16; ++kb) wsv[kb] = __ldg(wsr + (size_t)kb * ws_sk);
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int row = ri + (mi & 1) * 8;
#pragma unroll
    for (int hk = 0; hk < 2; ++hk) {
      const int it = 2 * vb + hk, s = it % STAGES; const uint32_t ph = (it / STAGES) & 1;
      mbar_wait(&full[s], ph);
      if (!nocomp) {
        const uint32_t wb = s32(wbuf + (size_t)s * TILEB);
#pragma unroll
        for (int q = 0; q < SKB; ++q) {
          const int kb = hk * SKB + q;
          float p[4][2][4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int ch = 2 * j + (mi >> 1);
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, wb + (uint32_t)((q * 16 + row) * 128 + ((ch ^ (row & 7)) << 4)));
#pragma unroll
            for (int h8 = 0; h8 < 2; ++h8) {
              p[j][h8][0] = p[j][h8][1] = p[j][h8][2] = p[j][h8][3] = 0.f;
              const unsigned char* ar = ab + (h8 * 8 + g) * ACTP + kb * BKB + 32 * j + 4 * t;
              mma_fp8(p[j][h8], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(ar), *reinterpret_cast<const uint32_t*>(ar + 16));
            }
          }
#pragma unroll
          for (int h8 = 0; h8 < 2; ++h8) {
            const float sa0 = sb[(h8 * 8 + 2 * t) * 16 + kb] * wsv[kb], sa1 = sb[(h8 * 8 + 2 * t + 1) * 16 + kb] * wsv[kb];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const float pp = (p[0][h8][c] + p[1][h8][c]) + (p[2][h8][c] + p[3][h8][c]);
              acc[h8][c] += pp * ((c & 1) ? sa1 : sa0);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
    }
    if (!nocomp) {
#pragma unroll
      for (int h8 = 0; h8 < 2; ++h8)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int sl = h8 * 8 + 2 * t + (c & 1), n = nrow0 + g + (c >> 1) * 8;
          if (tb[sl] >= 0) C[(size_t)(m * 16 + sl) * N + n] = __float2bfloat16(acc[h8][c]);
        }
    }
  }
}

static CUtensorMap wmap3h(const void* w, int E, int N, int& err) {
  static std::map<std::tuple<const void*, int, int>, CUtensorMap> cache;
  auto key = std::make_tuple(w, E, N);
  auto it = cache.find(key); if (it != cache.end()) return it->second;
  CUtensorMap m;
  cuuint64_t dims[3] = {(cuuint64_t)BKB, (cuuint64_t)E * N, (cuuint64_t)(KDIM / BKB)};
  cuuint64_t strides[2] = {(cuuint64_t)KDIM, (cuuint64_t)BKB};
  cuuint32_t box[3] = {BKB, 16, 8}, es[3] = {1, 1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(w), dims, strides, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) err = (int)r;
  cache[key] = m; return m;
}

template <int NW, int STAGES>
static int launch3(const void* A, const float* As, const void* W, const float* Ws, const int* sid, const int* eid, const int* ntp,
                   void* C, int E, int N, int num_valid, int top_k, int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk,
                   int grid, cudaStream_t st, int nocomp) {
  size_t smem = 1024 + (size_t)STAGES * 16 * 8 * BKB + 2 * 16 * ACTP + 512 * 4 + 34 * 4 + 64;
  static bool attr = false;
  if (!attr) { if (cudaFuncSetAttribute(moe_up3_kernel<NW, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 3000; attr = true; }
  int err = 0; CUtensorMap mw = wmap3h(W, E, N, err); if (err) return 1000 + err;
  moe_up3_kernel<NW, STAGES><<<grid, 32 * (NW + 1), smem, st>>>(mw, (const uint8_t*)A, As, Ws, sid, eid, ntp, (__nv_bfloat16*)C, N,
                                                              num_valid, top_k, as_sm, as_sk, ws_se, ws_sn, ws_sk, nocomp);
  return (int)cudaGetLastError();
}

// cfg = NW * 100 + STAGES (+ 10000 no-compute diagnostic)
extern "C" int moe_up3(unsigned long long A, unsigned long long As, unsigned long long W, unsigned long long Ws,
                       unsigned long long sid, unsigned long long eid, unsigned long long ntp, unsigned long long C,
                       int E, int N, int num_valid, int top_k, int as_sm, int as_sk, int ws_se, int ws_sn, int ws_sk,
                       int cfg, int grid, unsigned long long stream) {
  auto st = (cudaStream_t)stream; const int nc = cfg >= 10000; cfg %= 10000;
#define CU3(nw, stg) case nw * 100 + stg: return launch3<nw, stg>((const void*)A, (const float*)As, (const void*)W, (const float*)Ws, (const int*)sid, (const int*)eid, (const int*)ntp, (void*)C, E, N, num_valid, top_k, as_sm, as_sk, ws_se, ws_sn, ws_sk, grid, st, nc);
  switch (cfg) {
    CU3(4, 8) CU3(4, 10) CU3(6, 10) CU3(8, 10) CU3(8, 9) CU3(2, 4) CU3(2, 5) CU3(3, 5) CU3(4, 5)
    default: return -2;
  }
#undef CU3
}
