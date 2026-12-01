"""apply_yld.py -- vPower "bounded yield" changes to the stock sgl-attn FA3 (hopper/), on top of apply_vp.py.
All changes are inert unless the TU is compiled with the macros below (only the bf16 paged TU is rebuilt with them).
  VP_YIELD=1  VarlenDynamicPersistentTileScheduler takes EVERY tile (including the first one per CTA, which stock
              derives from blockIdx.x) from a global counter vp_yield_ctrl[1] instead of the per-call semaphore, and
              before each claim reads a yield flag vp_yield_ctrl[0]: if the flag is set (and the ignore word [3] is 0)
              the CTA claims nothing and exits after the tile it already holds. Because tiles are only ever handed
              out by the counter, a second launch with the same arguments (counter NOT reset) finishes exactly the
              tiles the first launch left. The host resets [1] (stream write) before each fresh call.
              The claim happens where stock prefetches the next tile: at the end of the producer's K/V load loop
              for the current tile, i.e. at most ~1 tile before the CTA would start the next one.
              [2] counts the CTAs that exited because of the flag. extern "C" vp_yield_ctrl_ptr() -> device address.
  VP_NP=1     prefill (non-split) uses SingleTileScheduler: grid = tiles, one tile per CTA (not persistent).
usage: python apply_yld.py <hopper dir>
"""
import sys, os
H = sys.argv[1]

def edit(fn, old, new, count=1, after=None):
    p = os.path.join(H, fn); s = open(p).read()
    if after is not None:
        i = s.index(after); head, tail = s[:i], s[i:]
        assert tail.count(old) >= 1, (fn, old[:80])
        tail = tail.replace(old, new, 1); s = head + tail
    else:
        assert s.count(old) == count, (fn, old[:80], s.count(old))
        s = s.replace(old, new)
    open(p, "w").write(s)

TOP = r'''#ifndef VP_YIELD
#define VP_YIELD 0
#endif
#if VP_YIELD
// vPower bounded yield: [0] yield flag, [1] tile counter, [2] CTA exits caused by the flag, [3] ignore the flag
__device__ int vp_yield_ctrl[8];
extern "C" __attribute__((visibility("default"))) void* vp_yield_ctrl_ptr() {
    void* p = nullptr; cudaGetSymbolAddress(&p, vp_yield_ctrl); return p;
}
static __device__ __forceinline__ int vp_claim() {
    if (__ldcv(&vp_yield_ctrl[0]) != 0 && __ldcv(&vp_yield_ctrl[3]) == 0) { atomicAdd(&vp_yield_ctrl[2], 1); return 1 << 29; }
    return atomicAdd(&vp_yield_ctrl[1], 1);
}
#endif

namespace flash {
'''
edit("tile_scheduler.hpp", '#include "utils.h"\n\nnamespace flash {\n', '#include "utils.h"\n\n' + TOP)

# first tile of each CTA: from the counter (stock: blockIdx.x)
edit("tile_scheduler.hpp",
     "            WorkTileInfo work_info = tile_idx_to_work_tile(params, int(blockIdx.x), {0, 0, 0, 0});\n",
     "#if VP_YIELD\n"
     "            int vp_t0 = 0;\n"
     "            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) { vp_t0 = vp_claim(); }\n"
     "            vp_t0 = __shfl_sync(0xffffffff, vp_t0, 0);\n"
     "            WorkTileInfo work_info = tile_idx_to_work_tile(params, vp_t0, {0, 0, 0, 0});\n"
     "#else\n"
     "            WorkTileInfo work_info = tile_idx_to_work_tile(params, int(blockIdx.x), {0, 0, 0, 0});\n"
     "#endif\n")
# next tiles (the Varlen scheduler's prefetch, i.e. the occurrence after its class declaration)
edit("tile_scheduler.hpp",
     "            current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);\n",
     "#if VP_YIELD\n"
     "            current_work.tile_idx = vp_claim();\n"
     "#else\n"
     "            current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);\n"
     "#endif\n",
     after="class VarlenDynamicPersistentTileScheduler")

# non-persistent prefill
edit("flash_fwd_launch_template.h", "#pragma once\n", "#pragma once\n#ifndef VP_NP\n#define VP_NP 0\n#endif\n")
edit("flash_fwd_launch_template.h",
     "    static constexpr bool UsePersistentScheduler = Arch >= 90 ? !(Split && !Varlen) : ((Is_causal && !Varlen) || (Varlen && Split));\n",
     "    static constexpr bool UsePersistentScheduler = (VP_NP && !Split) ? false : (Arch >= 90 ? !(Split && !Varlen) : ((Is_causal && !Varlen) || (Varlen && Split)));\n")
print("apply_yld ok")
