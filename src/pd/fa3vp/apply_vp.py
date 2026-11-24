"""apply_vp.py -- vPower X3: macro-gated changes to the stock sgl-attn FA3 (hopper/) for the bf16 paged decode kernel.
All changes are inert unless the TU is compiled with the VP_FA3_* macros, and they only touch the "decode" family:
Arch 90, bf16, PagedKVNonTMA (page_size 1), one MMA warpgroup (seqlen_q * qheads_per_kvhead <= 64), no split.
  VP_FA3_STAGES=n   K/V pipeline stages (stock 2)
  VP_FA3_BLOCKN=n   kBlockN (stock 128 for paged)
  VP_FA3_MINB=2     two CTAs per SM: __launch_bounds__(256, 2), persistent grid = 2 x sm_count, registers redistributed
  VP_FA3_LOAD_REG / VP_FA3_MMA_REG   per-warpgroup setmaxnreg values when VP_FA3_MINB=2 (128*(load+mma) <= 31744)
usage: python apply_vp.py <hopper dir>
"""
import sys, os
H = sys.argv[1]

def edit(fn, old, new, count=1):
    p = os.path.join(H, fn); s = open(p).read()
    assert s.count(old) == count, (fn, old[:80], s.count(old))
    s = s.replace(old, new); open(p, "w").write(s)

MAC = """#ifndef VP_FA3_STAGES
#define VP_FA3_STAGES 0
#endif
#ifndef VP_FA3_BLOCKN
#define VP_FA3_BLOCKN 0
#endif
#ifndef VP_FA3_MINB
#define VP_FA3_MINB 1
#endif
#ifndef VP_FA3_LOAD_REG
#define VP_FA3_LOAD_REG 64
#endif
#ifndef VP_FA3_MMA_REG
#define VP_FA3_MMA_REG 184
#endif
"""
# launch template: stages / blockN for the decode family
edit("flash_fwd_launch_template.h", "#pragma once\n", "#pragma once\n" + MAC)
edit("flash_fwd_launch_template.h",
     "    static constexpr int kBlockN = Arch >= 90 ? std::get<1>(kBlockMN_RS_IntraWGOverlap) : std::get<1>(kBlockMN_kNWarps_Stages_RS);\n",
     "    static constexpr bool VP_DEC = Arch >= 90 && PagedKVNonTMA && Use_one_mma_wg && !Split && !Is_FP8;\n"
     "    static constexpr int kBlockN = (VP_DEC && VP_FA3_BLOCKN > 0) ? VP_FA3_BLOCKN : (Arch >= 90 ? std::get<1>(kBlockMN_RS_IntraWGOverlap) : std::get<1>(kBlockMN_kNWarps_Stages_RS));\n")
edit("flash_fwd_launch_template.h",
     "    static constexpr int kStages = Arch >= 90 ? 2 : std::get<3>(kBlockMN_kNWarps_Stages_RS);\n",
     "    static constexpr int kStages = Arch >= 90 ? ((VP_DEC && VP_FA3_STAGES > 0) ? VP_FA3_STAGES : 2) : std::get<3>(kBlockMN_kNWarps_Stages_RS);\n")
# kernel: 2 CTAs per SM for the decode family
edit("flash_fwd_kernel_sm90.h", "#pragma once\n", "#pragma once\n" + MAC)
edit("flash_fwd_kernel_sm90.h",
     "    static constexpr uint32_t MinBlocksPerMultiprocessor = 1;\n",
     "    static constexpr bool VP2 = VP_FA3_MINB == 2 && NumMmaWarpGroups == 1 && !Use_TMA_KV && !Split && !Is_FP8;\n"
     "    static constexpr uint32_t MinBlocksPerMultiprocessor = VP2 ? 2 : 1;\n")
edit("flash_fwd_kernel_sm90.h",
     "    static constexpr uint32_t LoadRegisterRequirement = (NumMmaWarpGroups == 1 ? 56 : (NumMmaWarpGroups == 2 ? ((Use_TMA_KV) ? 24 : 40) : 32));\n"
     "    static constexpr uint32_t MmaRegisterRequirement = (NumMmaWarpGroups == 1 ? 256 : (NumMmaWarpGroups == 2 ? ((Use_TMA_KV) ? 240 : 232) : 160));\n",
     "    static constexpr uint32_t LoadRegisterRequirement = VP2 ? uint32_t(VP_FA3_LOAD_REG) : (NumMmaWarpGroups == 1 ? 56 : (NumMmaWarpGroups == 2 ? ((Use_TMA_KV) ? 24 : 40) : 32));\n"
     "    static constexpr uint32_t MmaRegisterRequirement = VP2 ? uint32_t(VP_FA3_MMA_REG) : (NumMmaWarpGroups == 1 ? 256 : (NumMmaWarpGroups == 2 ? ((Use_TMA_KV) ? 240 : 232) : 160));\n"
     "    static_assert(!VP2 || 128 * (LoadRegisterRequirement + MmaRegisterRequirement) <= 31744, \"VP 2-CTA register budget\");\n")
edit("flash_fwd_kernel_sm90.h",
     "        return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.sm_count);\n",
     "        return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.sm_count * int(MinBlocksPerMultiprocessor));\n")
print("apply_vp: ok")
