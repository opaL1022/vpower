"""yld_pm_ncu.py -- DRAM bytes per call of the pmoe pressurer (fused_moe M=2048, as yld_pm.py / yld_lat.py) for the byte model in
yld_pm_an.py. Run under ncu (job script):
  ncu --nvtx --nvtx-include "pm/" --cache-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
      --csv --page raw --log-file ncu_pm.csv python yld_pm_ncu.py
Warm-up calls are outside the NVTX range; NCALL calls (default 2) inside it, each followed by a sync. The analysis divides the summed
bytes by NCALL. Whole device (no green context): the byte count of a call does not depend on how many SMs run it (L2 hit pattern
may; noted in MEASURE).
"""
import os, torch
dev = torch.device("cuda")
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
E, H, I, TOP = 128, 2048, 768, 8
gen = torch.Generator(device=dev); gen.manual_seed(7)
mcfg = MoeRunnerConfig(inplace=True)
w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn); w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01; s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
tkp = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(2048)]).to(torch.int32)
rp = StandardTopKOutput(topk_weights=torch.full((2048, TOP), 1 / TOP, device=dev), topk_ids=tkp, router_logits=torch.zeros(2048, E, device=dev))
xp0 = torch.randn(2048, H, device=dev, dtype=torch.bfloat16); xp = xp0.clone()
def pmoe_call():
    xp.copy_(xp0)
    fused_moe(xp, w1, w2, rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
for _ in range(3): pmoe_call()
torch.cuda.synchronize()
N = int(os.environ.get("NCALL", "2"))
for _ in range(N):
    torch.cuda.nvtx.range_push("pm"); pmoe_call(); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop()
print(f"yld_pm_ncu done NCALL {N}", flush=True)
