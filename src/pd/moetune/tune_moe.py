"""tune_moe.py -- drive SGLang v0.5.19 benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton_sep.py for a list
of M values on one GPU, without ray (stubbed: only the single-worker path is used) and without touching the venv.
Each M -> <out>/M<M>.json = {"up": cfg, "down": cfg, "t_up_us": .., "t_down_us": ..}. merge_moe.py assembles the
SGLang config files (up + independent _down) for SGLANG_MOE_CONFIG_DIR.
usage: python tune_moe.py --tuner-dir <.../fused_moe_triton> --model <path> --topk-ids-dir <dir> --out <dir> --M 16 32 ...
       [--up-tma]  (also search up-projection TMA; down TMA is always searched by the tuner)
"""
import argparse, json, os, sys, time, types

ap = argparse.ArgumentParser()
ap.add_argument("--tuner-dir", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--topk-ids-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--M", type=int, nargs="+", required=True)
ap.add_argument("--up-tma", action="store_true")
ap.add_argument("--block-k", type=int, default=128, help="restrict BLOCK_SIZE_K (FP8 block quant is 128x128)")
ap.add_argument("--stages", type=int, nargs="+", default=[3, 4, 5])
ap.add_argument("--groups", type=int, nargs="+", default=[1, 16, 32])
a = ap.parse_args()

# --- ray stub (the tuner imports ray at module level; the single-batch path never uses it)
ray = types.ModuleType("ray"); ray.init = lambda *x, **k: None; ray.get = lambda x: x
ray.remote = lambda *x, **k: (lambda c: c); ray.available_resources = lambda: {"GPU": 1}
exp = types.ModuleType("ray.experimental"); tq = types.ModuleType("ray.experimental.tqdm_ray")
from tqdm import tqdm as _tqdm
tq.tqdm = lambda it, **k: _tqdm(it, mininterval=30, **k)
sys.modules.update({"ray": ray, "ray.experimental": exp, "ray.experimental.tqdm_ray": tq})
sys.path.insert(0, a.tuner_dir)

import torch
import tuning_fused_moe_triton_sep as T
from common_utils import get_configs_compute_bound, get_model_config, sort_config
from sglang.srt.server_args import ServerArgs

os.makedirs(a.out, exist_ok=True)
server_args = ServerArgs(model_path=a.model, tp_size=1, ep_size=1)
mc = get_model_config(a.model, 1, 1, False, a.topk_ids_dir)
print("model config:", {k: v for k, v in mc.items() if k != "dtype"}, flush=True)
full = [c for c in get_configs_compute_bound() if c["BLOCK_SIZE_K"] == a.block_k
        and c["num_stages"] in a.stages and c["GROUP_SIZE_M"] in a.groups]


def space_for(M):
    # BLOCK_SIZE_M candidates by total token count M (tokens x top-8 spread over 128 experts)
    bms = [16, 32, 64] if M <= 256 else ([32, 64, 128] if M <= 2048 else [64, 128, 256])
    return [c for c in full if c["BLOCK_SIZE_M"] in bms]
print(f"search space: {len(full)} configs before BLOCK_M pruning (BLOCK_SIZE_K={a.block_k}, stages {a.stages}, "
      f"groups {a.groups}), up TMA search: {a.up_tma}", flush=True)
w = T.BenchmarkWorker(0, server_args)
for M in a.M:
    t0 = time.time()
    space = space_for(M)
    print(f"M={M}: {len(space)} configs, BLOCK_M {sorted({c['BLOCK_SIZE_M'] for c in space})}", flush=True)
    up, down, tu, td = w.tune(M, mc["num_experts"], mc["shard_intermediate_size"], mc["hidden_size"], mc["topk"],
                              mc["dtype"], True, False, False, False, mc["block_shape"], space, a.topk_ids_dir, 1,
                              enable_up_tma=a.up_tma)
    rec = dict(M=M, up=sort_config(up) | ({"USE_TMA": up["USE_TMA"]} if "USE_TMA" in up else {}),
               down=sort_config(down) | ({"USE_TMA": down["USE_TMA"]} if "USE_TMA" in down else {}),
               t_up_us=tu, t_down_us=td, secs=time.time() - t0)
    json.dump(rec, open(os.path.join(a.out, f"M{M}.json"), "w"), indent=1)
    print(f"M={M}: up {rec['up']} {tu:.1f} us | down {rec['down']} {td:.1f} us | {rec['secs']:.0f} s", flush=True)
