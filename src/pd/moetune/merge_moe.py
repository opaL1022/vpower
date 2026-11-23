"""merge_moe.py -- assemble tune_moe.py results (M<M>.json) into SGLang fused_moe config files for SGLANG_MOE_CONFIG_DIR:
<dst>/configs/triton_<ver>/E=128,N=768,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json (+ _down.json)
usage: python3 merge_moe.py <results dir> <dst dir> [--triton 3.7.1] [--E 128 --N 768 --device NVIDIA_H200]
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--triton", default="3.7.1"); ap.add_argument("--E", type=int, default=128)
ap.add_argument("--N", type=int, default=768); ap.add_argument("--device", default="NVIDIA_H200")
a = ap.parse_args()
recs = sorted((json.load(open(f)) for f in glob.glob(os.path.join(a.src, "M*.json"))), key=lambda r: r["M"])
up = {str(r["M"]): r["up"] for r in recs}
down = {str(r["M"]): r["down"] for r in recs}
d = os.path.join(a.dst, "configs", "triton_" + a.triton.replace(".", "_")); os.makedirs(d, exist_ok=True)
base = f"E={a.E},N={a.N},device_name={a.device},dtype=fp8_w8a8,block_shape=[128, 128]"
json.dump(up, open(os.path.join(d, base + ".json"), "w"), indent=4)
json.dump(down, open(os.path.join(d, base + "_down.json"), "w"), indent=4)
print(f"{len(recs)} M values -> {d}")
for r in recs:
    print(f"M={r['M']:5d} up BM{r['up']['BLOCK_SIZE_M']} BN{r['up']['BLOCK_SIZE_N']} w{r['up']['num_warps']} s{r['up']['num_stages']}"
          f"{' TMA' if r['up'].get('USE_TMA') else ''} {r['t_up_us']:.1f}us | down BM{r['down']['BLOCK_SIZE_M']} "
          f"BN{r['down']['BLOCK_SIZE_N']} w{r['down']['num_warps']} s{r['down']['num_stages']}"
          f"{' TMA' if r['down'].get('USE_TMA') else ''} {r['t_down_us']:.1f}us")
