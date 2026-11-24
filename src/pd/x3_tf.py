"""x3_tf.py -- teacher-forced decode logits for the decode-attention backends (no server; sglang.benchmark.one_batch's
load_model / extend / decode). bs = 32 real-text prompts (x3_textset.json) + 32 random-id prompts, 1,024 prompt tokens
each, page 256, CUDA graphs on. The FA3 run generates greedily and saves the token stream (--gen); every other run
feeds exactly that stream (teacher forcing) and saves the logits of every decode step.
  FA3 : --attention-backend fa3                    v3 : same + PYTHONPATH=pyhook10 VP_DEC_ATTN=v3
  FlashInfer : --prefill-attention-backend fa3 --decode-attention-backend flashinfer
Prefill is FA3 in all three, so the prefill logits must be bitwise identical (checked by x3_tf_cmp.py).
usage: python x3_tf.py <server args> --batch-size 64 --tf-out DIR --tf-tag NAME [--tf-gen] [--tf-steps 32]"""
import argparse, json, os, random, sys, time
from array import array
import torch
import sglang.benchmark.one_batch as ob

def work(server_args, port_args, bench_args, gpu_id, tp_rank):
    from sglang.srt.runtime_context import publish
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams
    publish(server_args, role="scheduler")
    initialize_moe_config(); initialize_fp8_gemm_config(); initialize_fp4_gemm_config()
    mr, tok = ob.load_model(server_args, port_args, gpu_id, tp_rank)
    L, BS = 1024, 64
    texts = [c["conversations"][0]["value"] for c in json.load(open(A.tf_text))]
    ids = []
    for t in texts:
        x = tok.encode(t)
        if len(x) >= L: ids.append(x[:L])
        if len(ids) == BS // 2: break
    rng = random.Random(9)
    while len(ids) < BS: ids.append([rng.randrange(1000, 100000) for _ in range(L)])
    sp = SamplingParams(temperature=0, max_new_tokens=A.tf_steps + 2)
    reqs = []
    for i, x in enumerate(ids):
        r = Req(rid=i, origin_input_text="", origin_input_ids=array("q", x), sampling_params=sp)
        r.full_untruncated_fill_ids = r.origin_input_ids; r.logprob_start_len = -1
        r.set_extend_range(0, len(x)); reqs.append(r)
    nxt, plog, batch = mr.extend(reqs)
    torch.save(plog.to(torch.bfloat16).cpu(), os.path.join(A.tf_out, f"{A.tf_tag}.prefill.pt"))
    tokf = os.path.join(A.tf_out, "forced_tokens.pt")
    if A.tf_gen:
        forced = [nxt.clone()]
    else:
        forced = torch.load(tokf).cuda().unbind(0)
    out = []
    cur = forced[0]
    for s in range(A.tf_steps):
        nt, lg = mr.decode(cur, batch)
        out.append(lg.to(torch.bfloat16).cpu())
        if A.tf_gen:
            cur = nt.clone(); forced.append(cur)
        else:
            cur = forced[s + 1]
    torch.save(torch.stack(out), os.path.join(A.tf_out, f"{A.tf_tag}.decode.pt"))
    if A.tf_gen: torch.save(torch.stack(forced).cpu(), tokf)
    print(f"x3_tf {A.tf_tag}: attn_backend={type(mr.torch_runner.attn_backend).__name__ if hasattr(mr, 'torch_runner') else '?'} "
          f"steps {A.tf_steps} bs {BS} saved", flush=True)
    mr.cleanup(batch)

p = argparse.ArgumentParser()
ob.ServerArgs.add_cli_args(p); ob.BenchArgs.add_cli_args(p)
p.add_argument("--tf-out", required=True); p.add_argument("--tf-tag", required=True); p.add_argument("--tf-gen", action="store_true")
p.add_argument("--tf-steps", type=int, default=32); p.add_argument("--tf-text", required=True)
A = p.parse_args(); os.makedirs(A.tf_out, exist_ok=True)
ob.latency_test = work
ob.main(ob.ServerArgs.from_cli_args(A), ob.BenchArgs.from_cli_args(A))
