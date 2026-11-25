"""lp_probe.py -- first-decode-step check: greedy /generate with output logprobs for N prompts (same prompts for every
arm), saved for a cross-arm comparison of the first generated tokens and their logprobs.
usage: python lp_probe.py <port> <prompts json (ShareGPT format)> <out.json> [n=8] [new_tokens=16]"""
import json, sys, urllib.request
port, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
k = int(sys.argv[5]) if len(sys.argv) > 5 else 16
data = json.load(open(src))[:n]
res = []
for d in data:
    body = {"text": d["conversations"][0]["value"], "sampling_params": {"temperature": 0, "max_new_tokens": k},
            "return_logprob": True, "top_logprobs_num": 5}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    mi = r.get("meta_info", {})
    res.append({"text": r.get("text"), "output_token_logprobs": mi.get("output_token_logprobs"),
                "output_top_logprobs": mi.get("output_top_logprobs"), "spec_verify_ct": mi.get("spec_verify_ct")})
json.dump(res, open(out, "w"))
print(f"lp_probe: {len(res)} prompts -> {out}")
