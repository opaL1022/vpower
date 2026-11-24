"""x3_tf_cmp.py -- compare teacher-forced decode logits of v3 and FlashInfer against FA3 (x3_tf.py outputs).
Per (step, row): max |logit diff| over the vocabulary, FA3 top-1 margin (top1 - top2), argmax agreement.
Rows 0..31 are real text, 32..63 random ids.  usage: python x3_tf_cmp.py DIR"""
import sys, os, json, torch
d = sys.argv[1]
ref = torch.load(os.path.join(d, "fa3.decode.pt")).float()          # [steps, bs, vocab]
rp = torch.load(os.path.join(d, "fa3.prefill.pt")).float()
top2 = ref.topk(2, dim=-1).values; margin = top2[..., 0] - top2[..., 1]
q = lambda t, p: float(torch.quantile(t.flatten().float(), p))
print(f"FA3 top-1 margin: median {q(margin, 0.5):.3f}  p10 {q(margin, 0.1):.3f}  p1 {q(margin, 0.01):.4f}  "
      f"share < 0.1: {float((margin < 0.1).float().mean()):.3f}")
res = {}
for tag in ("v3", "v6", "fi", "fa3r"):
    f = os.path.join(d, f"{tag}.decode.pt")
    if not os.path.exists(f): continue
    x = torch.load(f).float(); px = torch.load(os.path.join(d, f"{tag}.prefill.pt")).float()
    diff = (x - ref).abs().amax(-1)                                   # [steps, bs]
    agree = (x.argmax(-1) == ref.argmax(-1)).float()
    r = {"prefill_bitwise": bool(torch.equal(px, rp)),
         "maxdiff_median": q(diff, 0.5), "maxdiff_p90": q(diff, 0.9), "maxdiff_p99": q(diff, 0.99), "maxdiff_max": float(diff.max()),
         "argmax_agree": float(agree.mean()),
         "text_rows_median": q(diff[:, :32], 0.5), "random_rows_median": q(diff[:, 32:], 0.5),
         "per_step_median": [round(float(v), 3) for v in diff.median(1).values],
         "worst_rows": [int(i) for i in diff.amax(0).topk(5).indices], "worst_row_max": [round(float(v), 3) for v in diff.amax(0).topk(5).values],
         "flips_with_margin_gt_diff": int(((agree == 0) & (margin > 2 * diff)).sum())}
    res[tag] = r
    print(tag, json.dumps({k: v for k, v in r.items() if k != "per_step_median"}))
    print("   per-step median max|diff|:", r["per_step_median"])
json.dump(res, open(os.path.join(d, "tf_cmp.json"), "w"))
