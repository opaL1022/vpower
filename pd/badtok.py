#!/usr/bin/env python3
"""badtok.py -- list token ids whose byte string is not valid UTF-8 by itself (GPT-2 byte-level BPE vocab in a GGUF).
Why: llama-server (this build) throws inside nlohmann::json dump when a streamed chunk contains invalid UTF-8
(e.g. a partial multi-byte token followed by an unrelated token); the SSE stream is then cut and the task cancelled
(seen as "common_chat_peg_parse: unparsed Content-only output" + "cancel task" in the server log, ~2-5% of requests
with random-token prompts).  pdbench bans these tokens with logit_bias (-inf), so every sampled token is valid UTF-8
on its own and the concatenation stays valid.  Same ban for every arm; it does not change any GPU work.
usage: badtok.py model.gguf > badtok_<model>.json
"""
import json, struct, sys

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

f = open(sys.argv[1], "rb")
def rd(fmt):
    s = struct.calcsize(fmt); return struct.unpack("<" + fmt, f.read(s))
def rstr():
    (n,) = rd("Q"); return f.read(n).decode("utf-8", errors="surrogateescape")
SZ = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def rval(t):
    if t == 8: return rstr()
    if t == 9:
        (et,) = rd("I"); (n,) = rd("Q")
        if et == 8: return [rstr() for _ in range(n)]
        return [rd(SZ[et])[0] for _ in range(n)]
    return rd(SZ[t])[0]
magic = f.read(4); assert magic == b"GGUF"
(ver,) = rd("I"); (nt,) = rd("Q"); (nkv,) = rd("Q")
meta = {}
for _ in range(nkv):
    k = rstr(); (t,) = rd("I"); v = rval(t)
    meta[k] = v
    if k == "tokenizer.ggml.token_type":
        pass
assert meta.get("tokenizer.ggml.model") == "gpt2", meta.get("tokenizer.ggml.model")
toks = meta["tokenizer.ggml.tokens"]; ttype = meta.get("tokenizer.ggml.token_type", [1] * len(toks))
dec = bytes_to_unicode()
bad = []
for i, (s, ty) in enumerate(zip(toks, ttype)):
    if ty != 1:  # only normal tokens are byte-level encoded
        continue
    try:
        bytes(dec[c] for c in s).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        bad.append(i)
print(json.dumps({"model": sys.argv[1].split("/")[-1], "n_vocab": len(toks), "bad": bad}))
print(f"{len(bad)} of {len(toks)} tokens are not valid UTF-8 alone", file=sys.stderr)
