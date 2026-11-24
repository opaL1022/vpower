# pdm.py -- same-GPU PD measurement gates M1-M4 (Qwen3-30B-A3B FP8, SGLang 0.5.19, single H200).
# Measurement only. Builds on sglang.benchmark.one_batch (load_model / ScheduleBatch / ForwardBatch, no server).
#
# Mixed batch path: one EXTEND ScheduleBatch whose reqs are [prefill chunk req] + bs decode reqs, each decode req
# being a 1-token extend over its cached context (prefix_indices = its KV slots, extend_range = (L, L+1)).
# This is the shape ScheduleBatch.mix_with_running builds (MIXED), and eager_runner.execute rewrites MIXED -> EXTEND
# on non-NPU, so the kernels are the same as SGLang's --enable-mixed-chunk path.
#
# Timing: torch.cuda.Event in forward pre/post hooks (decoder layer, qkv_proj, attn, o_proj, mlp, mlp.gate,
# mlp.experts). Each timed forward is preceded by torch.cuda._sleep() long enough that the CPU enqueues the whole
# forward before the GPU starts it ("queue-ahead"), so event intervals are GPU execution time without CPU launch
# gaps. Validity: the start event must still be pending when the CPU finishes enqueuing (else flagged qa_ok=0).
# Production reference: same decode reqs as a DECODE batch replayed through SGLang's decode CUDA graph.
#
# usage: python pdm.py <sglang server args> --vp-mode smoke|m1m2|m3|m4 --vp-out DIR [--vp-reps 5]
import os, sys, json, time, random, argparse, glob, statistics, traceback, collections
from array import array
import numpy as np
import torch

import sglang.benchmark.one_batch as ob
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.runtime_context import get_schedule

VP = None  # parsed vp args
OUT = None
LOG = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        LOG.write(s + "\n"); LOG.flush()


def dump(name, obj):
    with open(os.path.join(OUT, name), "a") as f:
        f.write(json.dumps(obj) + "\n")


# ---------------------------------------------------------------- corpus
def build_corpus(tok, need):
    files = []
    roots = [os.path.dirname(os.path.dirname(ob.__file__)), "/usr/share/doc"]
    for r in roots:
        for ext in ("md", "rst", "txt"):
            files += glob.glob(os.path.join(r, "**", "*." + ext), recursive=True)
    files = sorted(set(files))
    random.Random(0).shuffle(files)
    ids, nbytes = [], 0
    for f in files:
        try:
            t = open(f, errors="ignore").read()
        except Exception:
            continue
        if len(t) < 2000:
            continue
        ids += tok.encode(t)
        nbytes += len(t)
        if len(ids) >= need:
            break
    log(f"corpus: {len(ids)} tokens from {nbytes} bytes of md/rst/txt (need {need})")
    while len(ids) < need:
        ids = ids + ids
    return np.array(ids, dtype=np.int64)


# ---------------------------------------------------------------- batch construction
class Ctx:
    """A request whose KV for its first L tokens has been computed (real prefill)."""
    def __init__(self, ids, L, req):
        self.ids, self.L, self.req = ids, L, req

    def slots(self, mr, c):
        return mr.req_to_token_pool.req_to_token[self.req.kv.req_pool_idx, :c].to(torch.int64).clone()


_rid = [0]


def mkreq(ids):
    _rid[0] += 1
    sp = SamplingParams(temperature=0, max_new_tokens=1)
    r = Req(rid=f"r{_rid[0]}", origin_input_text="", origin_input_ids=array("q", [int(x) for x in ids]),
            sampling_params=sp)
    r.full_untruncated_fill_ids = r.origin_input_ids
    r.logprob_start_len = -1
    return r


def tree(mr):
    return ob.TreeCacheNamespace(page_size=get_schedule().page_size, device=mr.device,
                                 token_to_kv_pool_allocator=mr.token_to_kv_pool_allocator)


def sched_batch(mr, reqs):
    b = ScheduleBatch.init_new(reqs=reqs, req_to_token_pool=mr.req_to_token_pool,
                               token_to_kv_pool_allocator=mr.token_to_kv_pool_allocator, tree_cache=tree(mr),
                               model_config=mr.model_config, enable_overlap=False,
                               spec_algorithm=SpeculativeAlgorithm.NONE)
    b.prepare_for_extend()
    ob._maybe_prepare_mlp_sync_batch(b, mr)
    if b.input_ids is None and getattr(b, "prefill_input_ids_cpu", None) is not None:
        b.input_ids = b.prefill_input_ids_cpu.to(b.device, non_blocking=True)
        b.prefill_input_ids_cpu = None
    return b


@torch.no_grad()
def build_ctx(mr, corpus, off, L, n_req, group):
    """Real prefill of n_req contexts of L tokens each (group reqs per extend). Returns list of Ctx."""
    out = []
    for g in range(0, n_req, group):
        reqs, idss = [], []
        for i in range(g, min(n_req, g + group)):
            ids = corpus[off: off + L + 1]; off += L + 7
            r = mkreq(ids); r.set_extend_range(0, L)
            reqs.append(r); idss.append(ids)
        b = sched_batch(mr, reqs)
        fb = ForwardBatch.init_new(b, mr, return_hidden_states_before_norm=False)
        mr.forward(fb)
        for r, ids in zip(reqs, idss):
            out.append(Ctx(ids, L, r))
    torch.cuda.synchronize()
    return out, off


class Step:
    """A constructed batch: optional prefill chunk (n new tokens over c cached) + decode reqs (1-token extends)."""
    def __init__(self, mr, dec, pctx, c, n, corpus_off, corpus, mode="extend"):
        self.mr, self.bs, self.c, self.n = mr, len(dec), c, n
        reqs = []
        if n > 0:
            new = corpus[corpus_off: corpus_off + n]
            pre = pctx.ids[:c] if c > 0 else np.zeros(0, dtype=np.int64)
            r = mkreq(np.concatenate([pre, new]))
            if c > 0:
                r.prefix_indices = pctx.slots(mr, c)
            r.set_extend_range(c, c + n)
            reqs.append(r)
        for d in dec:
            r = mkreq(d.ids[: d.L + 1])
            r.prefix_indices = d.slots(mr, d.L)
            r.set_extend_range(d.L, d.L + 1)
            reqs.append(r)
        self.reqs = reqs
        self.b = sched_batch(mr, reqs)
        if mode == "decode":
            self.b.forward_mode = ForwardMode.DECODE
        self.fb = ForwardBatch.init_new(self.b, mr, return_hidden_states_before_norm=False)
        self.mode = mode

    def free(self):
        mr = self.mr
        try:
            mr.token_to_kv_pool_allocator.free(self.b.out_cache_loc)
        except Exception as e:
            log("free kv failed", e)
        for r in self.reqs:
            try:
                mr.req_to_token_pool.free(r)
            except Exception:
                try:
                    mr.req_to_token_pool.free_rows([r.kv.req_pool_idx])
                except Exception as e:
                    log("free row failed", e)


# ---------------------------------------------------------------- hooks / timing
class Timer:
    KEYS = ("layer", "qkv", "attn", "o", "mlp", "gate", "experts")

    def __init__(self, model):
        self.on = False
        self.recs = []  # (key, layer, 'b'/'e', event)
        self.topk = None  # list of topk_ids per layer when capturing
        self.nvtx = False
        self.seg = 6
        self.pauses = []; self.seg_start = None; self.qa_bad = 0
        layers = model.model.layers
        self.nl = len(layers)
        for i, L in enumerate(layers):
            mods = {"layer": L, "qkv": L.self_attn.qkv_proj, "attn": L.self_attn.attn, "o": L.self_attn.o_proj,
                    "mlp": L.mlp}
            if hasattr(L.mlp, "gate"):
                mods["gate"] = L.mlp.gate
            if hasattr(L.mlp, "experts"):
                mods["experts"] = L.mlp.experts
            for k, m in mods.items():
                m.register_forward_pre_hook(self._pre(k, i))
                m.register_forward_hook(self._post(k, i))
            if hasattr(L.mlp, "topk"):
                L.mlp.topk.register_forward_hook(self._topk(i))

    def _pause(self):
        """Segmented queue-ahead: CUDA's launch queue holds only ~1k entries, so a whole 48-layer forward cannot be
        queued behind one sleep. Every SEG layers: check the previous segment was fully enqueued before the GPU
        reached it (its start marker still pending), then enqueue another sleep bracketed by pause events that are
        subtracted from the step total."""
        if self.seg_start is not None and self.seg_start.query():
            self.qa_bad += 1
        pb = torch.cuda.Event(enable_timing=True); pb.record()
        sleep_ms(SEG_MS[0])
        pe = torch.cuda.Event(enable_timing=True); pe.record()
        self.pauses.append((pb, pe)); self.seg_start = pe

    def _ev(self, k, i, be):
        if self.on and self.seg and k == "layer" and be == "b" and i > 0 and i % self.seg == 0:
            self._pause()
        if self.on:
            e = torch.cuda.Event(enable_timing=True); e.record(); self.recs.append((k, i, be, e))
        if self.nvtx:
            if be == "b":
                torch.cuda.nvtx.range_push(f"L{i}:{k}")
            else:
                torch.cuda.nvtx.range_pop()

    def _pre(self, k, i):
        def f(m, a):
            self._ev(k, i, "b")
        return f

    def _post(self, k, i):
        def f(m, a, o):
            self._ev(k, i, "e")
        return f

    def _topk(self, i):
        def f(m, a, o):
            if self.topk is not None:
                ids = getattr(o, "topk_ids", None)
                if ids is None and isinstance(o, (tuple, list)):
                    ids = o[1]
                self.topk.append(ids.detach().clone())
        return f

    def summarize(self, t0):
        """per-key totals (ms) summed over layers + per-layer lists, relative to start event t0."""
        torch.cuda.synchronize()
        beg = {}
        tot = {k: 0.0 for k in self.KEYS}
        per = {k: [0.0] * self.nl for k in self.KEYS}
        for k, i, be, e in self.recs:
            if be == "b":
                beg[(k, i)] = e
            else:
                b = beg.pop((k, i), None)
                if b is not None:
                    dt = b.elapsed_time(e)
                    tot[k] += dt; per[k][i] += dt
        self.recs = []
        return tot, per


def sleep_ms(ms):
    torch.cuda._sleep(int(ms * 1.98e6))


QA_MS = [80.0]
SEG_MS = [40.0]


@torch.no_grad()
def timed_forward(mr, T, fb, hooks=True):
    """One forward with segmented queue-ahead (see Timer._pause). total = GPU time from start to end minus pauses."""
    torch.cuda.synchronize()
    sleep_ms(QA_MS[0])
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    T.pauses = []; T.seg_start = s; T.qa_bad = 0
    T.on = hooks
    c0 = time.perf_counter()
    mr.forward(fb)
    cpu = (time.perf_counter() - c0) * 1e3
    T.on = False
    if T.seg_start.query():
        T.qa_bad += 1
    e.record()
    torch.cuda.synchronize()
    paused = sum(pb.elapsed_time(pe) for pb, pe in T.pauses)
    tot = s.elapsed_time(e) - paused
    keys, per = T.summarize(s)
    qa_ok = T.qa_bad == 0
    if not qa_ok:
        QA_MS[0] = min(1000.0, QA_MS[0] * 1.5)
        SEG_MS[0] = min(500.0, SEG_MS[0] * 1.5)
    return dict(total=tot, cpu=cpu, qa_ok=int(qa_ok), keys=keys, per=per, npause=len(T.pauses), paused=paused)


@torch.no_grad()
def plain_forward(mr, fb):
    """Production-style timing: no hooks, no queue-ahead (CPU launch included). Used for graph DECODE."""
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); out = mr.forward(fb); e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e), out


def gpu_state():
    try:
        import pynvml
        pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or 0))
        return dict(sm=pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                    pw=pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
                    tc=pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                    rs=int(pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)))
    except Exception:
        return {}


def med(xs):
    return statistics.median(xs) if xs else float("nan")


# ---------------------------------------------------------------- experiments
def argmax_logits(out):
    lo = out.logits_output.next_token_logits
    return lo.argmax(-1).tolist()


@torch.no_grad()
def check_correctness(mr, T, dec):
    """1-token-extend construction (eager) vs DECODE batch (decode CUDA graph) on the same reqs: argmax must match."""
    st_e = Step(mr, dec, None, 0, 0, 0, None, mode="extend")
    out_e = mr.forward(st_e.fb); a_e = argmax_logits(out_e)
    st_d = Step(mr, dec, None, 0, 0, 0, None, mode="decode")
    out_d = mr.forward(st_d.fb); a_d = argmax_logits(out_d)
    torch.cuda.synchronize()
    agree = sum(int(x == y) for x, y in zip(a_e, a_d))
    # real next token in corpus (ids[L]) vs model argmax at position L-1 is not checked here; this is path parity.
    log(f"correctness: extend-1 vs DECODE argmax agree {agree}/{len(a_e)}  (sample {a_e[:4]} vs {a_d[:4]})")
    st_e.free(); st_d.free()
    return agree, len(a_e)


@torch.no_grad()
def expert_counts(mr, T, step):
    """unique experts per layer: decode rows, prefill rows, union (decode rows are the last bs rows)."""
    T.topk = []
    mr.forward(step.fb)
    torch.cuda.synchronize()
    res = []
    for ids in T.topk:
        d = ids[ids.shape[0] - step.bs:]
        p = ids[: ids.shape[0] - step.bs]
        nd = int(torch.unique(d).numel()) if d.numel() else 0
        np_ = int(torch.unique(p).numel()) if p.numel() else 0
        nu = int(torch.unique(ids).numel())
        res.append((nd, np_, nu))
    T.topk = None
    return res


def m1m2(mr, T, corpus, dec_all, pctx, off, reps, bss, ns, m2cfg, L):
    configs = []
    for bs in bss:
        for n in ns:
            configs.append(("m1", bs, 0, n))
    for (bs, c, n) in m2cfg:
        configs.append(("m2", bs, c, n))
    # Steps are built on demand and freed right after use (req_to_token rows are limited); each config keeps a
    # fixed corpus offset so the prefill tokens are identical across rounds.
    coff = {}
    for cfg in configs:
        coff[cfg] = off; off += cfg[3] + 3

    def mk(cfg):
        if cfg[0] == "dec":
            return Step(mr, dec_all[:cfg[1]], None, 0, 0, 0, None, mode="decode")
        _, bs, c, n = cfg
        return Step(mr, dec_all[:bs], pctx, c, n, coff[cfg], corpus)

    dcfgs = [("dec", bs, 0, 0) for bs in bss]
    # warmup (shapes, JIT, autotune) x2 for every config
    for w in range(2):
        for cfg in configs + dcfgs:
            st = mk(cfg)
            if cfg[0] == "dec":
                plain_forward(mr, st.fb)
            else:
                timed_forward(mr, T, st.fb)
            st.free()
    QA_MS[0], SEG_MS[0] = 100.0, 40.0  # warmup JIT inflated the adaptive sleeps; restart from modest values
    log(f"warmup done; queue-ahead sleep reset to {QA_MS[0]:.0f}/{SEG_MS[0]:.0f} ms")
    # expert coverage (untimed)
    for cfg in configs:
        if cfg[0] != "m1":
            continue
        st = mk(cfg)
        ec = expert_counts(mr, T, st)
        st.free()
        dump("experts.jsonl", dict(bs=cfg[1], c=cfg[2], n=cfg[3], corpus="text", per_layer=ec,
                                   mean_dec=float(np.mean([x[0] for x in ec])),
                                   mean_pre=float(np.mean([x[1] for x in ec])),
                                   mean_union=float(np.mean([x[2] for x in ec]))))
    # random-ids control for expert coverage (prefill tokens random, decode reqs unchanged)
    rnd = np.random.RandomState(1).randint(0, 10000, size=len(corpus)).astype(np.int64)
    for bs in bss:
        for n in (64, 512, 2048):
            if n not in ns:
                continue
            st = Step(mr, dec_all[:bs], pctx, 0, n, 0, rnd)
            ec = expert_counts(mr, T, st)
            dump("experts.jsonl", dict(bs=bs, c=0, n=n, corpus="random_prefill_only", per_layer=ec,
                                       mean_dec=float(np.mean([x[0] for x in ec])),
                                       mean_pre=float(np.mean([x[1] for x in ec])),
                                       mean_union=float(np.mean([x[2] for x in ec]))))
            st.free()
    # timed rounds, shuffled order each round
    for rep in range(reps):
        order = list(configs) + dcfgs
        random.Random(100 + rep).shuffle(order)
        for cfg in order:
            g = gpu_state()
            st = mk(cfg)
            if cfg[0] == "dec":
                ms, _ = plain_forward(mr, st.fb)
                dump("m1m2.jsonl", dict(kind="graph_decode", bs=cfg[1], c=0, n=0, rep=rep, total=ms, gpu=g,
                                        t=time.time()))
            else:
                r = timed_forward(mr, T, st.fb)
                dump("m1m2.jsonl", dict(kind=cfg[0], bs=cfg[1], c=cfg[2], n=cfg[3], rep=rep, total=r["total"],
                                        cpu=r["cpu"], qa_ok=r["qa_ok"], keys=r["keys"], npause=r["npause"],
                                        paused=r["paused"], qa_ms=QA_MS[0], seg_ms=SEG_MS[0], gpu=g, t=time.time()))
            st.free()
        log(f"round {rep} done")
    # eager reference without queue-ahead (CPU launch included) per m1 config
    for cfg in configs:
        if cfg[0] != "m1":
            continue
        st = mk(cfg)
        ms, _ = plain_forward(mr, st.fb)
        st.free()
        dump("m1m2.jsonl", dict(kind="eager_wall", bs=cfg[1], c=cfg[2], n=cfg[3], rep=0, total=ms))
    return off


# ---- M3: attention-only replay on two streams
@torch.no_grad()
def m3(mr, T, corpus, dec_all, pctx, off, reps, bss, pcfg, L):
    from sglang.srt.model_executor.forward_context import forward_context, ForwardContext
    be = mr.attn_backend
    layers = [l.self_attn.attn for l in mr.model.model.layers]
    nl = len(layers)
    hq, hk, hd = layers[0].tp_q_head_num, layers[0].tp_k_head_num, layers[0].qk_head_dim
    dev = torch.device("cuda")
    sD = torch.cuda.Stream(priority=-1)   # high priority (decode)
    sD0 = torch.cuda.Stream(priority=0)   # same priority variant
    sP = torch.cuda.Stream(priority=0)
    main = torch.cuda.current_stream()

    def mk(st):
        T_ = st.fb.input_ids.shape[0]
        q = torch.randn(T_, hq * hd, device=dev, dtype=torch.bfloat16)
        k = torch.randn(T_, hk * hd, device=dev, dtype=torch.bfloat16)
        v = torch.randn(T_, hk * hd, device=dev, dtype=torch.bfloat16)
        be.init_forward_metadata(st.fb)
        return dict(st=st, q=q, k=k, v=v, md=be.forward_metadata)

    def call(x, li):
        be.forward_metadata = x["md"]
        return be.forward(x["q"], x["k"], x["v"], layers[li], x["st"].fb, save_kv_cache=True)

    D = {}
    for bs in bss:
        mode = "decode"
        try:
            D[bs] = mk(Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="decode"))
            with forward_context(ForwardContext(attn_backend=be)):
                call(D[bs], 0)
        except Exception as e:
            log(f"m3: DECODE-mode decode attention failed ({e}); falling back to 1-token extend")
            mode = "extend"
            D[bs] = mk(Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="extend"))
        D[bs]["mode"] = mode
    P = {}
    for (c, n) in pcfg:
        P[(c, n)] = mk(Step(mr, [], pctx, c, n, off, corpus)); off += n + 3
    torch.cuda.synchronize()

    def run(kind, d, p, sDx):
        """kind: D (decode alone), P (prefill alone), C (concurrent; layer-synchronous)."""
        torch.cuda.synchronize()
        sleep_ms(QA_MS[0])
        evs = []
        t0 = torch.cuda.Event(enable_timing=True); t0.record(main)
        c0 = time.perf_counter()
        seg_start, bad = t0, 0
        with forward_context(ForwardContext(attn_backend=be)):
            for li in range(nl):
                if li > 0 and li % 8 == 0:  # segmented queue-ahead (launch queue depth), sleeps outside layer spans
                    if seg_start.query():
                        bad += 1
                    sleep_ms(SEG_MS[0])
                    seg_start = torch.cuda.Event(enable_timing=True); seg_start.record(main)
                st = torch.cuda.Event(enable_timing=True); st.record(main)
                de = pe = None
                if kind in ("D", "C"):
                    sDx.wait_event(st)
                    with torch.cuda.stream(sDx):
                        call(d, li)
                        de = torch.cuda.Event(enable_timing=True); de.record(sDx)
                    main.wait_event(de)
                if kind in ("P", "C"):
                    sP.wait_event(st)
                    with torch.cuda.stream(sP):
                        call(p, li)
                        pe = torch.cuda.Event(enable_timing=True); pe.record(sP)
                    main.wait_event(pe)
                jn = torch.cuda.Event(enable_timing=True); jn.record(main)
                evs.append((st, de, pe, jn))
        cpu = (time.perf_counter() - c0) * 1e3
        if seg_start.query():
            bad += 1
        qa_ok = bad == 0
        torch.cuda.synchronize()
        if not qa_ok:
            QA_MS[0] = min(1000.0, QA_MS[0] * 1.5); SEG_MS[0] = min(500.0, SEG_MS[0] * 1.5)
        lay = []
        for st, de, pe, jn in evs:
            lay.append(dict(span=st.elapsed_time(jn), d=st.elapsed_time(de) if de else None,
                            p=st.elapsed_time(pe) if pe else None))
        return dict(lay=lay, qa_ok=int(qa_ok), cpu=cpu, total=t0.elapsed_time(evs[-1][3]))

    # warmup
    for w in range(2):
        for bs in bss:
            run("D", D[bs], None, sD)
        for k in P:
            run("P", None, P[k], sD)
        run("C", D[bss[0]], P[pcfg[0]], sD)
    QA_MS[0], SEG_MS[0] = 100.0, 40.0
    log(f"m3 warmup done; decode attention mode: {[D[b]['mode'] for b in bss]}")
    for rep in range(reps):
        jobs = []
        for bs in bss:
            jobs.append(("D", bs, None, "prio"))
        for k in P:
            jobs.append(("P", None, k, "prio"))
        for bs in bss:
            for k in P:
                jobs.append(("C", bs, k, "prio"))
                jobs.append(("C", bs, k, "same"))
        random.Random(200 + rep).shuffle(jobs)
        for kind, bs, k, pr in jobs:
            r = run(kind, D[bs] if bs else None, P[k] if k else None, sD if pr == "prio" else sD0)
            sm = lambda key: sum(x[key] for x in r["lay"] if x[key] is not None)
            dump("m3.jsonl", dict(kind=kind, bs=bs, c=k[0] if k else None, n=k[1] if k else None, prio=pr,
                                  rep=rep, qa_ok=r["qa_ok"], cpu=r["cpu"], total=r["total"],
                                  span=sm("span"), d=sm("d"), p=sm("p"),
                                  lay=r["lay"], gpu=gpu_state()))
        log(f"m3 round {rep} done")
    for x in list(D.values()) + list(P.values()):
        x["st"].free()
    return off



# ---- ART: split M1 artifacts. (a) mixed-batch attention: fused FA3 extend over decode+prefill rows vs split
# (decode rows via DECODE-mode decode path + prefill rows via prefill-only extend), same stream, per layer.
# (b) MoE: replay each layer's real mlp input (captured from the mixed forward) with (i) default config for M=bs+n,
# (ii) config forced to the one chosen for M=bs, (iii) decode rows only; plus logged fused_moe configs and padding.
@torch.no_grad()
def art(mr, T, corpus, dec_all, off, reps, bss, ns):
    from sglang.srt.model_executor.forward_context import forward_context, ForwardContext
    import sglang.srt.layers.attention.flashattention_backend as fab
    be = mr.attn_backend
    layers = mr.model.model.layers
    attn = [l.self_attn.attn for l in layers]
    nl = len(layers)
    hq, hk, hd = attn[0].tp_q_head_num, attn[0].tp_k_head_num, attn[0].qk_head_dim
    dev = torch.device("cuda")
    # FA3 call logging
    falog = []
    orig_fa = fab.flash_attn_with_kvcache
    def fa_wrap(*a, **k):
        if FALOG[0]:
            q = k.get("q", a[0] if a else None)
            falog.append(dict(q=list(q.shape), max_seqlen_q=k.get("max_seqlen_q"), num_splits=k.get("num_splits"),
                              pack_gqa=k.get("pack_gqa"), sched=k.get("scheduler_metadata") is not None,
                              varlen=k.get("cu_seqlens_q") is not None))
        return orig_fa(*a, **k)
    fab.flash_attn_with_kvcache = fa_wrap
    is_moe = hasattr(layers[0].mlp, "experts")
    cfglog = []
    if is_moe:
        import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe as fm
        from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
        orig_cfg = fm.try_get_optimal_moe_config
        def cfg_wrap(*a, **k):
            r = orig_cfg(*a, **k)
            if FALOG[0]:
                M = a[4] if len(a) > 4 else k.get("M")
                c = r[0] if isinstance(r, tuple) else r
                cfglog.append(dict(M=M, cfg=dict(c)))
            return r
        fm.try_get_optimal_moe_config = cfg_wrap

    def mkqkv(fb):
        T_ = fb.input_ids.shape[0]
        return (torch.randn(T_, hq * hd, device=dev, dtype=torch.bfloat16),
                torch.randn(T_, hk * hd, device=dev, dtype=torch.bfloat16),
                torch.randn(T_, hk * hd, device=dev, dtype=torch.bfloat16))

    def seg_run(calls):
        """calls(li) enqueues work for layer li; returns per-layer GPU ms (segmented queue-ahead, 8 layers/segment)."""
        torch.cuda.synchronize(); sleep_ms(QA_MS[0])
        t0 = torch.cuda.Event(enable_timing=True); t0.record()
        seg, bad, evs = t0, 0, []
        for li in range(nl):
            if li > 0 and li % 8 == 0:
                if seg.query(): bad += 1
                sleep_ms(SEG_MS[0]); seg = torch.cuda.Event(enable_timing=True); seg.record()
            a = torch.cuda.Event(enable_timing=True); a.record()
            calls(li)
            b = torch.cuda.Event(enable_timing=True); b.record(); evs.append((a, b))
        if seg.query(): bad += 1
        torch.cuda.synchronize()
        if bad:
            QA_MS[0] = min(1000.0, QA_MS[0] * 1.5); SEG_MS[0] = min(500.0, SEG_MS[0] * 1.5)
        return [a.elapsed_time(b) for a, b in evs], int(bad == 0)

    for bs in bss:
        for n in ns:
            coff = off; off += n + 3
            mix = Step(mr, dec_all[:bs], None, 0, n, coff, corpus)
            dD = Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="decode")
            pP = Step(mr, [], None, 0, n, coff, corpus) if n > 0 else None
            X = {}
            for nm, st in (("mix", mix), ("D", dD), ("P", pP)):
                if st is None: continue
                be.init_forward_metadata(st.fb)
                X[nm] = (st, be.forward_metadata) + mkqkv(st.fb)
            def call(nm, li):
                st, md, q, k, v = X[nm]
                be.forward_metadata = md
                be.forward(q, k, v, attn[li], st.fb, save_kv_cache=True)
            # log FA3 args once per variant
            with forward_context(ForwardContext(attn_backend=be)):
                for nm in X:
                    FALOG[0] = True; falog.clear(); call(nm, 0); FALOG[0] = False
                    torch.cuda.synchronize()
                    dump("art_fa.jsonl", dict(bs=bs, n=n, variant=nm, calls=list(falog)))
                # kernel names + grids via profiler, layer 0
                try:
                    from torch.profiler import profile, ProfilerActivity
                    for nm in X:
                        with profile(activities=[ProfilerActivity.CUDA]) as prof:
                            call(nm, 0); torch.cuda.synchronize()
                        ks = [dict(name=e.name[:160], us=e.device_time) for e in prof.events() if e.device_type.name == "CUDA"]
                        dump("art_kern.jsonl", dict(bs=bs, n=n, variant=nm, kernels=ks))
                except Exception as e:
                    log("profiler failed", e)
                variants = {"fused": lambda li: call("mix", li),
                            "D": lambda li: call("D", li)}
                if "P" in X:
                    variants["P"] = lambda li: call("P", li)
                    variants["split"] = lambda li: (call("D", li), call("P", li))
                for w in range(3):
                    for f in variants.values(): seg_run(f)
                for rep in range(reps):
                    for vn, f in variants.items():
                        lay, ok = seg_run(f)
                        dump("art_attn.jsonl", dict(bs=bs, n=n, variant=vn, rep=rep, qa_ok=ok, total=sum(lay), lay=lay, gpu=gpu_state()))
            # (b) MoE replay
            if is_moe:
                caps = [None] * nl
                hooks = [layers[i].mlp.register_forward_pre_hook(
                    (lambda i: (lambda m, a: caps.__setitem__(i, a[0].detach().clone())))(i)) for i in range(nl)]
                T.topk = []
                mr.forward(mix.fb); torch.cuda.synchronize()
                for h in hooks: h.remove()
                topk = T.topk; T.topk = None
                M = caps[0].shape[0]
                FALOG[0] = True; cfglog.clear()
                layers[0].mlp(caps[0]); torch.cuda.synchronize()
                cfg_mix = dict(cfglog[-1]["cfg"]) if cfglog else None
                cfglog.clear(); layers[0].mlp(caps[0][M - bs:]); torch.cuda.synchronize()
                cfg_dec = dict(cfglog[-1]["cfg"]) if cfglog else None
                FALOG[0] = False
                # padding: tokens after per-expert padding to BLOCK_SIZE_M
                def padded(ids, bm):
                    cnt = torch.bincount(ids.flatten(), minlength=128).tolist()
                    return sum(((c + bm - 1) // bm) * bm for c in cnt if c > 0), sum(cnt)
                pad = []
                for i in range(nl):
                    ids = topk[i]
                    pm = padded(ids, cfg_mix["BLOCK_SIZE_M"]) if cfg_mix else None
                    pmd = padded(ids, cfg_dec["BLOCK_SIZE_M"]) if cfg_dec else None
                    pd_ = padded(ids[ids.shape[0] - bs:], cfg_dec["BLOCK_SIZE_M"]) if cfg_dec else None
                    pad.append((pm, pmd, pd_))
                dump("art_moecfg.jsonl", dict(bs=bs, n=n, M=M, cfg_mix=cfg_mix, cfg_dec=cfg_dec,
                                              pad_mix_default=[p[0] for p in pad], pad_mix_deccfg=[p[1] for p in pad],
                                              pad_dec=[p[2] for p in pad]))
                mv = {"mix_default": lambda li: layers[li].mlp(caps[li]),
                      "dec_only": lambda li: layers[li].mlp(caps[li][M - bs:])}
                if cfg_dec and cfg_mix and cfg_dec != cfg_mix:
                    def forced(li, c=cfg_dec):
                        with override_config(c):
                            layers[li].mlp(caps[li])
                    mv["mix_deccfg"] = forced
                for w in range(3):
                    for f in mv.values(): seg_run(f)
                for rep in range(reps):
                    for vn, f in mv.items():
                        lay, ok = seg_run(f)
                        dump("art_moe.jsonl", dict(bs=bs, n=n, variant=vn, rep=rep, qa_ok=ok, total=sum(lay), lay=lay, gpu=gpu_state()))
                del caps
            for st in (mix, dD, pP):
                if st is not None: st.free()
            QA_MS[0], SEG_MS[0] = 100.0, 40.0
            log(f"art bs={bs} n={n} done")
    fab.flash_attn_with_kvcache = orig_fa
    return off


FALOG = [False]


# ---- MOECFG: MoE config/padding vs coverage inside the full mixed forward (validated M1 timing path).
# For each (bs, n): mixed step with default fused_moe config (chosen for M=bs+n) vs the same step with the config forced
# (override_config) to the one SGLang picks for the decode-only batch (M=bs). Same tokens, same routing.
@torch.no_grad()
def moecfg(mr, T, corpus, dec_all, off, reps, bss, ns):
    import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe as fm
    from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
    orig = fm.try_get_optimal_moe_config
    seen = []
    def wrap(*a, **k):
        r = orig(*a, **k)
        c = r[0] if isinstance(r, tuple) else r
        seen.append(dict(c)); return r
    fm.try_get_optimal_moe_config = wrap
    cfgs = {}
    for bs in bss:
        st = Step(mr, dec_all[:bs], None, 0, 0, 0, None); seen.clear(); mr.forward(st.fb); torch.cuda.synchronize()
        cfgs[bs] = dict(seen[0]); st.free()
    log("decode-only configs", json.dumps({b: c["BLOCK_SIZE_M"] for b, c in cfgs.items()}))
    coff = {}
    for bs in bss:
        for n in ns:
            coff[(bs, n)] = off; off += n + 3
    jobs = [(bs, n, v) for bs in bss for n in ns for v in ("default", "deccfg")]
    def one(bs, n, v):
        st = Step(mr, dec_all[:bs], None, 0, n, coff[(bs, n)], corpus)
        seen.clear()
        if v == "deccfg":
            with override_config(cfgs[bs]):
                r = timed_forward(mr, T, st.fb)
        else:
            r = timed_forward(mr, T, st.fb)
        used = dict(seen[0]) if seen else None
        st.free()
        return r, used
    for w in range(2):
        for j in jobs: one(*j)
    QA_MS[0], SEG_MS[0] = 100.0, 40.0
    for rep in range(reps):
        order = list(jobs); random.Random(300 + rep).shuffle(order)
        for bs, n, v in order:
            r, used = one(bs, n, v)
            dump("moecfg.jsonl", dict(bs=bs, n=n, variant=v, rep=rep, qa_ok=r["qa_ok"], total=r["total"], keys=r["keys"],
                                      block_m=used["BLOCK_SIZE_M"] if used else None, gpu=gpu_state()))
        log(f"moecfg round {rep} done")
    fm.try_get_optimal_moe_config = orig
    return off


# ---- shared helpers for attention-replay modes
def _attn_ctx(mr):
    layers = mr.model.model.layers
    attn = [l.self_attn.attn for l in layers]
    a0 = attn[0]
    return mr.attn_backend, attn, (a0.tp_q_head_num, a0.tp_k_head_num, a0.qk_head_dim)


def _mkx(be, st, hd3, seed=0):
    hq, hk, hd = hd3
    g = torch.Generator(device="cuda").manual_seed(seed)
    T_ = st.fb.input_ids.shape[0]
    q = torch.randn(T_, hq * hd, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(T_, hk * hd, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(T_, hk * hd, device="cuda", dtype=torch.bfloat16, generator=g)
    be.init_forward_metadata(st.fb)
    return dict(st=st, md=be.forward_metadata, q=q, k=k, v=v)


def _call(be, attn, x, li, splits=None):
    be.forward_metadata = x["md"]
    if splits is None:
        return be.forward(x["q"], x["k"], x["v"], attn[li], x["st"].fb, save_kv_cache=True)
    old = be.num_splits; be.num_splits = splits
    try:
        return be.forward(x["q"], x["k"], x["v"], attn[li], x["st"].fb, save_kv_cache=True)
    finally:
        be.num_splits = old


# ---- FAFIX: does num_splits=1 for mixed batches remove the combine cost, and is it numerically identical?
@torch.no_grad()
def fafix(mr, T, corpus, dec_all, off, reps, bss, ns):
    from sglang.srt.model_executor.forward_context import forward_context, ForwardContext
    be, attn, hd3 = _attn_ctx(mr)
    nl = len(attn)
    def seg(f):
        torch.cuda.synchronize(); sleep_ms(QA_MS[0])
        evs = []
        for li in range(nl):
            if li > 0 and li % 8 == 0:
                sleep_ms(SEG_MS[0])
            a = torch.cuda.Event(enable_timing=True); a.record(); f(li)
            b = torch.cuda.Event(enable_timing=True); b.record(); evs.append((a, b))
        torch.cuda.synchronize()
        return sum(a.elapsed_time(b) for a, b in evs)
    for bs in bss:
        for n in ns:
            st = Step(mr, dec_all[:bs], None, 0, n, off, corpus); off += n + 3
            x = _mkx(be, st, hd3)
            with forward_context(ForwardContext(attn_backend=be)):
                o0 = _call(be, attn, x, 0).float().clone(); o1 = _call(be, attn, x, 0, splits=1).float().clone()
                diff = (o0 - o1).abs().max().item(); rel = ((o0 - o1).abs().max() / o0.abs().max()).item()
                for w in range(3):
                    seg(lambda li: _call(be, attn, x, li)); seg(lambda li: _call(be, attn, x, li, 1))
                t0 = [seg(lambda li: _call(be, attn, x, li)) for r in range(reps)]
                t1 = [seg(lambda li: _call(be, attn, x, li, 1)) for r in range(reps)]
            # full forward: default vs num_splits=1 on every extend call of this mixed batch
            out_a = mr.forward(st.fb).logits_output.next_token_logits.float().clone()
            old = be.num_splits; be.num_splits = 1
            out_b = mr.forward(st.fb).logits_output.next_token_logits.float().clone()
            be.num_splits = old
            agree = int((out_a.argmax(-1) == out_b.argmax(-1)).sum().item())
            ldiff = (out_a - out_b).abs().max().item()
            dump("fafix.jsonl", dict(bs=bs, n=n, attn_default=t0, attn_split1=t1, attn_maxabs=diff, attn_rel=rel,
                                     argmax_agree=agree, rows=int(out_a.shape[0]), logit_maxabs=ldiff))
            log(f"fafix bs={bs} n={n}: attn {statistics.median(t0):.2f} -> {statistics.median(t1):.2f} ms, "
                f"maxabs {diff:.3g}, argmax {agree}/{out_a.shape[0]}, logit maxabs {ldiff:.3g}")
            st.free()
    return off


# ---- GC: M3 attention replay with decode / prefill on green-context streams (vp_gc.so, 8-SM groups)
@torch.no_grad()
def gcbench(mr, T, corpus, dec_all, pctx, off, reps, bss, pcfg):
    import ctypes, json as _j
    from torch.cuda.streams import ExternalStream
    from sglang.srt.model_executor.forward_context import forward_context, ForwardContext
    lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
    be, attn, hd3 = _attn_ctx(mr)
    nl = len(attn)
    dev = torch.device("cuda")
    main = torch.cuda.current_stream()
    full_hi = torch.cuda.Stream(priority=-1); full_lo = torch.cuda.Stream(priority=0)
    def smids(s):
        buf = (ctypes.c_int * 256)(); n = lib.vp_gc_smids(ctypes.c_ulonglong(s.cuda_stream), buf, 256); return n
    splits = {}
    for ndg in (4, 6, 8):  # decode gets ndg 8-SM groups (32/48/64 SMs), prefill gets the rest
        gd = list(range(ndg)); gp = [g for g in range(16) if g not in gd]  # 15 x 8 SMs + remainder (id 15, 12 SMs)
        A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
        out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
        rc = lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms)
        if rc != 0:
            log(f"gc: vp_gc_streams failed rc={rc} for {ndg} groups"); continue
        sP = ExternalStream(stream_ptr=out[0], device=dev); sD = ExternalStream(stream_ptr=out[1], device=dev)
        splits[ndg] = (sD, sP, int(sms[1]), int(sms[0]), smids(sD), smids(sP))
        log(f"gc split {ndg}: decode {sms[1]} SMs (probe {smids(sD)}), prefill {sms[0]} SMs (probe {smids(sP)})")
    D = {bs: _mkx(be, Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="decode"), hd3) for bs in bss}
    P = {}
    for (c, n) in pcfg:
        P[(c, n)] = _mkx(be, Step(mr, [], pctx, c, n, off, corpus), hd3); off += n + 3
    def run(d, p, sD, sP):
        torch.cuda.synchronize(); sleep_ms(QA_MS[0])
        t0 = torch.cuda.Event(enable_timing=True); t0.record(main)
        seg_start, bad, evs = t0, 0, []
        with forward_context(ForwardContext(attn_backend=be)):
            for li in range(nl):
                if li > 0 and li % 8 == 0:
                    if seg_start.query(): bad += 1
                    sleep_ms(SEG_MS[0]); seg_start = torch.cuda.Event(enable_timing=True); seg_start.record(main)
                st = torch.cuda.Event(enable_timing=True); st.record(main)
                de = pe = None
                if d is not None:
                    sD.wait_event(st)
                    with torch.cuda.stream(sD):
                        _call(be, attn, d, li); de = torch.cuda.Event(enable_timing=True); de.record(sD)
                    main.wait_event(de)
                if p is not None:
                    sP.wait_event(st)
                    with torch.cuda.stream(sP):
                        _call(be, attn, p, li); pe = torch.cuda.Event(enable_timing=True); pe.record(sP)
                    main.wait_event(pe)
                jn = torch.cuda.Event(enable_timing=True); jn.record(main); evs.append((st, de, pe, jn))
        if seg_start.query(): bad += 1
        torch.cuda.synchronize()
        if bad:
            QA_MS[0] = min(1000.0, QA_MS[0] * 1.5); SEG_MS[0] = min(500.0, SEG_MS[0] * 1.5)
        span = sum(a.elapsed_time(j) for a, _, _, j in evs)
        dd = sum(a.elapsed_time(x) for a, x, _, _ in evs if x is not None)
        pp = sum(a.elapsed_time(x) for a, _, x, _ in evs if x is not None)
        return dict(span=span, d=dd, p=pp, qa_ok=int(bad == 0))
    # FA3 grid under green context (profiler, layer 0)
    try:
        from torch.profiler import profile, ProfilerActivity
        for nm, (s_, x) in {"full": (full_lo, P[pcfg[-1]]), **{f"gcP{k}": (v[1], P[pcfg[-1]]) for k, v in splits.items()},
                            **{f"gcD{k}": (v[0], D[bss[-1]]) for k, v in splits.items()}}.items():
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                with forward_context(ForwardContext(attn_backend=be)):
                    with torch.cuda.stream(s_):
                        _call(be, attn, x, 0)
                torch.cuda.synchronize()
            tf = os.path.join(OUT, "tmp", f"gc_{nm}.trace.json"); prof.export_chrome_trace(tf)
            ev = _j.load(open(tf)).get("traceEvents", [])
            ks = [dict(name=e["name"][:90], grid=e.get("args", {}).get("grid"), us=e.get("dur"))
                  for e in ev if e.get("cat") == "kernel"]
            os.remove(tf)
            dump("gc_grid.jsonl", dict(variant=nm, kernels=ks))
    except Exception as e:
        log("gc grid probe failed", repr(e))
    jobs = []
    for bs in bss:
        jobs.append(("D", bs, None, "full")); 
        for k in splits: jobs.append(("D", bs, None, k))
    for cn in pcfg:
        jobs.append(("P", None, cn, "full"))
        for k in splits: jobs.append(("P", None, cn, k))
    for bs in bss:
        for cn in pcfg:
            jobs.append(("C", bs, cn, "full"))
            for k in splits: jobs.append(("C", bs, cn, k))
    def do(kind, bs, cn, sp):
        if sp == "full":
            sD, sP = full_hi, full_lo
        else:
            sD, sP = splits[sp][0], splits[sp][1]
        return run(D[bs] if kind in ("D", "C") else None, P[cn] if kind in ("P", "C") else None, sD, sP)
    for w in range(2):
        for j in jobs: do(*j)
    QA_MS[0], SEG_MS[0] = 100.0, 40.0
    for rep in range(reps):
        order = list(jobs); random.Random(400 + rep).shuffle(order)
        for kind, bs, cn, sp in order:
            r = do(kind, bs, cn, sp)
            dump("gc.jsonl", dict(kind=kind, bs=bs, c=cn[0] if cn else None, n=cn[1] if cn else None,
                                  split=sp, dec_sms=(splits[sp][2] if sp != "full" else 132), rep=rep, **r, gpu=gpu_state()))
        log(f"gc round {rep} done")
    for x in list(D.values()) + list(P.values()):
        x["st"].free()
    return off


# ---- DUMPTOPK: real-text routing for the fused_moe tuner (tuning_fused_moe_triton_sep.py load_topk_ids naming:
# topk_ids_layer{i % 58 + 3}_idx{i // 58}.pt for i in range(100), a DeepSeek-V3 layout; we map i -> our layer i % 48,
# batch (i // 48) % 2). Two 8192-token prefills of corpus text.
@torch.no_grad()
def dumptopk(mr, T, corpus, off, outdir, n=8192):
    os.makedirs(outdir, exist_ok=True)
    caps = []
    for b in range(2):
        st = Step(mr, [], None, 0, n, off, corpus); off += n + 3
        T.topk = []; mr.forward(st.fb); torch.cuda.synchronize()
        caps.append([x.to(torch.int32).cpu() for x in T.topk]); T.topk = None; st.free()
    nl = len(caps[0])
    for i in range(100):
        t = caps[(i // nl) % 2][i % nl]
        torch.save(t.cuda(), os.path.join(outdir, f"topk_ids_layer{i % 58 + 3}_idx{i // 58}.pt"))
    log(f"dumptopk: wrote 100 files of shape {tuple(caps[0][0].shape)} to {outdir}")
    return off


# ---- GC2: partition-aware launch sizing on green contexts. Prefill-side work is either FA3 prefill attention (with or
# without sm_margin = 132 - prefill SMs, injected into flash_attn_with_kvcache) or a DeepGEMM FP8 GEMM (layer o_proj on
# n prefill tokens, with or without deep_gemm.set_num_sms(prefill SMs)). Decode attention runs on the decode partition.
# Reports alone / concurrent (layer-synchronous) times and the launched grids (torch.profiler).
@torch.no_grad()
def gc2bench(mr, T, corpus, dec_all, pctx, off, reps, bss, pcfg, gemm_ns):
    import ctypes, json as _j
    import deep_gemm
    import sglang.srt.layers.attention.flashattention_backend as fab
    from torch.cuda.streams import ExternalStream
    from sglang.srt.model_executor.forward_context import forward_context, ForwardContext
    lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
    be, attn, hd3 = _attn_ctx(mr)
    layers = mr.model.model.layers
    nl = len(attn); dev = torch.device("cuda"); main = torch.cuda.current_stream()
    NSM = torch.cuda.get_device_properties(0).multi_processor_count
    margin = [0]
    orig_fa = fab.flash_attn_with_kvcache
    def fa_wrap(*a, **k):
        if margin[0]:
            k["sm_margin"] = margin[0]
        return orig_fa(*a, **k)
    fab.flash_attn_with_kvcache = fa_wrap
    dg_default = deep_gemm.get_num_sms()
    log(f"gc2: device SMs {NSM}, deep_gemm default num_sms {dg_default}")
    splits = {}
    for ndg in (4, 6, 8):
        gd = list(range(ndg)); gp = [g for g in range(16) if g not in gd]
        A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
        out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
        if lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) != 0:
            continue
        splits[ndg] = (ExternalStream(stream_ptr=out[1], device=dev), ExternalStream(stream_ptr=out[0], device=dev),
                       int(sms[1]), int(sms[0]))
    full_hi = torch.cuda.Stream(priority=-1); full_lo = torch.cuda.Stream(priority=0)
    D = {bs: _mkx(be, Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="decode"), hd3) for bs in bss}
    P = {}
    for (c, n) in pcfg:
        P[(c, n)] = _mkx(be, Step(mr, [], pctx, c, n, off, corpus), hd3); off += n + 3
    G = {n: torch.randn(n, layers[0].self_attn.o_proj.input_size, device=dev, dtype=torch.bfloat16) for n in gemm_ns}
    # prefill-side work: ("attn", key) or ("gemm", n); limit = None (unrestricted) or #SMs of the prefill partition
    def pwork(kind, key, li, limit):
        if kind == "attn":
            margin[0] = (NSM - limit) if limit else 0
            try:
                _call(be, attn, P[key], li)
            finally:
                margin[0] = 0
        else:
            if limit:
                deep_gemm.set_num_sms(limit)
            try:
                layers[li].self_attn.o_proj(G[key])
            finally:
                if limit:
                    deep_gemm.set_num_sms(dg_default)
    def run(d, pk, sD, sP, limit):
        torch.cuda.synchronize(); sleep_ms(QA_MS[0])
        t0 = torch.cuda.Event(enable_timing=True); t0.record(main)
        seg_start, bad, evs = t0, 0, []
        with forward_context(ForwardContext(attn_backend=be)):
            for li in range(nl):
                if li > 0 and li % 8 == 0:
                    if seg_start.query(): bad += 1
                    sleep_ms(SEG_MS[0]); seg_start = torch.cuda.Event(enable_timing=True); seg_start.record(main)
                st = torch.cuda.Event(enable_timing=True); st.record(main); de = pe = None
                if d is not None:
                    sD.wait_event(st)
                    with torch.cuda.stream(sD):
                        _call(be, attn, d, li); de = torch.cuda.Event(enable_timing=True); de.record(sD)
                    main.wait_event(de)
                if pk is not None:
                    sP.wait_event(st)
                    with torch.cuda.stream(sP):
                        pwork(pk[0], pk[1], li, limit); pe = torch.cuda.Event(enable_timing=True); pe.record(sP)
                    main.wait_event(pe)
                jn = torch.cuda.Event(enable_timing=True); jn.record(main); evs.append((st, de, pe, jn))
        if seg_start.query(): bad += 1
        torch.cuda.synchronize()
        if bad:
            QA_MS[0] = min(1000.0, QA_MS[0] * 1.5); SEG_MS[0] = min(500.0, SEG_MS[0] * 1.5)
        return dict(span=sum(a.elapsed_time(j) for a, _, _, j in evs),
                    d=sum(a.elapsed_time(x) for a, x, _, _ in evs if x is not None),
                    p=sum(a.elapsed_time(x) for a, _, x, _ in evs if x is not None), qa_ok=int(bad == 0))
    pkeys = [("attn", k) for k in pcfg] + [("gemm", n) for n in gemm_ns]
    # grids (layer 0) for each prefill-side variant on each partition
    try:
        from torch.profiler import profile, ProfilerActivity
        for sp, (sD, sP, nd, npf) in list(splits.items()) + [("full", (full_hi, full_lo, NSM, NSM))]:
            for pk in pkeys:
                for lim in ((None, npf) if sp != "full" else (None,)):
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        with forward_context(ForwardContext(attn_backend=be)):
                            with torch.cuda.stream(sP):
                                pwork(pk[0], pk[1], 0, lim)
                        torch.cuda.synchronize()
                    tf = os.path.join(OUT, "tmp", "gc2.trace.json"); prof.export_chrome_trace(tf)
                    ev = _j.load(open(tf)).get("traceEvents", []); os.remove(tf)
                    ks = [dict(name=e["name"][:80], grid=e.get("args", {}).get("grid"), us=e.get("dur")) for e in ev
                          if e.get("cat") == "kernel" and ("Flash" in e["name"] or "flash" in e["name"] or "gemm" in e["name"])]
                    dump("gc2_grid.jsonl", dict(split=str(sp), prefill_sms=npf, work=list(map(str, pk)), limit=lim, kernels=ks))
    except Exception as e:
        log("gc2 grid probe failed", repr(e))
    jobs = []
    for sp in list(splits) + ["full"]:
        for bs in bss:
            jobs.append(("D", bs, None, sp, None))
        for pk in pkeys:
            for lim in ((None, "part") if sp != "full" else (None,)):
                jobs.append(("P", None, pk, sp, lim))
                for bs in bss:
                    jobs.append(("C", bs, pk, sp, lim))
    def do(kind, bs, pk, sp, lim):
        if sp == "full":
            sD, sP, npf = full_hi, full_lo, NSM
        else:
            sD, sP, _, npf = splits[sp]
        limit = npf if lim == "part" else None
        return run(D[bs] if kind in ("D", "C") else None, pk if kind in ("P", "C") else None, sD, sP, limit)
    for w in range(2):
        for j in jobs: do(*j)
    QA_MS[0], SEG_MS[0] = 100.0, 40.0
    for rep in range(reps):
        order = list(jobs); random.Random(500 + rep).shuffle(order)
        for kind, bs, pk, sp, lim in order:
            r = do(kind, bs, pk, sp, lim)
            dump("gc2.jsonl", dict(kind=kind, bs=bs, work=list(map(str, pk)) if pk else None, split=str(sp),
                                   limit=lim, rep=rep, **r, gpu=gpu_state()))
        log(f"gc2 round {rep} done")
    fab.flash_attn_with_kvcache = orig_fa
    for x in list(D.values()) + list(P.values()):
        x["st"].free()
    return off


# ---- X1DEC: real decode kernels under SM limits. DECODE-mode batch (eager, --disable-cuda-graph), forward on a
# green-context stream with K 8-SM groups (K*8 SMs) or the whole GPU; hook timing gives MoE (mlp) and FA3 decode (attn).
@torch.no_grad()
def x1dec(mr, T, dec_all, reps, bss):
    import ctypes
    from torch.cuda.streams import ExternalStream
    lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
    dev = torch.device("cuda")
    streams = {}
    for k in (1, 2, 3, 4, 6, 8, 12, 15):
        gd = list(range(k)); gp = [g for g in range(16) if g not in gd] or [15]
        A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
        out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
        if lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) != 0:
            log(f"x1dec: green ctx for {k} groups failed"); continue
        streams[int(sms[1])] = ExternalStream(stream_ptr=out[1], device=dev)
    streams[torch.cuda.get_device_properties(0).multi_processor_count] = torch.cuda.Stream()
    log(f"x1dec: SM counts {sorted(streams)}")
    for bs in bss:
        st = Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="decode")
        for w in range(2):
            for n, s_ in streams.items():
                with torch.cuda.stream(s_):
                    timed_forward(mr, T, st.fb)
        QA_MS[0], SEG_MS[0] = 100.0, 40.0
        for rep in range(reps):
            order = list(streams); random.Random(600 + rep).shuffle(order)
            for n in order:
                with torch.cuda.stream(streams[n]):
                    r = timed_forward(mr, T, st.fb)
                dump("x1dec.jsonl", dict(bs=bs, nsm=n, rep=rep, total=r["total"], keys=r["keys"], qa_ok=r["qa_ok"],
                                         gpu=gpu_state()))
        st.free()
        log(f"x1dec bs={bs} done")


# ---- DGSMS: DeepGEMM num_sms sweep on the WHOLE GPU for the dense FP8 linears (qkv_proj, o_proj), 48 layers each.
@torch.no_grad()
def dgsms(mr, reps, ns):
    import deep_gemm
    layers = mr.model.model.layers
    d0 = deep_gemm.get_num_sms()
    ref_out = {}
    mods = {"qkv": [l.self_attn.qkv_proj for l in layers], "o": [l.self_attn.o_proj for l in layers]}
    for n in ns:
        X = {k: torch.randn(n, v[0].input_size, device="cuda", dtype=torch.bfloat16) for k, v in mods.items()}
        sms_list = ([d0] + [int(x) for x in os.environ["VP_DG_SMS"].split(",") if int(x) != d0]) if os.environ.get("VP_DG_SMS") else \
            [d0, 128, 124, 120, 112, 104, 100, 96, 88, 84, 76, 66]
        for nsm in sms_list:
            deep_gemm.set_num_sms(nsm)
            for k, ms in mods.items():
                def one():
                    torch.cuda.synchronize(); sleep_ms(30)
                    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for m in ms:
                        m(X[k])
                    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1)
                one(); one()
                t = [one() for _ in range(reps)]
                # bitwise check against the default num_sms (layer 0 output; the default comes first in sms_list)
                y = ms[0](X[k]); y = y[0] if isinstance(y, tuple) else y
                if nsm == d0: ref_out[(n, k)] = y.clone()
                same = bool(torch.equal(y, ref_out[(n, k)])) if (n, k) in ref_out else None
                dump("dgsms.jsonl", dict(n=n, num_sms=nsm, default=d0, mod=k, ms=t, med=statistics.median(t), bitwise_eq_default=same))
                if os.environ.get("VP_DG_NVTX"):
                    # one labelled call (layer 0) for ncu / DG_PRINT_CONFIGS attribution
                    torch.cuda.synchronize(); print(f"[vp] DG call {k} n={n} num_sms={nsm}", flush=True)
                    torch.cuda.nvtx.range_push("dg"); torch.cuda.nvtx.range_push(f"{k}|{n}|{nsm}")
                    ms[0](X[k]); torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
            deep_gemm.set_num_sms(d0)
        log(f"dgsms n={n} done")


# ---- ASYNC: decoupled (no fences) decode and prefill loops on separate streams / green contexts.
# Single CPU thread enqueues both: decode steps (decode CUDA graph replay, DECODE-mode batch) on sD, prefill forwards
# (SGLang breakable prefill CUDA graph, attention eager inside; or fully eager with --disable-prefill-cuda-graph) on sP.
# Queues are kept a few items ahead using event.query() only (no stream waits between the two loops).
# env (read before the model is loaded, by async_preload):
#   VP_ASYNC_SPLIT = 0 (whole GPU, decode stream high priority) or K (decode on K 8-SM groups, prefill on the rest)
#   VP_ASYNC_GCCAP = 1: capture the decode graph on sD and the prefill graph on sP (a graph captured on an ordinary
#       stream ignores the green-context partition when replayed there -- MEASURE x3), so each graph is replayed only
#       on the stream it was captured on. Full-GPU references come from a separate VP_ASYNC_SPLIT=0 process.
#   VP_ASYNC_ISO = comma list of shared buffers to give the prefill graph its own copy:
#       pool  : private CUDA-graph memory pool for the breakable prefill graph (SGLang hands the same global pool to the
#               decode full graph and the prefill breakable graph, so their intermediates alias)
#       inbuf : private graph input buffers for the prefill runner (input_buffers.share_input_buffer coalesces
#               same-name/same-size buffers process-wide; its docstring: safe only because forwards are sequential)
#   VP_ASYNC_LIM = 1: prefill side sized to its partition (FA3 sm_margin at prefill attention calls; DeepGEMM num_sms
#       during prefill-graph capture via VP_PREFILL_NUMSMS)
#   VP_ASYNC_VALIDATE_ONLY = 1: stop after the validation pass
_ASYNC_MARGIN = [0]
_ASYNC = {}
TOP2 = []
TOP2_BUF = []


def _gc_streams(K):
    import ctypes
    from torch.cuda.streams import ExternalStream
    lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
    gd = list(range(K)); gp = [g for g in range(16) if g not in gd]
    A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    assert lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0
    dev = torch.device("cuda", torch.cuda.current_device())
    sD = ExternalStream(stream_ptr=out[1], device=dev); sP = ExternalStream(stream_ptr=out[0], device=dev)
    return sD, sP, int(sms[1]), int(sms[0])


def async_preload():
    """Called before ob.load_model: create the streams, install capture-stream / buffer-isolation patches + logging."""
    import sglang.srt.model_executor.input_buffers as ib
    import sglang.srt.model_executor.cuda_graph_buffer_registry as reg
    import sglang.srt.model_executor.runner.decode_cuda_graph_runner as dcr
    import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as pcr
    import sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend as bcb
    import sglang.srt.model_executor.runner_backend.full_cuda_graph_backend as fcb
    torch.zeros(1, device="cuda"); torch.cuda.synchronize()
    NSM = torch.cuda.get_device_properties(0).multi_processor_count
    K = int(os.environ.get("VP_ASYNC_SPLIT", "0"))
    iso = set(x for x in os.environ.get("VP_ASYNC_ISO", "").split(",") if x)
    if K:
        sD, sP, dsm, psm = _gc_streams(K)
    else:
        sD = torch.cuda.Stream(priority=-1); sP = torch.cuda.Stream(priority=0); dsm = psm = NSM
    _ASYNC.update(sD=sD, sP=sP, dsm=dsm, psm=psm, K=K, iso=iso, NSM=NSM, owner=[None], share_log=[])
    if os.environ.get("VP_ASYNC_GCCAP", "0") == "1":
        dcr.get_or_create_global_graph_capture_stream = lambda: sD
        pcr.get_or_create_global_graph_capture_stream = lambda: sP
    # who registers which input buffer (and whether it aliases an earlier registration)
    orig_share = ib.share_input_buffer
    def share(name, buf):
        who = _ASYNC["owner"][0] or "other"
        if who == "prefill" and "inbuf" in iso:
            name = "vp_prefill:" + name
        key = (name, buf.numel(), buf.dtype, buf.device)
        hit = key in ib._forward_input_buffer_pool
        prev = ib._forward_input_buffer_pool.get(key)
        out = orig_share(name, buf)
        _ASYNC["share_log"].append(dict(owner=who, name=name, numel=buf.numel(), dtype=str(buf.dtype), hit=hit,
                                         ptr=out.data_ptr(), nbytes=out.numel() * out.element_size()))
        return out
    ib.share_input_buffer = share
    reg.share_input_buffer = share
    def owned(cls, tag):
        oi = cls.__init__
        def __init__(self, *a, **k):
            prev = _ASYNC["owner"][0]; _ASYNC["owner"][0] = tag
            try:
                return oi(self, *a, **k)
            finally:
                _ASYNC["owner"][0] = prev
        cls.__init__ = __init__
        oc = cls.capture
        def capture(self, *a, **k):
            prev = _ASYNC["owner"][0]; _ASYNC["owner"][0] = tag
            try:
                return oc(self, *a, **k)
            finally:
                _ASYNC["owner"][0] = prev
        cls.capture = capture
    if "logits" in iso:
        # GraphSharedOutput: one (max_rows, vocab) logits buffer shared by every cuda-graph runner; the prefill graph
        # writes its rows 0..n-1 into the buffer the decode graph samples from. Prefill falls back to eager logits.
        pcr.PrefillCudaGraphRunner._next_token_logits_buffer = lambda self, rows: None
    owned(dcr.DecodeCudaGraphRunner, "decode")
    owned(pcr.PrefillCudaGraphRunner, "prefill")
    # graph memory pools: record which pool each backend gets; optionally a private one for the breakable graph
    pools = {}
    _ASYNC["pools"] = pools
    og_b = bcb.get_or_create_global_graph_memory_pool
    def pool_b(dm):
        if "pool" in iso:
            if "prefill" not in pools:
                pools["prefill"] = dm.graph_pool_handle()
            return pools["prefill"]
        p = og_b(dm); pools["prefill"] = p; return p
    bcb.get_or_create_global_graph_memory_pool = pool_b
    og_f = fcb.get_or_create_global_graph_memory_pool
    def pool_f(dm):
        p = og_f(dm); pools["decode"] = p; return p
    fcb.get_or_create_global_graph_memory_pool = pool_f
    log(f"async preload: K={K} decode {dsm} SMs, prefill {psm} SMs, GCCAP={os.environ.get('VP_ASYNC_GCCAP', '0')}, "
        f"ISO={sorted(iso)}, graph-pool borrow env={os.environ.get('SGLANG_ENABLE_GRAPH_POOL_BORROW', '(default off)')}")


def async_report_sharing(mr):
    """After load: which graph input buffers / pools / backend buffers the decode and prefill graphs share."""
    sl = _ASYNC.get("share_log", [])
    by = collections.defaultdict(set)
    for r in sl:
        by[(r["ptr"], r["nbytes"])].add(r["owner"])
    shared = [r for r in sl if len(by[(r["ptr"], r["nbytes"])]) > 1]
    names = sorted(set((r["name"], r["numel"], r["dtype"]) for r in shared))
    log(f"async sharing: {len(sl)} share_input_buffer registrations; aliased across decode/prefill: "
        f"{len(names)} -> {names[:40]}")
    pools = _ASYNC.get("pools", {})
    log(f"async sharing: graph pools decode={pools.get('decode')} prefill={pools.get('prefill')} "
        f"same={pools.get('decode') is not None and pools.get('decode') == pools.get('prefill')}")
    dump("async_sharing.jsonl", dict(registrations=sl, aliased=[list(x) for x in names],
                                     pools={k: str(v) for k, v in pools.items()}))
    # pointer ranges of every graph input buffer, for interpreting a compute-sanitizer address
    try:
        rows = []
        for nm, run in (("decode", mr.decode_cuda_graph_runner), ("prefill", mr.prefill_cuda_graph_runner)):
            if run is None:
                continue
            for a, v in vars(run).items():
                objs = [(a, v)]
                if hasattr(v, "__dict__") and not isinstance(v, torch.Tensor):
                    objs += [(f"{a}.{b}", w) for b, w in vars(v).items()]
                for an, t in objs:
                    if isinstance(t, torch.Tensor) and t.is_cuda:
                        rows.append(dict(runner=nm, attr=an, ptr=t.data_ptr(), nbytes=t.numel() * t.element_size()))
        ab = mr.attn_backend
        for a, v in vars(ab).items():
            if isinstance(v, torch.Tensor) and v.is_cuda:
                rows.append(dict(runner="attn_backend", attr=a, ptr=v.data_ptr(), nbytes=v.numel() * v.element_size()))
            if isinstance(v, dict):
                for b, w in v.items():
                    if isinstance(w, torch.Tensor) and w.is_cuda:
                        rows.append(dict(runner="attn_backend", attr=f"{a}[{b}]", ptr=w.data_ptr(), nbytes=w.numel() * w.element_size()))
        dump("async_ptrmap.jsonl", dict(rows=rows))
        log(f"async ptr map: {len(rows)} tensors written to async_ptrmap.jsonl")
    except Exception as e:
        log("async ptr map failed", repr(e))


@torch.no_grad()
def asyncbench(mr, T, corpus, dec_all, pctx, off, bss, pcfg, nsteps):
    import sglang.srt.layers.attention.flashattention_backend as fab
    NSM = _ASYNC["NSM"]; K = _ASYNC["K"]; sD, sP = _ASYNC["sD"], _ASYNC["sP"]; dsm, psm = _ASYNC["dsm"], _ASYNC["psm"]
    LIM = os.environ.get("VP_ASYNC_LIM", "0") == "1"
    orig_fa = fab.flash_attn_with_kvcache
    def fa_wrap(*a, **k):
        if _ASYNC_MARGIN[0]:
            k["sm_margin"] = _ASYNC_MARGIN[0]
        return orig_fa(*a, **k)
    fab.flash_attn_with_kvcache = fa_wrap
    margin = (NSM - psm) if (LIM and K) else 0
    arm = ("full" if not K else f"gc{dsm}") + ("_lim" if LIM and K else "") + \
          ("_iso-" + "+".join(sorted(_ASYNC["iso"])) if _ASYNC["iso"] else "")
    pgraph = mr.prefill_cuda_graph_runner is not None and type(mr.prefill_cuda_graph_runner).__name__ != "EagerRunner"
    log(f"async arm {arm}: decode {dsm} SMs, prefill {psm} SMs, prefill sm_margin {margin}, prefill graph {pgraph}")
    async_report_sharing(mr)
    import deep_gemm
    dg0 = deep_gemm.get_num_sms()

    def dstep(st, s, rec=None):
        with torch.cuda.stream(s):
            o = mr.forward(st.fb)
            if rec is not None:
                lg = o.logits_output.next_token_logits
                if os.environ.get("VP_ASYNC_TOP2") == "1":
                    if TOP2_BUF:
                        # outputs into buffers preallocated before the loop (no caching-allocator traffic per step)
                        k_ = len(TOP2)
                        if k_ >= len(TOP2_BUF) or TOP2_BUF[k_][0].shape[0] != lg.shape[0]:
                            raise RuntimeError("TOP2 fixed buffers exhausted / wrong bs")
                        tv, ti, a0 = TOP2_BUF[k_]
                        torch.topk(lg.float(), 2, dim=-1, out=(tv, ti)); a0.copy_(ti[:, 0])
                        rec.append(a0); TOP2.append((tv, ti))
                    else:
                        tv, ti = lg.float().topk(2, dim=-1)
                        rec.append(ti[:, 0].clone()); TOP2.append((tv.clone(), ti.clone()))
                else:
                    rec.append(lg.argmax(-1))

    def pstep(st, s, m, rec=None):
        _ASYNC_MARGIN[0] = m
        if m:
            deep_gemm.set_num_sms(NSM - m)  # eager (non-graph) prefill GEMMs, if any
        try:
            with torch.cuda.stream(s):
                o = mr.forward(st.fb)
                if rec is not None:
                    rec.append(o.logits_output.next_token_logits.argmax(-1))
        finally:
            _ASYNC_MARGIN[0] = 0
            if m:
                deep_gemm.set_num_sms(dg0)

    def loop(dst, pst, n_dec, dec_s, pre_s, m, max_secs=20.0, drec=None, prec=None):
        """returns per-step decode ms, decode gaps (ms), prefill completion times (ms from the common origin)"""
        torch.cuda.synchronize()
        dE, dS, pE = [], [], []
        t0 = time.perf_counter()
        base = torch.cuda.Event(enable_timing=True); base.record(dec_s if dst else pre_s)
        if dst and pst:
            pre_s.wait_event(base)  # common time origin only; no fence between the loops afterwards
        while True:
            dd = sum(1 for e in dE if e.query()); pd_ = sum(1 for e in pE if e.query())
            if dst and len(dE) < n_dec and len(dE) - dd < 4:
                s0 = torch.cuda.Event(enable_timing=True); s0.record(dec_s); dstep(dst, dec_s, drec)
                e = torch.cuda.Event(enable_timing=True); e.record(dec_s); dS.append(s0); dE.append(e)
                continue
            done_dec = (not dst) or (len(dE) >= n_dec and dE[-1].query())
            if pst and not done_dec and len(pE) - pd_ < 2:
                pstep(pst, pre_s, m, prec); e = torch.cuda.Event(enable_timing=True); e.record(pre_s); pE.append(e)
                continue
            if pst and not dst and len(pE) < n_dec // 8 + 4 and len(pE) - pd_ < 2:
                pstep(pst, pre_s, m, prec); e = torch.cuda.Event(enable_timing=True); e.record(pre_s); pE.append(e)
                continue
            if done_dec and (dst or len(pE) >= n_dec // 8 + 4):
                break
            if time.perf_counter() - t0 > max_secs:
                break
            time.sleep(0.0002)
        torch.cuda.synchronize()
        steps = [dS[i].elapsed_time(dE[i]) for i in range(len(dE))]
        gaps = [dE[i - 1].elapsed_time(dS[i]) for i in range(1, len(dE))]
        pt = [base.elapsed_time(e) for e in pE]
        dwin = (base.elapsed_time(dE[-1]) if dE else None)
        return dict(steps=steps, gaps=gaps, ptimes=pt, dec_window_ms=dwin)

    def summ(r, n_tok):
        st = sorted(r["steps"][5:]) if r["steps"] else []
        q = lambda p: st[min(len(st) - 1, int(len(st) * p))] if st else float("nan")
        pt = r["ptimes"]
        if r["dec_window_ms"] and pt:
            inwin = [t for t in pt if t <= r["dec_window_ms"]]
            ptps = len(inwin) * n_tok / (r["dec_window_ms"] / 1e3)
        elif len(pt) > 2:
            ptps = (len(pt) - 1) * n_tok / ((pt[-1] - pt[0]) / 1e3)
        else:
            ptps = float("nan")
        pint = [b - a for a, b in zip(pt, pt[1:])]
        return dict(p50=q(.5), p90=q(.9), p99=q(.99), mean=statistics.mean(st) if st else float("nan"),
                    gap_p99=(sorted(r["gaps"])[int(len(r["gaps"]) * .99)] if r["gaps"] else float("nan")),
                    prefill_tok_s=ptps, prefill_ms_p50=(statistics.median(pint) if pint else float("nan")),
                    n_steps=len(r["steps"]), n_prefill=len(pt))

    def eager_time(st, s, which, m=0):
        """GPU time of one eager forward on stream s (segmented queue-ahead), graph runner temporarily disabled"""
        attr = "decode_cuda_graph_runner" if which == "decode" else "prefill_cuda_graph_runner"
        keep = getattr(mr, attr); setattr(mr, attr, None)
        _ASYNC_MARGIN[0] = m
        if m:
            deep_gemm.set_num_sms(NSM - m)
        try:
            with torch.cuda.stream(s):
                r = [timed_forward(mr, T, st.fb, hooks=True) for _ in range(4)]
        finally:
            setattr(mr, attr, keep); _ASYNC_MARGIN[0] = 0
            if m:
                deep_gemm.set_num_sms(dg0)
        ok = [x["total"] for x in r[1:] if x["qa_ok"]]
        return statistics.median(ok) if ok else float("nan"), sum(x["qa_ok"] for x in r[1:])

    D = {bs: Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="decode") for bs in bss}
    P = {}
    for (c, n) in pcfg:
        P[(c, n)] = Step(mr, [], pctx, c, n, off, corpus); off += n + 3
    if os.environ.get("VP_ASYNC_OLDWARM") == "1":
        # diagnostic: the warmup of the first async harness (847498): every graph also replayed on a third ordinary
        # stream, only the first iteration of each (kind, stream) synchronized, so replays on different streams overlap
        full_s = torch.cuda.Stream()
        for bs in bss:
            for nm, s_ in (("full", full_s), ("dec_part", sD)):
                for i in range(3):
                    dstep(D[bs], s_)
                    if i == 0:
                        torch.cuda.synchronize(); log(f"async oldwarm ok: decode bs={bs} on {nm}")
        for k in P:
            for nm, s_, m in (("full", full_s, 0), ("pre_part", sP, margin)):
                for i in range(2):
                    pstep(P[k], s_, m)
                    if i == 0:
                        torch.cuda.synchronize(); log(f"async oldwarm ok: prefill {k} on {nm} (margin {m})")
        torch.cuda.synchronize(); log("async oldwarm: all synchronized")
    # warmup: each graph only on its own stream, every iteration synchronized (no overlap of anything here)
    for bs in bss:
        for i in range(3):
            dstep(D[bs], sD); torch.cuda.synchronize()
        log(f"async warmup ok: decode bs={bs} on sD")
    for k in P:
        for i in range(2):
            pstep(P[k], sP, margin); torch.cuda.synchronize()
        log(f"async warmup ok: prefill {k} on sP (margin {margin})")
    # ---- validation 1: graph in its partition runs at partition speed (eager on the same stream as reference)
    val = {}
    for bs in bss:
        g = summ(loop(D[bs], None, 30, sD, None, 0), 0)["p50"]
        e, nok = eager_time(D[bs], sD, "decode")
        val[f"dec_bs{bs}"] = dict(graph_ms=g, eager_ms=e, eager_qa_ok=nok)
    for k in P:
        g = summ(loop(None, P[k], 64, None, sP, margin), k[1])["prefill_ms_p50"]
        e, nok = eager_time(P[k], sP, "prefill", margin)
        val[f"pre_{k[0]}_{k[1]}"] = dict(graph_ms=g, eager_ms=e, eager_qa_ok=nok)
    log("async validation (time, ms; graph replay vs eager on the same stream): " + json.dumps(val))
    # ---- validation 2: outputs (argmax) of every concurrent step equal the single-run reference
    # VP_ASYNC_DETCHECK=1: also two alone-vs-alone runs (same partition, no concurrency) to measure the run-to-run
    # non-determinism; the gate then becomes "concurrent mismatch rate <= alone mismatch rate" (if alone is 0, any
    # concurrent mismatch fails). VP_ASYNC_VSTEPS: decode steps per validation run (default 60).
    VS = int(os.environ.get("VP_ASYNC_VSTEPS", "60")); DET = os.environ.get("VP_ASYNC_DETCHECK") == "1"
    ok_all = True
    def cnt(xs, ref):
        bad = [i for i, x in enumerate(xs) if not torch.equal(x, ref)]
        return len(bad), sum(int((xs[i] != ref).sum()) for i in bad), bad[:10]
    for bs in bss:
        for k in P:
            TOP2_BUF.clear()
            rd, rp = [], []
            dstep(D[bs], sD, rd); torch.cuda.synchronize()
            pstep(P[k], sP, margin, rp); torch.cuda.synchronize()
            ref_d, ref_p = rd[0].clone(), rp[0].clone()
            alone = []
            if DET:
                for rep in range(2):
                    ad, ap = [], []
                    loop(D[bs], None, VS, sD, None, 0, drec=ad)
                    loop(None, P[k], VS, None, sP, margin, prec=ap)
                    bd, td, wd = cnt(ad, ref_d); bp, _, wp = cnt(ap, ref_p)
                    alone.append(dict(dec_steps=len(ad), dec_steps_mismatch=bd, dec_tokens_mismatch=td, dec_bad_idx=wd,
                                      prefills=len(ap), prefill_mismatch=bp))
            cd, cp = [], []
            TOP2.clear()
            if os.environ.get("VP_ASYNC_TOP2_FIXED") == "1":
                with torch.cuda.stream(sD):
                    TOP2_BUF[:] = [(torch.empty(bs, 2, device="cuda"), torch.empty(bs, 2, device="cuda", dtype=torch.int64),
                                    torch.empty(bs, device="cuda", dtype=torch.int64)) for _ in range(VS + 8)]
                torch.cuda.synchronize()
            r = loop(D[bs], P[k], VS, sD, sP, margin, drec=cd, prec=cp)
            bad_d, ntok_d, wd = cnt(cd, ref_d)
            diag = []
            if TOP2 and len(TOP2) == len(cd):
                # VP_ASYNC_TOP2=1: for every mismatching step, the top-1/top-2 logit gap of each mismatching row and
                # whether the next step is back to the reference (inputs are identical every step)
                badset = set(i for i, x in enumerate(cd) if not torch.equal(x, ref_d))
                for i in sorted(badset):
                    tv, ti = TOP2[i]
                    rows = (cd[i] != ref_d).nonzero().flatten().tolist()
                    for rr in rows:
                        refv = tv[rr, 1].item() if ti[rr, 1].item() == ref_d[rr].item() else float("nan")
                        diag.append(dict(step=i, row=rr, top1=tv[rr, 0].item(), top2=tv[rr, 1].item(),
                                         gap=tv[rr, 0].item() - tv[rr, 1].item(), ref_is_top2=bool(ti[rr, 1].item() == ref_d[rr].item()),
                                         ref_logit=refv, next_step_matches=(i + 1 < len(cd) and (i + 1) not in badset)))
            bad_p, _, _ = cnt(cp, ref_p)
            v = dict(bs=bs, c=k[0], n=k[1], dec_steps=len(cd), dec_steps_mismatch=bad_d, dec_tokens_mismatch=ntok_d,
                     dec_bad_idx=wd, prefills=len(cp), prefill_mismatch=bad_p,
                     overlap_prefills_in_dec_window=sum(1 for t in r["ptimes"] if t <= (r["dec_window_ms"] or 0)),
                     alone=alone, top2_diag=diag)
            if DET:
                ar_d = max(a["dec_steps_mismatch"] / max(1, a["dec_steps"]) for a in alone)
                ar_p = max(a["prefill_mismatch"] / max(1, a["prefills"]) for a in alone)
                ok = (bad_d / max(1, len(cd)) <= ar_d) and (bad_p / max(1, len(cp)) <= ar_p) and len(cp) > 0
                v["alone_rate_dec"] = ar_d; v["alone_rate_pre"] = ar_p
            else:
                ok = (bad_d == 0 and bad_p == 0 and len(cp) > 0)
            v["ok"] = ok
            val[f"argmax_bs{bs}_{k[0]}_{k[1]}"] = v
            ok_all &= ok
            log(f"async validation argmax bs={bs} {k}: " + json.dumps(v))
    dump("async_validation.jsonl", dict(arm=arm, dec_sms=dsm, pre_sms=psm, margin=margin, val=val, ok=ok_all, gpu=gpu_state()))
    if not ok_all or os.environ.get("VP_ASYNC_VALIDATE_ONLY") == "1":
        log(f"async: validation {'PASSED' if ok_all else 'FAILED'}; "
            f"{'no concurrent measurement (validate-only)' if ok_all else 'concurrent measurement skipped'}")
        fab.flash_attn_with_kvcache = orig_fa
        return off
    # ---- measurement (only after both validations): alone in partition vs concurrent, plus per-category breakdown
    for bs in bss:
        for k in P:
            n_tok = k[1]
            res = {}
            res["dec_alone_part"] = summ(loop(D[bs], None, nsteps, sD, None, 0), n_tok)
            res["pre_alone_part"] = summ(loop(None, P[k], nsteps, None, sP, margin), n_tok)
            res["concurrent"] = summ(loop(D[bs], P[k], nsteps, sD, sP, margin), n_tok)
            try:
                res["breakdown"] = {}
                from torch.profiler import profile, ProfilerActivity
                import json as _j
                for nm, args in (("dec_alone_part", (D[bs], None, 20, sD, None, 0)),
                                 ("concurrent", (D[bs], P[k], 20, sD, sP, margin))):
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        rr = loop(*args)
                    tf = os.path.join(OUT, "tmp", "async_bd.trace.json"); prof.export_chrome_trace(tf)
                    ev = [e for e in _j.load(open(tf)).get("traceEvents", []) if e.get("cat") == "kernel"]; os.remove(tf)
                    streams_ = collections.Counter(e.get("args", {}).get("stream") for e in ev)
                    if args[1] is None:
                        res["breakdown_stream"] = streams_.most_common(1)[0][0]
                    dsid = res["breakdown_stream"]
                    per = collections.defaultdict(float)
                    for e in ev:
                        if e.get("args", {}).get("stream") != dsid:
                            continue
                        n_ = e["name"]
                        cat = ("moe" if any(t in n_ for t in ("fused_moe", "moe_align", "count_and_sort", "act_and_mul", "moe_sum", "topk", "router", "nvjet"))
                               else "attn" if ("flash" in n_.lower() or "FlashAttn" in n_) else "other")
                        per[cat] += e.get("dur", 0)
                    nst = max(1, len(rr["steps"]))
                    res["breakdown"][nm] = {c: per[c] / nst / 1e3 for c in ("moe", "attn", "other")}
                    res["breakdown"][nm]["n_steps"] = nst
                log(f"async {arm} bs={bs} {k} breakdown (ms/step): " + json.dumps(res["breakdown"]))
            except Exception as e:
                log("async breakdown failed", repr(e))
            dump("async.jsonl", dict(arm=arm, dec_sms=dsm, pre_sms=psm, margin=margin, bs=bs, c=k[0], n=k[1], **res,
                                     gpu=gpu_state()))
            c = res["concurrent"]
            log(f"async {arm} bs={bs} c={k[0]} n={k[1]}: decode p50/p99 {c['p50']:.2f}/{c['p99']:.2f} ms "
                f"(alone part {res['dec_alone_part']['p50']:.2f}); prefill {c['prefill_tok_s']:.0f} tok/s "
                f"(alone part {res['pre_alone_part']['prefill_tok_s']:.0f})")
    fab.flash_attn_with_kvcache = orig_fa
    return off


# ---- FA3DEC: FA3 decode attention on SM-limited green contexts, num_splits sweep (combine kernel included: the whole
# backend call is timed). Under ncu (VP_FA3DEC_NCU=1) each (K, bs, splits) runs once, layer 0, inside NVTX "fd/<label>".
_FD_SPLITS = [None]


@torch.no_grad()
def fa3dec(mr, T, dec_all, reps, bss):
    import ctypes
    import sglang.srt.layers.attention.flashattention_backend as fab
    from torch.cuda.streams import ExternalStream
    from sglang.srt.model_executor.forward_context import forward_context, ForwardContext
    be, attn, hd3 = _attn_ctx(mr)
    nl = len(attn); NSM = torch.cuda.get_device_properties(0).multi_processor_count
    ncu = os.environ.get("VP_FA3DEC_NCU", "0") == "1"
    orig_fa = fab.flash_attn_with_kvcache
    def fa_wrap(*a, **k):
        if _FD_SPLITS[0] is not None:
            k["num_splits"] = _FD_SPLITS[0]
        return orig_fa(*a, **k)
    fab.flash_attn_with_kvcache = fa_wrap
    lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
    streams = {NSM: torch.cuda.Stream()}
    for k in (4, 6, 8):
        gd = list(range(k)); gp = [g for g in range(16) if g not in gd]
        A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
        out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
        if lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0:
            streams[int(sms[1])] = ExternalStream(stream_ptr=out[1], device=torch.device("cuda"))
    D = {bs: _mkx(be, Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="decode"), hd3) for bs in bss}
    splits = [None, 1, 2, 3, 4, 6, 8, 12, 16]
    def run48(x, s_):
        torch.cuda.synchronize(); sleep_ms(QA_MS[0])
        with torch.cuda.stream(s_):
            e0 = torch.cuda.Event(enable_timing=True); e0.record(s_)
            with forward_context(ForwardContext(attn_backend=be)):
                for li in range(nl):
                    if li > 0 and li % 16 == 0:
                        pass
                    _call(be, attn, x, li)
            e1 = torch.cuda.Event(enable_timing=True); e1.record(s_)
        torch.cuda.synchronize(); return e0.elapsed_time(e1)
    for nsm, s_ in sorted(streams.items()):
        for bs in bss:
            for sp in splits:
                _FD_SPLITS[0] = sp
                lab = f"{nsm}|{bs}|{sp if sp is not None else 'auto'}"
                if ncu:
                    with torch.cuda.stream(s_):
                        with forward_context(ForwardContext(attn_backend=be)):
                            _call(be, attn, D[bs], 0); torch.cuda.synchronize()
                            torch.cuda.nvtx.range_push("fd"); torch.cuda.nvtx.range_push(lab)
                            _call(be, attn, D[bs], 0)
                            torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
                    torch.cuda.synchronize()
                    continue
                for w in range(2): run48(D[bs], s_)
                t = [run48(D[bs], s_) for _ in range(reps)]
                dump("fa3dec.jsonl", dict(nsm=nsm, bs=bs, splits=sp, ms=t, med=statistics.median(t)))
                _FD_SPLITS[0] = None
            log(f"fa3dec nsm={nsm} bs={bs} done")
    _FD_SPLITS[0] = None
    fab.flash_attn_with_kvcache = orig_fa


# ---- DECNCU: decode kernels (bs=128 DECODE batch, eager) on green contexts of K*8 SMs and the whole GPU, layer 1 only
# inside NVTX "dn" with inner "<nsm>|L1:<module>" ranges, for ncu. VP_DN_SPLITS overrides FA3 decode num_splits.
@torch.no_grad()
def decncu(mr, T, dec_all, bss):
    import ctypes
    import sglang.srt.layers.attention.flashattention_backend as fab
    from torch.cuda.streams import ExternalStream
    sp = os.environ.get("VP_DN_SPLITS")
    if sp:
        orig_fa = fab.flash_attn_with_kvcache
        def fa_wrap(*a, **k):
            if k.get("max_seqlen_q", 2) == 1:
                k["num_splits"] = int(sp)
            return orig_fa(*a, **k)
        fab.flash_attn_with_kvcache = fa_wrap
    lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
    NSM = torch.cuda.get_device_properties(0).multi_processor_count
    streams = {NSM: torch.cuda.Stream()}
    for k in [int(x) for x in os.environ.get("VP_DN_GROUPS", "6,8").split(",")]:
        gd = list(range(k)); gp = [g for g in range(16) if g not in gd]
        A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
        out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
        if lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0:
            streams[int(sms[1])] = ExternalStream(stream_ptr=out[1], device=torch.device("cuda"))
    L1 = mr.model.model.layers[1]
    state = {"on": False, "nsm": 0}
    def pre(m, a):
        if state["on"]:
            torch.cuda.nvtx.range_push("dn"); torch.cuda.nvtx.range_push(f"{state['nsm']}")
    def post(m, a, o):
        if state["on"]:
            torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
    h1 = L1.register_forward_pre_hook(pre); h2 = L1.register_forward_hook(post)
    T.nvtx = True  # module ranges L<i>:<module> inside (attribution of kernels to mlp / attn)
    for bs in bss:
        st = Step(mr, dec_all[:bs], None, 0, 0, 0, None, mode="decode")
        for nsm, s_ in sorted(streams.items()):
            with torch.cuda.stream(s_):
                mr.forward(st.fb); torch.cuda.synchronize()        # warm, not profiled
                state.update(on=True, nsm=f"{nsm}|bs{bs}")
                mr.forward(st.fb); torch.cuda.synchronize()
                state["on"] = False
            log(f"decncu bs={bs} nsm={nsm} done")
        st.free()
    T.nvtx = False; h1.remove(); h2.remove()

# ---- M4: one prefill under ncu (NVTX range "vpm4")
@torch.no_grad()
def m4(mr, T, corpus, off, n):
    st = Step(mr, [], None, 0, n, off, corpus)
    for w in range(2):
        mr.forward(st.fb)
    torch.cuda.synchronize()
    ec = expert_counts(mr, T, st)
    dump("m4_experts.jsonl", dict(n=n, per_layer=ec))
    # weight sizes of layer 0 modules
    L0 = mr.model.model.layers[0]
    def nbytes(m):
        return sum(p.numel() * p.element_size() for p in m.parameters())
    w = dict(qkv=nbytes(L0.self_attn.qkv_proj), o=nbytes(L0.self_attn.o_proj), gate=nbytes(L0.mlp.gate),
             experts=nbytes(L0.mlp.experts), n_experts=int(getattr(L0.mlp.experts, "num_local_experts", 128)),
             params={nm: [list(p.shape), str(p.dtype)] for nm, p in L0.mlp.experts.named_parameters()})
    dump("m4_weights.jsonl", w)
    log("m4 weights", json.dumps({k: v for k, v in w.items() if k != "params"}))
    torch.cuda.synchronize()
    T.nvtx = True
    torch.cuda.nvtx.range_push("vpm4")
    mr.forward(st.fb)
    torch.cuda.nvtx.range_pop()
    T.nvtx = False
    torch.cuda.synchronize()
    # also a hooked timing of the same prefill for reference (outside the ncu range)
    for rep in range(5):
        r = timed_forward(mr, T, st.fb)
        dump("m4_timing.jsonl", dict(n=n, rep=rep, total=r["total"], keys=r["keys"], qa_ok=r["qa_ok"]))
    st.free()


# ---------------------------------------------------------------- work function (replaces latency_test)
def work(server_args, port_args, bench_args, gpu_id, tp_rank):
    from sglang.srt.runtime_context import publish
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    publish(server_args, role="scheduler")
    initialize_moe_config(); initialize_fp8_gemm_config(); initialize_fp4_gemm_config()
    t0 = time.time()
    if VP.vp_mode == "async":
        async_preload()
    mr_w, tok = ob.load_model(server_args, port_args, gpu_id, tp_rank)
    mr = mr_w.torch_runner
    log(f"model loaded in {time.time()-t0:.0f} s; max_total_num_tokens={mr.max_total_num_tokens}; "
        f"attn_backend={type(mr.attn_backend).__name__}; gpu={gpu_state()}")
    T = Timer(mr.model)
    mode = VP.vp_mode
    L = VP.vp_ctx
    bss = [int(x) for x in VP.vp_bs.split(",")]
    ns = [int(x) for x in VP.vp_n.split(",")]
    bsmax = max(bss)
    cmax = VP.vp_cmax
    need = bsmax * (L + 8) + cmax + 200000
    corpus = build_corpus(tok, need)
    off = 0
    t1 = time.time()
    dec_all, off = build_ctx(mr, corpus, off, L, bsmax, VP.vp_group)
    pctx = None
    if cmax > 0:
        pc, off = build_ctx(mr, corpus, off, cmax, 1, 1)
        pctx = pc[0]
    log(f"contexts built in {time.time()-t1:.1f} s: {bsmax} x {L} decode ctx, prefill ctx {cmax}")
    try:
        check_correctness(mr, T, dec_all[:min(16, bsmax)])
    except Exception:
        log("correctness check failed:\n" + traceback.format_exc())
    reps = VP.vp_reps
    if mode in ("smoke", "m1m2", "m1art"):
        m2cfg = []
        if VP.vp_m2:
            for tok_ in VP.vp_m2.split(";"):
                bs, c, n = [int(x) for x in tok_.split(",")]
                m2cfg.append((bs, c, n))
        off = m1m2(mr, T, corpus, dec_all, pctx, off, reps, bss, ns, m2cfg, L)
    if mode in ("smoke", "m3"):
        pcfg = []
        for tok_ in VP.vp_p.split(";"):
            c, n = [int(x) for x in tok_.split(",")]
            pcfg.append((c, n))
        off = m3(mr, T, corpus, dec_all, pctx, off, reps, bss, pcfg, L)
    if mode == "dbg":
        import warnings, traceback as tb
        st = Step(mr, dec_all[:16], pctx, 0, 64, off, corpus)
        mr.forward(st.fb); mr.forward(st.fb); torch.cuda.synchronize()
        seen = []
        def show(message, category, filename, lineno, file=None, line=None):
            stack = "".join(tb.format_stack(limit=14)[:-2])
            seen.append(stack)
            log(f"SYNC #{len(seen)}: {message}\n{stack}")
        warnings.showwarning = show
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode(1)
        mr.forward(st.fb)
        torch.cuda.set_sync_debug_mode(0)
        log(f"dbg: {len(seen)} synchronizing torch ops in one mixed EXTEND forward")
        st.free()
    if mode == "decncu":
        decncu(mr, T, dec_all, bss)
    if mode == "fa3dec":
        fa3dec(mr, T, dec_all, reps, bss)
    if mode == "async":
        pcfg = [tuple(int(x) for x in t.split(",")) for t in VP.vp_p.split(";")]
        off = asyncbench(mr, T, corpus, dec_all, pctx, off, bss, pcfg, VP.vp_reps)
    if mode == "dgsms":
        dgsms(mr, reps, [int(x) for x in VP.vp_n.split(",")])
    if mode == "x1dec":
        x1dec(mr, T, dec_all, reps, bss)
    if mode == "dumptopk":
        off = dumptopk(mr, T, corpus, off, os.path.join(OUT, "topk"))
    if mode == "fafix":
        off = fafix(mr, T, corpus, dec_all, off, reps, bss, ns)
    if mode == "gc2":
        pcfg = [tuple(int(x) for x in t.split(",")) for t in VP.vp_p.split(";")]
        off = gc2bench(mr, T, corpus, dec_all, pctx, off, reps, bss, pcfg, [int(x) for x in VP.vp_n.split(",")])
    if mode == "gc":
        pcfg = [tuple(int(x) for x in t.split(",")) for t in VP.vp_p.split(";")]
        off = gcbench(mr, T, corpus, dec_all, pctx, off, reps, bss, pcfg)
    if mode == "moecfg":
        off = moecfg(mr, T, corpus, dec_all, off, reps, bss, ns)
    if mode in ("art", "m1art"):
        off = art(mr, T, corpus, dec_all, off, reps, bss, ns)
    if mode in ("m4", "smoke4"):
        m4(mr, T, corpus, off, VP.vp_m4n)
    log(f"done; total {time.time()-t0:.0f} s")


def cli():
    global VP, OUT, LOG
    p = argparse.ArgumentParser()
    ob.ServerArgs.add_cli_args(p)
    ob.BenchArgs.add_cli_args(p)
    p.add_argument("--vp-mode", default="smoke")
    p.add_argument("--vp-out", required=True)
    p.add_argument("--vp-reps", type=int, default=5)
    p.add_argument("--vp-ctx", type=int, default=1536)
    p.add_argument("--vp-bs", default="16,64,128")
    p.add_argument("--vp-n", default="0,16,32,64,128,256,512,1024,2048")
    p.add_argument("--vp-m2", default="")       # "bs,c,n;bs,c,n"
    p.add_argument("--vp-p", default="0,512")   # m3 prefill configs "c,n;c,n"
    p.add_argument("--vp-cmax", type=int, default=0)
    p.add_argument("--vp-group", type=int, default=16)
    p.add_argument("--vp-m4n", type=int, default=2048)
    args = p.parse_args()
    VP = args
    OUT = args.vp_out
    os.makedirs(OUT, exist_ok=True)
    LOG = open(os.path.join(OUT, "pdm.log"), "a")
    sa = ob.ServerArgs.from_cli_args(args)
    ba = ob.BenchArgs.from_cli_args(args)
    if os.environ.get("VP_PREFILL_NUMSMS"):
        # size DeepGEMM launches of the captured prefill graphs to the prefill partition (decode graphs untouched)
        import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as pcr
        _orig_cap = pcr.PrefillCudaGraphRunner.capture
        def _cap(self, *a, **k):
            import deep_gemm
            d0 = deep_gemm.get_num_sms(); deep_gemm.set_num_sms(int(os.environ["VP_PREFILL_NUMSMS"]))
            print(f"[vp] prefill graph capture with deep_gemm num_sms {deep_gemm.get_num_sms()} (default {d0})", flush=True)
            try:
                return _orig_cap(self, *a, **k)
            finally:
                deep_gemm.set_num_sms(d0)
        pcr.PrefillCudaGraphRunner.capture = _cap
    ob.latency_test = work
    ob.main(sa, ba)


if __name__ == "__main__":
    cli()
