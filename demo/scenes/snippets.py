# Real code from the vpower repo, condensed: comments, logging, statistics and debug branches removed; "..." marks cuts.
LOOP = ("src/pyhook41/sitecustomize.py  event_loop_pdmux_async", '''\
while True:
    self.process_input_requests(self.request_receiver.recv_requests())
    if job is None:
        with torch.cuda.stream(prefill_stream):
            created, rb = self.update_split_prefill_batch(0, running_batch=rb)
        if created:
            job = {"batch": self.split_prefill_batch, "stream": prefill_stream,
                   "done": threading.Event()}
            threading.Thread(target=worker, args=(job,), daemon=True).start()
    with torch.cuda.stream(decode_stream):
        res = self.run_batch(rb)
        decode_stream.synchronize()
        self.process_batch_result(rb, res)
    if job is not None and job["done"].is_set() and job["ev"].query():
        self.process_batch_result(job["batch"], job["res"])
        rb.merge_batch(job["batch"])
        job = None''')

PRIO = ("src/pyhook41/sitecustomize.py  VP_PDMUX_PRIO", '''\
def _isg_p(gpu_id, config):
    _orig_isg_p(gpu_id, config)
    lo, hi = torch.cuda.Stream.priority_range()
    n = len(pc.STREAM_GROUPS)
    pc.STREAM_GROUPS[:] = [(torch.cuda.Stream(gpu_id, priority=lo),
                            torch.cuda.Stream(gpu_id, priority=hi))
                           for _ in range(n)]
    tot = pc.SM_COUNTS[0][0]
    pc.SM_COUNTS[:] = [(tot, tot)] * n

module.initialize_stream_groups = _isg_p''')

FCTX = ("src/pyhook41/sitecustomize.py  _install_async", '''\
import sglang.srt.model_executor.forward_context as fc
fc._vp_tl = threading.local()

def _set(ctx):
    tl = _vp_tl
    prev = getattr(tl, "cur", None)
    tl.cur = ctx
    return prev

def _get():
    cur = getattr(_vp_tl, "cur", None)
    assert cur is not None
    return cur

fc.set_forward_context.__code__ = _set.__code__
fc.get_forward_context.__code__ = _get.__code__''')

DEFER = ("src/pyhook41/sitecustomize.py  VP_PD_DEFER", '''\
def _tag():
    ev = torch.cuda.Event()
    ev.record(self.forward_stream)
    return ev

def free_rows_deferred(indices):
    dfr["q"].append((_tag(), "rows", list(indices)))

def kv_free_deferred(*a, **k):
    dfr["q"].append((_tag(), "kv", (a, k)))

def flush_deferred():
    q = dfr["q"]
    while q and q[0][0].query():
        ev, kind, x = q.popleft()
        if kind == "rows":
            _orig_free_rows(x)
        else:
            _orig_kv_free(*x[0], **x[1])''')

PGRAPH = ("src/pyhook41/sitecustomize.py  VP_PDMUX_PGRAPH", '''\
def forward_batch_split_prefill(self, batch):
    fb = ForwardBatch.init_new(batch, self.model_runner)
    fb.forward_mode = ForwardMode.EXTEND
    out = self.model_runner.forward(fb)
    ...

def share(name, buf):
    if _PG_OWNER[0] == "prefill":
        name = "vp_prefill:" + name
    return orig(name, buf)

def pool(dm):
    if "p" not in own:
        own["p"] = dm.graph_pool_handle()
    return own["p"]
mod.get_or_create_global_graph_memory_pool = pool''')

BWA = ("src/pd/bwa_ctrl15.py  M2.observe", '''\
blk = pop[-self.N:]
a = b = c = 0
for t, v in blk:
    ft, fv = t > Sl, v > Sv
    if ft and fv: c += 1
    elif ft: a += 1
    elif fv: b += 1
n = a + b + c
thr = self.k * math.sqrt(n)
if a - (b + c) > thr:
    self._move(+1, "ttft", blk, a, b, c)
elif b - (a + c) > thr:
    self._move(-1, "tpot", blk, a, b, c)''')

EAGLE = ("src/pyhook55/sitecustomize.py  _p_tp", '''\
o_g = mod.TpModelWorker.forward_batch_generation

def fbg(self, batch, *a, **k):
    fm = getattr(batch, "forward_mode", None)
    if (threading.current_thread() is threading.main_thread()
            or fm is None or not fm.is_extend() or fm.is_target_verify()):
        return o_g(self, batch, *a, **k)
    return _fbsp_with(self, batch, lambda s, b: o_g(s, b, *a, **k))

mod.TpModelWorker.forward_batch_generation = fbg''')

KERNEL = ("src/pyhook41/vp_dec_attn.py  _vp_dec_kernel", '''\
for n0 in range(0, seqlen, BLOCK_N):
    page = tl.sum(tl.where(offs_p == n0 // PAGE, pages, 0), 0)
    r0 = page * PAGE + (n0 % PAGE)
    k = KD.load([r0, hk * D])
    v = VD.load([r0, hk * D])
    s = tl.dot(q, tl.trans(k)) * scale_log2
    s = tl.where((n0 + offs_n)[None, :] < seqlen, s, -float("inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    p = tl.exp2(s - m_new[:, None])
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    m_i = m_new''')
