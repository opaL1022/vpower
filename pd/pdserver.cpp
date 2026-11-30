// pdserver.cpp -- same-GPU prefill/decode disaggregation for llama.cpp (stage 1 of the mini port of the H200 design).
//
// One process, ONE copy of the weights (llama_model), two llama_contexts:
//   ctxP: prefill context, driven only by the prefill thread
//   ctxD: decode context, driven only by the decode thread
// Each context has its own ggml-hip backend instance => its own HIP stream; with GPU_MAX_HW_QUEUES>=8 the two streams
// land on different HW queues and their kernels overlap on the GPU (stage 0, README "機制前提 2").
//
// Design (H200 final design, ported; see README "階段 1"):
//  1. prefill and decode are scheduled independently and run at the same time; decode never waits for prefill.
//     H200 protected decode with stream priority; on gfx1151 priority is useless (stage 0), so instead the prefill side
//     limits what it puts on the GPU: it submits at most --pu tokens per llama_decode call and synchronizes after each
//     (one prefill graph in flight at a time), optionally at most --budget prefill tokens per decode step, optionally
//     --gate 1: a new prefill unit is not submitted while the decode thread is between steps (so the next decode step
//     enters the GPU queue before the next prefill unit).
//  2. adaptive chunking + shortest-prompt-first: only when, within the last --window s, both a short (<= --short-max)
//     and a long (> --long-min) prompt arrived AND the waiting prefill tokens < --pend-max, prompts are prefilled in
//     chunks of --chunk tokens and the next chunk goes to the request with the fewest remaining prompt tokens
//     (requests that waited >= --aging s go first, FIFO).  Otherwise: FIFO, whole prompt.
//  KV hand-off: prefill thread llama_state_seq_get_data (ctxP) -> host buffer -> decode thread llama_state_seq_set_data
//  (ctxD).  Both contexts are non-unified with the same n_seq_max (=> same n_stream; required by set_data).
//  ctxD keeps the active sequence ids contiguous (0..n-1): when a sequence finishes, the highest id is moved into the
//  hole with llama_memory_seq_cp (on-device stream copy, applied at the next llama_decode).  Non-contiguous ids cost one
//  forward per contiguous segment (stage 0 "追加 A").  --no-compact disables this (ablation).
//
// HTTP: /completion (streaming SSE and non-streaming), /health; request/response fields compatible with what pdbench.py
// uses from llama-server: prompt (token ids), n_predict, ignore_eos, logit_bias ([[tok, false|bias]]), temperature
// (only 0 = greedy is supported), stream, return_tokens; partial messages carry "tokens":[id]; the final message has
// stop, tokens_predicted, tokens_evaluated, stop_type, timings{prompt_n, prompt_ms, cache_n=0, predicted_n, ...}.
//
// Modes:  pdserver -m MODEL [options]                 server
//         pdserver -m MODEL --bench B,L0,LP,T,PU1:PU2:..[,budget[,gate]]   overlap microbench (same code paths)
#include "llama.h"
#include "httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cerrno>
#include <sys/socket.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double pct(std::vector<double> v, double p) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1)))];
}
static std::mutex g_log_mu;
#define LOG(...) do { std::lock_guard<std::mutex> _l(g_log_mu); fprintf(stderr, "[%.3f] ", now_s()); fprintf(stderr, __VA_ARGS__); fflush(stderr); } while (0)

// ---------------- options ----------------
struct Opt {
  std::string model, host = "127.0.0.1";
  int port = 8090, nd = 32, slot_ctx = 3072, pu = 512, budget = 0, gate = 0, threads = 4, tail = 0;
  int short_max = 1024, long_min = 2048, chunk = 2048, pend_max = 16384;
  double window = 80.0, aging = 8.0;
  bool compact = true, adaptive = true, selftest = true;
  std::string bench;
} O;

// ---------------- model / vocab ----------------
static llama_model* g_model;
static const llama_vocab* g_vocab;
static int g_nvocab;
static std::vector<llama_token> g_eog;

static llama_context* make_ctx(int n_seq, int n_batch) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = (uint32_t)n_seq * O.slot_ctx;
  cp.n_seq_max = n_seq;
  cp.n_batch = n_batch;
  cp.n_ubatch = n_batch;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.kv_unified = false;
  cp.no_perf = true;
  cp.n_threads = O.threads;
  cp.n_threads_batch = O.threads;
  llama_context* c = llama_init_from_model(g_model, cp);
  if (!c) { LOG("context creation failed\n"); exit(1); }
  return c;
}

// greedy argmax after logit bias (in place on the context's logits row)
static llama_token sample_greedy(float* lg, const std::vector<std::pair<llama_token, float>>& bias) {
  for (auto& b : bias) if (b.first >= 0 && b.first < g_nvocab) lg[b.first] = std::isinf(b.second) ? -INFINITY : lg[b.first] + b.second;
  int best = 0;
  float bv = lg[0];
  for (int i = 1; i < g_nvocab; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
  return best;
}

// ---------------- request ----------------
struct Req {
  int id = 0;
  std::vector<llama_token> prompt;
  int n_predict = 16;
  std::vector<std::pair<llama_token, float>> bias;
  bool stream = true;
  double t_arrive = 0, t_pstart = -1, t_first = -1, t_last = -1;
  // prefill state (prefill thread / scheduler lock)
  int pslot = -1, n_done = 0;
  bool admitted = false;
  // decode state (decode thread)
  int n_gen = 0, pos = 0;
  llama_token last = 0;
  std::vector<llama_token> out;
  std::vector<uint8_t> kv;
  // output channel
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> msgs;
  bool finished = false;
  std::atomic<bool> cancelled{false};
};
using ReqP = std::shared_ptr<Req>;

static std::string piece(llama_token t) {
  char buf[256];
  int n = llama_token_to_piece(g_vocab, t, buf, sizeof(buf), 0, true);
  return n > 0 ? std::string(buf, n) : std::string();
}
static std::string jdump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

static void emit_token(Req& r, llama_token t) {
  json j = {{"index", 0}, {"content", piece(t)}, {"tokens", {t}}, {"stop", false}, {"id_slot", -1},
            {"tokens_predicted", r.n_gen}, {"tokens_evaluated", (int)r.prompt.size()}};
  std::lock_guard<std::mutex> l(r.mu);
  if (r.stream) r.msgs.push_back(jdump(j));
  r.cv.notify_all();
}
static void emit_final(Req& r) {
  double pms = (r.t_first - r.t_pstart) * 1e3, dms = (r.t_last - r.t_first) * 1e3;
  json tm = {{"cache_n", 0}, {"prompt_n", (int)r.prompt.size()}, {"prompt_ms", pms},
             {"prompt_per_token_ms", pms / std::max<size_t>(1, r.prompt.size())},
             {"prompt_per_second", r.prompt.size() / std::max(1e-9, pms / 1e3)}, {"predicted_n", r.n_gen},
             {"predicted_ms", dms}, {"predicted_per_token_ms", r.n_gen > 1 ? dms / (r.n_gen - 1) : 0.0},
             {"predicted_per_second", r.n_gen > 1 ? (r.n_gen - 1) / std::max(1e-9, dms / 1e3) : 0.0}};
  json j = {{"index", 0}, {"stop", true}, {"tokens_predicted", r.n_gen}, {"tokens_evaluated", (int)r.prompt.size()},
            {"stop_type", "limit"}, {"tokens_cached", 0}, {"timings", tm}};
  if (r.stream) {
    j["content"] = ""; j["tokens"] = json::array();
  } else {
    std::string c; for (auto t : r.out) c += piece(t);
    j["content"] = c; j["tokens"] = r.out;
  }
  std::lock_guard<std::mutex> l(r.mu);
  r.msgs.push_back(jdump(j));
  r.finished = true;
  r.cv.notify_all();
}

// ---------------- shared scheduler state ----------------
static std::mutex g_mu;                 // protects queue, partial list, slots, handoff queue, seats
static std::condition_variable g_pcv;   // prefill thread wakeup
static std::condition_variable g_dcv;   // decode thread wakeup
static std::deque<ReqP> g_queue;        // arrived, not admitted
static std::vector<ReqP> g_partial;     // admitted, prefill not finished
static std::deque<ReqP> g_handoff;      // prefill finished, waiting for decode
static std::vector<int> g_pfree;        // free ctxP slots
static int g_seats = 0;                 // admitted requests (prefill + handoff + decode), <= nd
static std::deque<std::pair<double, int>> g_recent;  // (arrival time, prompt length) within window
static std::atomic<bool> g_run{true};
static std::atomic<int> g_next_id{1};

// throttle state (prefill side)
static std::mutex g_tmu;
static std::condition_variable g_tcv;
static long g_dstep = 0;                // decode steps completed
static int g_tok_since_step = 0;
static std::atomic<int> g_dactive{0};   // active decode sequences
static std::atomic<bool> g_dhost{false};// decode thread is between steps (host-side work)

// stats
struct Stats {
  std::mutex mu;
  std::vector<double> dstep_ms, dstep_ms_pf;  // decode step time (all / while a prefill unit was in flight)
  long n_stall200 = 0, n_steps = 0, n_moves = 0, n_admit_defer = 0;
  double ptok = 0, pbusy_s = 0, t0 = now_s();
  std::atomic<long> n_chunk_decisions{0}, n_decisions{0}, n_preempt{0};
  std::vector<double> kv_get_ms, kv_set_ms;
} S;
static std::atomic<int> g_pinflight{0};
static bool g_nologits = getenv("PD_DIAG_NOLOGITS") != nullptr;  // diagnostic only (bench)

// ---------------- prefill ----------------
static llama_context* g_ctxP;
static llama_context* g_ctxD;

// submit tokens [off, off+n) of prompt for seq s in ctxP, one llama_decode per unit of <= pu tokens, synchronize after
// each; logits only on the very last prompt token.
static void prefill_tokens(llama_context* c, const std::vector<llama_token>& p, int s, int off, int n, int pu) {
  llama_batch b = llama_batch_init(pu, 0, 1);
  for (int u0 = off; u0 < off + n;) {
    int m = std::min(pu, off + n - u0);
    // --tail T: the unit that carries the prompt's last token (the only one with an output) is split so that only the
    // last T tokens are in flight when the output is produced (bounds the decode stall from the output copy)
    if (O.tail > 0 && u0 + m == (int)p.size() && m > O.tail) m -= O.tail;
    // throttle: per-decode-step token budget, decode-first gate (only while decode has active sequences)
    if (O.budget > 0 || O.gate) {
      std::unique_lock<std::mutex> lk(g_tmu);
      double tw = now_s();
      while (g_run && g_dactive.load() > 0 &&
             ((O.budget > 0 && g_tok_since_step > 0 && g_tok_since_step + m > O.budget) || (O.gate && g_dhost.load()))) {
        g_tcv.wait_for(lk, std::chrono::milliseconds(5));
        if (now_s() - tw > 0.25) break;  // safety valve: never block prefill more than 250 ms
      }
      g_tok_since_step += m;
    }
    b.n_tokens = m;
    for (int i = 0; i < m; i++) {
      b.token[i] = p[u0 + i]; b.pos[i] = u0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = s;
      b.logits[i] = (u0 + i == (int)p.size() - 1) && !g_nologits;
    }
    double t0 = now_s();
    g_pinflight++;
    if (llama_decode(c, b) != 0) { LOG("prefill llama_decode failed\n"); exit(1); }
    llama_synchronize(c);
    g_pinflight--;
    { std::lock_guard<std::mutex> l(S.mu); S.ptok += m; S.pbusy_s += now_s() - t0; }
    u0 += m;
  }
  llama_batch_free(b);
}

static bool chunk_mode_locked(double t) {
  if (!O.adaptive) return false;
  while (!g_recent.empty() && g_recent.front().first < t - O.window) g_recent.pop_front();
  bool sh = false, lo = false;
  for (auto& e : g_recent) { if (e.second <= O.short_max) sh = true; if (e.second > O.long_min) lo = true; }
  if (!(sh && lo)) return false;
  long pend = 0;
  for (auto& r : g_queue) pend += r->prompt.size();
  for (auto& r : g_partial) pend += r->prompt.size() - r->n_done;
  return pend < O.pend_max;
}

static void prefill_loop() {
  ReqP cur_prev;
  while (g_run) {
    ReqP r;
    int ntok = 0;
    {
      std::unique_lock<std::mutex> lk(g_mu);
      for (;;) {
        if (!g_run) return;
        // drop cancelled requests
        for (auto it = g_queue.begin(); it != g_queue.end();) {
          if ((*it)->cancelled) it = g_queue.erase(it); else ++it;
        }
        for (auto it = g_partial.begin(); it != g_partial.end();) {
          if ((*it)->cancelled) {
            llama_memory_seq_rm(llama_get_memory(g_ctxP), (*it)->pslot, -1, -1);
            g_pfree.push_back((*it)->pslot); g_seats--; it = g_partial.erase(it);
          } else ++it;
        }
        bool can_admit = g_seats < O.nd && !g_pfree.empty();
        if (!g_partial.empty() || (!g_queue.empty() && can_admit)) break;
        g_pcv.wait_for(lk, std::chrono::milliseconds(50));
      }
      double t = now_s();
      bool chunk = chunk_mode_locked(t);
      S.n_decisions++; if (chunk) S.n_chunk_decisions++;
      std::vector<ReqP> cand(g_partial.begin(), g_partial.end());
      bool can_admit = g_seats < O.nd && !g_pfree.empty();
      if (can_admit) for (auto& q : g_queue) cand.push_back(q);
      ReqP best;
      if (!chunk) {
        for (auto& c : cand) if (!best || c->t_arrive < best->t_arrive) best = c;
      } else {
        ReqP aged;
        for (auto& c : cand) if (t - c->t_arrive >= O.aging && (!aged || c->t_arrive < aged->t_arrive)) aged = c;
        if (aged) best = aged;
        else for (auto& c : cand) {
          int rem = c->prompt.size() - c->n_done, brem = best ? (int)best->prompt.size() - best->n_done : 0;
          if (!best || rem < brem || (rem == brem && c->t_arrive < best->t_arrive)) best = c;
        }
      }
      r = best;
      if (!r->admitted) {
        r->admitted = true; r->pslot = g_pfree.back(); g_pfree.pop_back(); g_seats++;
        g_queue.erase(std::find(g_queue.begin(), g_queue.end(), r));
        g_partial.push_back(r);
        r->t_pstart = now_s();
      }
      int rem = r->prompt.size() - r->n_done;
      ntok = chunk ? std::min(O.chunk, rem) : rem;
      if (cur_prev && cur_prev != r && cur_prev->n_done > 0 && cur_prev->n_done < (int)cur_prev->prompt.size()) S.n_preempt++;
      cur_prev = r;
    }
    prefill_tokens(g_ctxP, r->prompt, r->pslot, r->n_done, ntok, O.pu);
    r->n_done += ntok;
    if (r->n_done < (int)r->prompt.size()) continue;
    // prompt done: first token from ctxP logits, then hand off the KV
    float* lg = llama_get_logits_ith(g_ctxP, -1);
    llama_token t = sample_greedy(lg, r->bias);
    r->t_first = r->t_last = now_s();
    r->n_gen = 1; r->last = t; r->pos = r->prompt.size(); r->out.push_back(t);
    emit_token(*r, t);
    bool done = r->n_gen >= r->n_predict || r->cancelled;
    if (!done) {
      double t0 = now_s();
      size_t sz = llama_state_seq_get_size(g_ctxP, r->pslot);
      r->kv.resize(sz);
      size_t g = llama_state_seq_get_data(g_ctxP, r->kv.data(), sz, r->pslot);
      r->kv.resize(g);
      std::lock_guard<std::mutex> l(S.mu); S.kv_get_ms.push_back((now_s() - t0) * 1e3);
    }
    llama_memory_seq_rm(llama_get_memory(g_ctxP), r->pslot, -1, -1);
    {
      std::lock_guard<std::mutex> lk(g_mu);
      g_partial.erase(std::find(g_partial.begin(), g_partial.end(), r));
      g_pfree.push_back(r->pslot); r->pslot = -1;
      if (done) { g_seats--; } else { g_handoff.push_back(r); }
    }
    if (done) emit_final(*r); else g_dcv.notify_all();
  }
}

// ---------------- decode ----------------
static void decode_loop() {
  std::vector<ReqP> act;  // act[i] has seq id i in ctxD
  llama_batch b = llama_batch_init(O.nd, 0, 1);
  bool pending_copy = false;
  auto* mem = llama_get_memory(g_ctxD);
  while (g_run) {
    g_dhost = true;
    // admit hand-offs into the next contiguous ids (not while a stream copy from those ids is pending)
    {
      std::unique_lock<std::mutex> lk(g_mu);
      if (act.empty() && g_handoff.empty()) {
        g_dactive = 0;
        g_dhost = false;
        g_tcv.notify_all();
        g_dcv.wait_for(lk, std::chrono::milliseconds(50));
        continue;
      }
      if (pending_copy && !g_handoff.empty()) S.n_admit_defer++;
      while (!pending_copy && !g_handoff.empty() && (int)act.size() < O.nd) {
        ReqP r = g_handoff.front(); g_handoff.pop_front();
        lk.unlock();
        int sid = act.size();
        if (!O.compact) {  // ablation: first free id (llama-server-like), ids may be non-contiguous
          sid = -1;
          for (int i = 0; i < (int)act.size(); i++) if (!act[i]) { sid = i; break; }
          if (sid < 0) sid = act.size();
        }
        double t0 = now_s();
        size_t s = llama_state_seq_set_data(g_ctxD, r->kv.data(), r->kv.size(), sid);
        if (s == 0) { LOG("set_data failed (seq %d)\n", sid); exit(1); }
        { std::lock_guard<std::mutex> l(S.mu); S.kv_set_ms.push_back((now_s() - t0) * 1e3); }
        std::vector<uint8_t>().swap(r->kv);
        if (sid == (int)act.size()) act.push_back(r); else act[sid] = r;
        lk.lock();
      }
    }
    int n = 0;
    for (int i = 0; i < (int)act.size(); i++) if (act[i]) n++;
    g_dactive = n;
    pending_copy = false;
    if (n == 0) continue;
    b.n_tokens = 0;
    std::vector<int> rows(act.size(), -1);
    for (int i = 0; i < (int)act.size(); i++) {
      if (!act[i]) continue;
      int k = b.n_tokens++;
      b.token[k] = act[i]->last; b.pos[k] = act[i]->pos; b.n_seq_id[k] = 1; b.seq_id[k][0] = i; b.logits[k] = 1;
      rows[i] = k;
    }
    g_dhost = false;
    g_tcv.notify_all();
    double t0 = now_s();
    bool pf = g_pinflight.load() > 0;
    if (llama_decode(g_ctxD, b) != 0) { LOG("decode llama_decode failed\n"); exit(1); }
    llama_synchronize(g_ctxD);
    double ms = (now_s() - t0) * 1e3;
    pf = pf || g_pinflight.load() > 0;
    g_dhost = true;
    {
      std::lock_guard<std::mutex> l(g_tmu);
      g_dstep++; g_tok_since_step = 0;
    }
    g_tcv.notify_all();
    {
      std::lock_guard<std::mutex> l(S.mu);
      S.dstep_ms.push_back(ms); if (pf) S.dstep_ms_pf.push_back(ms);
      S.n_steps++; if (ms > 200) S.n_stall200++;
    }
    double tn = now_s();
    std::vector<int> fin;
    for (int i = 0; i < (int)act.size(); i++) {
      if (!act[i]) continue;
      Req& r = *act[i];
      llama_token t = sample_greedy(llama_get_logits_ith(g_ctxD, rows[i]), r.bias);
      r.n_gen++; r.pos++; r.last = t; r.t_last = tn; r.out.push_back(t);
      emit_token(r, t);
      if (r.n_gen >= r.n_predict || r.cancelled) fin.push_back(i);
    }
    // finish + compact (highest finished id first; move the current highest id into each hole)
    for (int k = (int)fin.size() - 1; k >= 0; k--) {
      int i = fin[k];
      ReqP r = act[i];
      llama_memory_seq_rm(mem, i, -1, -1);
      if (O.compact) {
        int last = act.size() - 1;
        if (i != last) {
          llama_memory_seq_cp(mem, last, i, -1, -1);
          llama_memory_seq_rm(mem, last, -1, -1);
          act[i] = act[last];
          pending_copy = true;
          S.n_moves++;
        }
        act.pop_back();
      } else {
        act[i].reset();
        while (!act.empty() && !act.back()) act.pop_back();
      }
      emit_final(*r);
      std::lock_guard<std::mutex> lk(g_mu);
      g_seats--;
    }
    if (!fin.empty()) g_pcv.notify_all();
  }
  llama_batch_free(b);
}

// ---------------- startup self-test: are the two contexts really concurrent? ----------------
// decode B=4 steps alone vs while ctxP runs pu-token units; FAIL if the median decode step while prefill runs is more
// than 0.6 x (prefill unit + decode alone) (=> decode serialised behind prefill, e.g. same HW queue).
static bool selftest() {
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> d(1000, 29999);
  const int B = 4, L0 = 256;
  auto* memD = llama_get_memory(g_ctxD);
  auto* memP = llama_get_memory(g_ctxP);
  std::vector<llama_token> tk(L0);
  for (int s = 0; s < B; s++) { for (auto& x : tk) x = d(rng); prefill_tokens(g_ctxD, tk, s, 0, L0, L0); }
  llama_batch b = llama_batch_init(B, 0, 1);
  int pos = L0;
  auto step = [&]() {
    b.n_tokens = B;
    for (int s = 0; s < B; s++) { b.token[s] = d(rng); b.pos[s] = pos; b.n_seq_id[s] = 1; b.seq_id[s][0] = s; b.logits[s] = 1; }
    double t0 = now_s(); llama_decode(g_ctxD, b); llama_synchronize(g_ctxD); pos++; return (now_s() - t0) * 1e3;
  };
  const int NU = std::max(2, std::min(6, O.slot_ctx / O.pu));
  std::vector<llama_token> pp(O.pu * NU);
  for (auto& x : pp) x = d(rng);
  bool ok = true;
  for (int rep = 0; rep < 3; rep++) {
    std::vector<double> alone, conc, units;
    for (int i = 0; i < 20; i++) alone.push_back(step());
    std::atomic<bool> pdone{false};
    std::thread tp([&] {
      for (int u = 0; u < NU; u++) { double t0 = now_s(); prefill_tokens(g_ctxP, pp, 0, u * O.pu, O.pu, O.pu); units.push_back((now_s() - t0) * 1e3); }
      pdone = true;
    });
    while (!pdone) conc.push_back(step());
    tp.join();
    llama_memory_seq_rm(memP, 0, -1, -1);
    double a = pct(alone, .5), c = pct(conc, .5), u = pct(units, .5);
    bool pass = c < 0.6 * (u + a);  // serialised => c ~ u + a
    LOG("selftest rep %d: decode B=%d alone p50 %.2f ms, during prefill p50 %.2f ms (n=%zu, max %.1f), prefill unit (%d tok) p50 %.1f ms -> %s\n",
        rep, B, a, c, conc.size(), conc.empty() ? NAN : *std::max_element(conc.begin(), conc.end()), O.pu, u, pass ? "PASS" : "FAIL");
    ok = ok && pass;
  }
  llama_batch_free(b);
  llama_memory_clear(memD, true);
  llama_memory_clear(memP, true);
  return ok;
}

// ---------------- overlap microbench (same prefill_tokens path; decode step like decode_loop) ----------------
static void bench(const std::string& spec) {
  // spec: B,L0,LP,T,PU1:PU2:...[,budget[,gate]]
  int B, L0, LP; double T; char pus[256] = {0}; int bud = 0, gate = 0;
  int nf = sscanf(spec.c_str(), "%d,%d,%d,%lf,%255[0-9:],%d,%d", &B, &L0, &LP, &T, pus, &bud, &gate);
  if (nf < 5) { LOG("bad --bench spec\n"); exit(1); }
  std::vector<int> pul;
  for (char* p = strtok(pus, ":"); p; p = strtok(nullptr, ":")) pul.push_back(atoi(p));
  O.budget = bud; O.gate = gate;
  std::mt19937 rng(11);
  std::uniform_int_distribution<int> d(1000, 29999);
  auto* memD = llama_get_memory(g_ctxD);
  auto* memP = llama_get_memory(g_ctxP);
  std::vector<llama_token> tk(L0);
  for (int s = 0; s < B; s++) { for (auto& x : tk) x = d(rng); prefill_tokens(g_ctxD, tk, s, 0, L0, std::min(L0, 512)); }
  llama_batch b = llama_batch_init(B, 0, 1);
  std::vector<int> pos(B, L0);
  auto step = [&]() {
    for (int s = 0; s < B; s++) if (pos[s] >= L0 + 256) { llama_memory_seq_rm(memD, s, L0, -1); pos[s] = L0; }
    b.n_tokens = B;
    for (int s = 0; s < B; s++) { b.token[s] = d(rng); b.pos[s] = pos[s]++; b.n_seq_id[s] = 1; b.seq_id[s][0] = s; b.logits[s] = 1; }
    g_dhost = false; g_tcv.notify_all();
    double t0 = now_s(); llama_decode(g_ctxD, b); llama_synchronize(g_ctxD);
    double ms = (now_s() - t0) * 1e3;
    g_dhost = true;
    { std::lock_guard<std::mutex> l(g_tmu); g_dstep++; g_tok_since_step = 0; }
    g_tcv.notify_all();
    for (int s = 0; s < B; s++) sample_greedy(llama_get_logits_ith(g_ctxD, s), {});  // same host work as serving
    return ms;
  };
  std::vector<llama_token> pp(LP);
  for (int i = 0; i < 20; i++) step();
  std::vector<double> dal;
  { double e = now_s() + T; while (now_s() < e) dal.push_back(step()); }
  printf("bench B=%d L0=%d LP=%d T=%.0f budget=%d gate=%d | decode alone p50/p99 %.2f/%.2f ms\n", B, L0, LP, T, bud, gate, pct(dal, .5), pct(dal, .99));
  for (int pu : pul) {
    // prefill alone
    std::vector<double> pal;
    g_dactive = 0;
    { double e = now_s() + T / 2; while (now_s() < e) { for (auto& x : pp) x = d(rng); double t0 = now_s(); prefill_tokens(g_ctxP, pp, 0, 0, LP, pu); pal.push_back(now_s() - t0); llama_memory_seq_rm(memP, 0, -1, -1); } }
    double palone = LP * pal.size() / std::accumulate(pal.begin(), pal.end(), 0.0);
    // concurrent
    g_dactive = B;
    std::atomic<bool> stop{false};
    std::vector<double> pc, dc;
    std::thread tp([&] { while (!stop) { for (auto& x : pp) x = d(rng); double t0 = now_s(); prefill_tokens(g_ctxP, pp, 0, 0, LP, pu); pc.push_back(now_s() - t0); llama_memory_seq_rm(memP, 0, -1, -1); } });
    for (int i = 0; i < 5; i++) step();
    { double e = now_s() + T; while (now_s() < e) dc.push_back(step()); }
    stop = true; tp.join();
    g_dactive = 0;
    double pconc = pc.empty() ? 0 : LP * pc.size() / std::accumulate(pc.begin(), pc.end(), 0.0);
    long n200 = std::count_if(dc.begin(), dc.end(), [](double x) { return x > 200; });
    long n87 = std::count_if(dc.begin(), dc.end(), [](double x) { return x > 87; });
    double G = pct(dal, .5) / pct(dc, .5) + pconc / palone;
    printf("  pu=%5d | prefill alone %6.0f tok/s, concurrent %6.0f tok/s (x%.2f) | decode concurrent p50/p90/p99/max %6.2f/%6.2f/%7.2f/%7.1f ms (x%.2f) "
           ">87ms %ld >200ms %ld of %zu | G %.2f\n",
           pu, palone, pconc, palone / std::max(1.0, pconc), pct(dc, .5), pct(dc, .9), pct(dc, .99), dc.empty() ? NAN : *std::max_element(dc.begin(), dc.end()),
           pct(dc, .5) / pct(dal, .5), n87, n200, dc.size(), G);
    // stage 2 (platform-independent stall view): threshold PD_BENCH_THR ms (default 87 = mini's 5*T_iter), prompts done
    // while decode ran, and the decode steps longer than half a prefill unit (alone) -- mechanism A shows up as ~1 such
    // step per prompt whatever the absolute unit time is
    {
      const char* te = getenv("PD_BENCH_THR");
      double thr = te ? atof(te) : 87.0, unit_ms = 1e3 * std::min(pu, LP) / std::max(1.0, palone);
      long nthr = std::count_if(dc.begin(), dc.end(), [thr](double x) { return x > thr; });
      long nhalf = std::count_if(dc.begin(), dc.end(), [unit_ms](double x) { return x > 0.5 * unit_ms; });
      printf("  pu=%5d | stage2: thr %.1f ms: >thr %ld | prompts during decode %zu | unit(alone) %.1f ms: steps >0.5*unit %ld | decode alone p50 %.2f\n",
             pu, thr, nthr, pc.size(), unit_ms, nhalf, pct(dal, .5));
    }
    fflush(stdout);
  }
  // stage 2: KV hand-off cost (PD_BENCH_KV=1): llama_state_seq_get_data of an LP-token sequence from ctxP, alone vs while
  // the decode loop runs (same order as serving: prefill with the first pu, then get), and set_data into ctxD alone.
  if (getenv("PD_BENCH_KV")) {
    int pu = pul[0];
    auto getkv = [&](std::vector<double>& gt, std::vector<double>* st) {
      for (auto& x : pp) x = d(rng);
      prefill_tokens(g_ctxP, pp, 0, 0, LP, pu);
      double t0 = now_s();
      size_t sz = llama_state_seq_get_size(g_ctxP, 0);
      std::vector<uint8_t> kv(sz);
      size_t g = llama_state_seq_get_data(g_ctxP, kv.data(), sz, 0);
      gt.push_back((now_s() - t0) * 1e3);
      llama_memory_seq_rm(memP, 0, -1, -1);
      if (st) {  // set into a free ctxD sequence (B), then drop it
        double t1 = now_s();
        llama_state_seq_set_data(g_ctxD, kv.data(), g, B);
        st->push_back((now_s() - t1) * 1e3);
        llama_memory_seq_rm(memD, B, -1, -1);
      }
      return g;
    };
    std::vector<double> ga, sa, gc, dc;
    size_t nbytes = 0;
    g_dactive = 0;
    for (int i = 0; i < 12; i++) nbytes = getkv(ga, B < O.nd ? &sa : nullptr);
    g_dactive = B;
    std::atomic<bool> stop{false};
    std::thread tp([&] { while (!stop) getkv(gc, nullptr); });
    for (int i = 0; i < 5; i++) step();
    { double e = now_s() + T; while (now_s() < e) dc.push_back(step()); }
    stop = true; tp.join();
    g_dactive = 0;
    printf("  kv LP=%d (%.1f MiB) pu=%d | get alone p50/max %.2f/%.2f ms (n %zu) | set alone p50 %.2f ms | get while decode B=%d runs p50/p90/max %.2f/%.2f/%.2f ms (n %zu) | decode p50/p99 %.2f/%.2f\n",
           LP, nbytes / 1048576.0, pu, pct(ga, .5), ga.empty() ? NAN : *std::max_element(ga.begin(), ga.end()), ga.size(), pct(sa, .5), B,
           pct(gc, .5), pct(gc, .9), gc.empty() ? NAN : *std::max_element(gc.begin(), gc.end()), gc.size(), pct(dc, .5), pct(dc, .99));
    fflush(stdout);
  }
  llama_batch_free(b);
}

// ---------------- stats logger ----------------
static void stats_loop() {
  while (g_run) {
    std::this_thread::sleep_for(std::chrono::seconds(10));
    std::lock_guard<std::mutex> l(S.mu);
    double t = now_s(), dt = t - S.t0;
    int q, pa, h, seats;
    { std::lock_guard<std::mutex> lk(g_mu); q = g_queue.size(); pa = g_partial.size(); h = g_handoff.size(); seats = g_seats; }
    if (S.n_steps || S.ptok) {
      LOG("stats %.0fs: dsteps %ld p50/p99/max %.1f/%.1f/%.1f ms (during prefill: n %zu p50/p99 %.1f/%.1f) stalls>200ms %ld | prefill %.0f tok (%.0f tok/s, busy %.0f%%) | "
          "chunk-mode %ld/%ld preempt %ld | moves %ld admit-defer %ld | kv get/set p50 %.1f/%.1f ms | queue %d partial %d handoff %d seats %d dactive %d\n",
          dt, S.n_steps, pct(S.dstep_ms, .5), pct(S.dstep_ms, .99), S.dstep_ms.empty() ? 0 : *std::max_element(S.dstep_ms.begin(), S.dstep_ms.end()),
          S.dstep_ms_pf.size(), pct(S.dstep_ms_pf, .5), pct(S.dstep_ms_pf, .99), S.n_stall200, S.ptok, S.ptok / dt, 100 * S.pbusy_s / dt,
          S.n_chunk_decisions.load(), S.n_decisions.load(), S.n_preempt.load(), S.n_moves, S.n_admit_defer, pct(S.kv_get_ms, .5), pct(S.kv_set_ms, .5), q, pa, h, seats, g_dactive.load());
    }
    S.dstep_ms.clear(); S.dstep_ms_pf.clear(); S.kv_get_ms.clear(); S.kv_set_ms.clear();
    S.n_steps = S.n_stall200 = S.n_moves = S.n_admit_defer = 0; S.n_chunk_decisions = 0; S.n_decisions = 0; S.n_preempt = 0;
    S.ptok = S.pbusy_s = 0; S.t0 = t;
  }
}

// ---------------- HTTP ----------------
static ReqP parse_req(const json& j) {
  auto r = std::make_shared<Req>();
  r->id = g_next_id++;
  const auto& p = j.at("prompt");
  if (p.is_array()) { for (auto& x : p) r->prompt.push_back(x.get<int>()); }
  else if (p.is_string()) {
    std::string s = p.get<std::string>();
    std::vector<llama_token> t(s.size() + 16);
    int n = llama_tokenize(g_vocab, s.c_str(), s.size(), t.data(), t.size(), true, true);
    if (n < 0) { t.resize(-n); n = llama_tokenize(g_vocab, s.c_str(), s.size(), t.data(), t.size(), true, true); }
    t.resize(std::max(0, n)); r->prompt = t;
  }
  if (r->prompt.empty()) throw std::runtime_error("empty prompt");
  r->n_predict = j.value("n_predict", 16);
  if (r->n_predict < 1) r->n_predict = 1;
  if ((int)r->prompt.size() + r->n_predict > O.slot_ctx) throw std::runtime_error("prompt + n_predict exceeds slot context");
  if (j.value("temperature", 0.0) > 0) LOG("warning: temperature > 0 requested, serving greedy\n");
  r->stream = j.value("stream", false);
  if (j.contains("logit_bias") && j["logit_bias"].is_array())
    for (auto& e : j["logit_bias"]) {
      if (!e.is_array() || e.size() != 2 || !e[0].is_number_integer()) continue;
      float v = e[1].is_boolean() ? (e[1].get<bool>() ? 0.0f : -INFINITY) : e[1].get<float>();
      if (e[1].is_boolean() && e[1].get<bool>()) continue;
      r->bias.push_back({e[0].get<int>(), v});
    }
  if (j.value("ignore_eos", false)) for (auto t : g_eog) r->bias.push_back({t, -INFINITY});
  return r;
}

static void serve() {
  httplib::Server svr;
  int nth = std::max(O.nd + 4, (int)std::thread::hardware_concurrency() - 1);
  svr.new_task_queue = [nth] { return new httplib::ThreadPool(nth, nth + 1024); };
  svr.set_tcp_nodelay(true);
  svr.set_socket_options([](int sock) {  // SO_REUSEADDR (TIME_WAIT from the previous server on the port)
    int one = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  });
  svr.set_read_timeout(600);
  svr.set_write_timeout(600);
  svr.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
  svr.Post("/completion", [](const httplib::Request& req, httplib::Response& res) {
    ReqP r;
    try { r = parse_req(json::parse(req.body)); }
    catch (std::exception& e) { res.status = 400; res.set_content(jdump({{"error", e.what()}}), "application/json"); return; }
    r->t_arrive = now_s();
    {
      std::lock_guard<std::mutex> lk(g_mu);
      g_queue.push_back(r);
      g_recent.push_back({r->t_arrive, (int)r->prompt.size()});
    }
    g_pcv.notify_all();
    if (r->stream) {
      res.set_chunked_content_provider("text/event-stream",
        [r](size_t, httplib::DataSink& sink) -> bool {
          std::unique_lock<std::mutex> l(r->mu);
          r->cv.wait(l, [&] { return !r->msgs.empty() || r->finished; });
          while (!r->msgs.empty()) {
            std::string m = "data: " + r->msgs.front() + "\n\n";
            r->msgs.pop_front();
            l.unlock();
            if (!sink.write(m.data(), m.size())) { r->cancelled = true; return false; }
            l.lock();
          }
          if (r->finished && r->msgs.empty()) { sink.done(); }
          return true;
        },
        [r](bool) { if (!r->finished) r->cancelled = true; });
    } else {
      std::unique_lock<std::mutex> l(r->mu);
      r->cv.wait(l, [&] { return r->finished; });
      res.set_content(r->msgs.back(), "application/json");
    }
  });
  LOG("listening on %s:%d (http threads %d)\n", O.host.c_str(), O.port, nth);
  if (!svr.bind_to_port(O.host, O.port)) { LOG("bind %s:%d failed: %s\n", O.host.c_str(), O.port, strerror(errno)); exit(1); }
  if (!svr.listen_after_bind()) { LOG("listen_after_bind failed: %s\n", strerror(errno)); exit(1); }
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
    if (a == "-m") O.model = nx();
    else if (a == "--host") O.host = nx();
    else if (a == "--port") O.port = atoi(nx().c_str());
    else if (a == "--nd") O.nd = atoi(nx().c_str());
    else if (a == "--slot-ctx") O.slot_ctx = atoi(nx().c_str());
    else if (a == "--pu") O.pu = atoi(nx().c_str());
    else if (a == "--budget") O.budget = atoi(nx().c_str());
    else if (a == "--gate") O.gate = atoi(nx().c_str());
    else if (a == "--tail") O.tail = atoi(nx().c_str());
    else if (a == "-t" || a == "--threads") O.threads = atoi(nx().c_str());
    else if (a == "--short-max") O.short_max = atoi(nx().c_str());
    else if (a == "--long-min") O.long_min = atoi(nx().c_str());
    else if (a == "--chunk") O.chunk = atoi(nx().c_str());
    else if (a == "--pend-max") O.pend_max = atoi(nx().c_str());
    else if (a == "--window") O.window = atof(nx().c_str());
    else if (a == "--aging") O.aging = atof(nx().c_str());
    else if (a == "--no-compact") O.compact = false;
    else if (a == "--no-adaptive") O.adaptive = false;
    else if (a == "--no-selftest") O.selftest = false;
    else if (a == "--bench") O.bench = nx();
    // llama-server flags passed by pdlib.sh srv_start: accepted and ignored (this server always offloads all layers,
    // never caches prompts, uses FA)
    else if (a == "-ngl" || a == "--cache-ram" || a == "-c" || a == "-np" || a == "-b" || a == "-ub" || a == "-fa") nx();
    else if (a == "--no-cache-prompt" || a == "--no-warmup" || a == "-cb") {}
    else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  if (O.model.empty()) { fprintf(stderr, "usage: pdserver -m MODEL [options]\n"); return 1; }
  const char* hq = getenv("GPU_MAX_HW_QUEUES");
  LOG("pdserver: tail %d model %s nd %d slot_ctx %d pu %d budget %d gate %d compact %d adaptive %d short<=%d long>%d chunk %d pend<%d window %.0fs aging %.1fs threads %d GPU_MAX_HW_QUEUES=%s\n",
      O.tail, O.model.c_str(), O.nd, O.slot_ctx, O.pu, O.budget, O.gate, O.compact, O.adaptive, O.short_max, O.long_min, O.chunk, O.pend_max, O.window, O.aging,
      O.threads, hq ? hq : "(unset)");
  if (!hq || atoi(hq) < 8) LOG("WARNING: GPU_MAX_HW_QUEUES < 8 -- stage 0 saw intermittent decode starvation with the default\n");
  llama_log_set([](ggml_log_level lvl, const char* txt, void*) { if (lvl >= GGML_LOG_LEVEL_INFO && lvl != GGML_LOG_LEVEL_CONT) fputs(txt, stderr); }, nullptr);
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  g_model = llama_model_load_from_file(O.model.c_str(), mp);
  if (!g_model) { LOG("model load failed\n"); return 1; }
  g_vocab = llama_model_get_vocab(g_model);
  g_nvocab = llama_vocab_n_tokens(g_vocab);
  for (int t = 0; t < g_nvocab; t++) if (llama_vocab_is_eog(g_vocab, t)) g_eog.push_back(t);
  // both contexts: non-unified, same n_seq_max (=> same n_stream, required by llama_state_seq_set_data)
  int pb = std::max({O.pu, 512});
  if (!O.bench.empty()) {  // bench: ctxP must take the largest unit in the spec
    std::string sp = O.bench; size_t c = 0;
    for (int k = 0; k < 4; k++) c = sp.find(',', c) + 1;
    std::string pl = sp.substr(c, sp.find(',', c) == std::string::npos ? std::string::npos : sp.find(',', c) - c);
    for (size_t a = 0; a < pl.size();) { size_t e = pl.find(':', a); pb = std::max(pb, atoi(pl.substr(a, e - a).c_str())); if (e == std::string::npos) break; a = e + 1; }
  }
  g_ctxP = make_ctx(O.nd, pb);
  g_ctxD = make_ctx(O.nd, std::max(O.nd, 512));
  for (int s = O.nd - 1; s >= 0; s--) g_pfree.push_back(s);
  LOG("contexts ready: ctxP n_ctx %u n_batch %d, ctxD n_ctx %u, %zu EOG tokens\n", llama_n_ctx(g_ctxP), pb, llama_n_ctx(g_ctxD), g_eog.size());
  if (!O.bench.empty()) { bench(O.bench); return 0; }
  if (O.selftest && !selftest()) { LOG("selftest FAILED: decode is serialised behind prefill; refusing to serve\n"); return 2; }
  std::thread tp(prefill_loop), td(decode_loop), ts(stats_loop);
  tp.detach(); td.detach(); ts.detach();
  serve();
  return 0;
}
