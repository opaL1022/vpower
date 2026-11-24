// dualctx.cpp -- feasibility test for single-process same-GPU P/D: two llama_contexts sharing ONE llama_model
// (weights loaded once), one thread doing prefill (ctxP), one thread doing batched decode (ctxD), each context has
// its own ggml-hip backend instance => its own HIP stream.  Measures:
//   (1) decode step time and prefill time: alone vs concurrent  (overlap gain G = Dalone/Dconc + Palone/Pconc;
//       G ~ 1 => GPU time-sliced/serialised, G > 1 => real concurrent execution helped)
//   (2) same with the decode context's HIP stream created at HIGH priority (and prefill at LOW): we interpose
//       hipStreamCreateWithFlags in this executable (-rdynamic) and create the stream with
//       hipStreamCreateWithPriority using a thread_local priority.
//   (3) KV transfer of one 2048-token sequence ctxP -> ctxD with llama_state_seq_get_data/set_data (host buffer)
//       and the _ext ON_DEVICE flag; correctness = next-token logits match between ctxP and ctxD.
// build (on mini): see build_dualctx.sh
#include "llama.h"
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ---------------- stream-priority interposer ----------------
static thread_local int tl_prio = 0;   // 0 = untouched
static thread_local const char* tl_name = "main";
static std::mutex g_log_mu;
extern "C" hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned int flags) {
  typedef hipError_t (*fn_t)(hipStream_t*, unsigned int);
  typedef hipError_t (*fnp_t)(hipStream_t*, unsigned int, int);
  static fn_t real = (fn_t)dlvsym(RTLD_NEXT, "hipStreamCreateWithFlags", "hip_4.2");
  static fnp_t realp = (fnp_t)dlvsym(RTLD_NEXT, "hipStreamCreateWithPriority", "hip_4.2");
  hipError_t e = tl_prio ? realp(s, flags, tl_prio) : real(s, flags);
  int got = -99; hipStreamGetPriority(*s, &got);
  { std::lock_guard<std::mutex> l(g_log_mu); fprintf(stderr, "[interposer] thread=%s stream=%p requested_prio=%d got=%d\n", tl_name, (void*)*s, tl_prio, got); }
  return e;
}

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double pct(std::vector<double> v, double p) { if (v.empty()) return NAN; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1)))]; }
static double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? NAN : s / v.size(); }

static llama_model* g_model;
static int g_nvocab;
static std::mt19937 g_rng(1);
static std::vector<llama_token> rand_tokens(int n, unsigned seed) {
  std::mt19937 r(seed); std::uniform_int_distribution<int> d(1000, 30000);
  std::vector<llama_token> t(n); for (auto& x : t) x = d(r); return t;
}

static llama_context* make_ctx(int n_ctx, int n_seq, int n_batch, int n_ubatch, bool unified = false) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = n_ctx; cp.n_seq_max = n_seq; cp.n_batch = n_batch; cp.n_ubatch = n_ubatch;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.kv_unified = unified; cp.no_perf = true;
  cp.n_threads = 4; cp.n_threads_batch = 4;
  llama_context* c = llama_init_from_model(g_model, cp);
  if (!c) { fprintf(stderr, "ctx create failed\n"); exit(1); }
  return c;
}

// add a sequence of tokens for seq s starting at pos p0; logits only on last
static void decode_seq(llama_context* c, const std::vector<llama_token>& t, int s, int p0) {
  int nb = llama_n_batch(c);
  for (size_t off = 0; off < t.size(); off += nb) {
    int n = std::min<size_t>(nb, t.size() - off);
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = t[off + i]; b.pos[i] = p0 + off + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = s; b.logits[i] = (off + i == t.size() - 1); }
    b.n_tokens = n;
    if (llama_decode(c, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    llama_batch_free(b);
  }
  llama_synchronize(c);
}

struct DecodeState { llama_context* c; int B; int L0; int pos; std::vector<double> steps; };
static void decode_setup(DecodeState& d) {
  for (int s = 0; s < d.B; s++) decode_seq(d.c, rand_tokens(d.L0, 100 + s), s, 0);
  d.pos = d.L0;
}
static void decode_step(DecodeState& d) {
  if (d.pos >= d.L0 + 256) {  // keep context length bounded: drop generated tail
    for (int s = 0; s < d.B; s++) llama_memory_seq_rm(llama_get_memory(d.c), s, d.L0, -1);
    d.pos = d.L0;
  }
  llama_batch b = llama_batch_init(d.B, 0, 1);
  for (int s = 0; s < d.B; s++) { b.token[s] = 1000 + (d.pos * 7 + s) % 20000; b.pos[s] = d.pos; b.n_seq_id[s] = 1; b.seq_id[s][0] = s; b.logits[s] = 1; }
  b.n_tokens = d.B;
  double t0 = now_s();
  if (llama_decode(d.c, b) != 0) { fprintf(stderr, "decode step failed\n"); exit(1); }
  llama_synchronize(d.c);
  d.steps.push_back((now_s() - t0) * 1e3);
  llama_batch_free(b);
  d.pos++;
}

struct PrefillState { llama_context* c; int L; std::vector<double> iters; unsigned k = 0; };
static void prefill_iter(PrefillState& p) {
  llama_memory_clear(llama_get_memory(p.c), true);
  auto t = rand_tokens(p.L, 5000 + p.k++);
  double t0 = now_s();
  decode_seq(p.c, t, 0, 0);
  p.iters.push_back((now_s() - t0) * 1e3);
}

// decode one token for each seq in `ids` (positions tracked per seq in pos[]); returns step ms
static double decode_ids(llama_context* c, const std::vector<int>& ids, std::vector<int>& pos, int L0) {
  for (int s : ids) if (pos[s] >= L0 + 256) { llama_memory_seq_rm(llama_get_memory(c), s, L0, -1); pos[s] = L0; }
  llama_batch b = llama_batch_init(ids.size(), 0, 1);
  for (size_t k = 0; k < ids.size(); k++) { int s = ids[k]; b.token[k] = 1000 + (pos[s] * 7 + s) % 20000; b.pos[k] = pos[s]; b.n_seq_id[k] = 1; b.seq_id[k][0] = s; b.logits[k] = 1; }
  b.n_tokens = ids.size();
  double t0 = now_s();
  if (llama_decode(c, b) != 0) { fprintf(stderr, "decode_ids failed\n"); exit(1); }
  llama_synchronize(c);
  double ms = (now_s() - t0) * 1e3;
  llama_batch_free(b);
  for (int s : ids) pos[s]++;
  return ms;
}

static void report(const char* name, const std::vector<double>& d, const std::vector<double>& p) {
  printf("%-34s decode step ms p50/p90/p99=%6.2f/%6.2f/%7.2f (n=%zu)  prefill ms mean/p50/max=%7.1f/%7.1f/%7.1f (n=%zu)\n",
         name, pct(d, .5), pct(d, .9), pct(d, .99), d.size(), mean(p), pct(p, .5), p.empty() ? NAN : *std::max_element(p.begin(), p.end()), p.size());
  fflush(stdout);
}

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : nullptr;
  int B = argc > 2 ? atoi(argv[2]) : 8;          // decode batch (sequences)
  int L0 = argc > 3 ? atoi(argv[3]) : 512;       // decode context length
  int LP = argc > 4 ? atoi(argv[4]) : 2048;      // prefill length
  double T = argc > 5 ? atof(argv[5]) : 6.0;     // seconds per phase
  const char* only = argc > 6 ? argv[6] : "all"; // all | overlap | kv
  llama_backend_init();
  llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 999;
  g_model = llama_model_load_from_file(path, mp);
  if (!g_model) { fprintf(stderr, "model load failed\n"); return 1; }
  int lo = 0, hi = 0; hipDeviceGetStreamPriorityRange(&lo, &hi);
  printf("model=%s B=%d L0=%d LP=%d T=%.1f s  stream prio range least=%d greatest=%d\n", path, B, L0, LP, T, lo, hi);

  if (!strcmp(only, "all") || !strcmp(only, "overlap") || !strcmp(only, "overlap_default")) {
    struct Variant { const char* name; int dprio, pprio; };
    std::vector<Variant> vars = {{"default priority", 0, 0}, {"decode HIGH / prefill LOW", hi, lo}, {"decode HIGH / prefill normal", hi, 0}};
    if (!strcmp(only, "overlap")) {} else vars.resize(1);
    for (auto& v : vars) {
      printf("=== variant: %s\n", v.name);
      DecodeState d{}; PrefillState p{}; d.B = B; d.L0 = L0; p.L = LP;
      // each context is created and first used inside its own thread so its HIP stream gets that thread's priority
      std::thread td([&] { tl_prio = v.dprio; tl_name = "decode"; d.c = make_ctx(B * (L0 + 320), B, 512, 512); decode_setup(d); });
      std::thread tp([&] { tl_prio = v.pprio; tl_name = "prefill"; p.c = make_ctx(LP + 64, 1, 2048, 512); prefill_iter(p); });
      td.join(); tp.join();
      // the backend may be used from other threads later; streams already exist, so priority sticks
      std::atomic<bool> stop{false};
      auto run_d = [&](double secs) { double e = now_s() + secs; while (now_s() < e && !stop) decode_step(d); };
      auto run_p = [&](double secs) { double e = now_s() + secs; while (now_s() < e && !stop) prefill_iter(p); };
      run_d(1.0); run_p(1.0); d.steps.clear(); p.iters.clear();
      run_d(T); auto dA = d.steps; d.steps.clear();
      run_p(T); auto pA = p.iters; p.iters.clear();
      report("decode alone / prefill alone", dA, pA);
      { std::thread a([&] { run_d(T); }); std::thread b([&] { run_p(T); }); a.join(); b.join(); }
      report("concurrent (2 threads, 2 ctx)", d.steps, p.iters);
      double G = pct(dA, .5) / pct(d.steps, .5) + mean(pA) / mean(p.iters);
      printf("overlap gain G = Dalone/Dconc + Palone/Pconc = %.3f  (decode slowdown x%.2f, prefill slowdown x%.2f)\n", G,
             pct(d.steps, .5) / pct(dA, .5), mean(p.iters) / mean(pA));
      // time-multiplexed reference in ONE thread: alternate one prefill with k decode steps (what a lock-step loop does)
      d.steps.clear(); p.iters.clear();
      { double e = now_s() + T; while (now_s() < e) { prefill_iter(p); for (int k = 0; k < 20; k++) decode_step(d); } }
      report("lock-step 1 thread (P then 20 D)", d.steps, p.iters);
      llama_free(d.c); llama_free(p.c);
    }
  }

  if (!strcmp(only, "all") || !strcmp(only, "kv")) {
    printf("=== KV transfer ctxP -> ctxD, %d tokens\n", LP);
    llama_context* cP = make_ctx(LP + 64, 1, 2048, 512);
    // ctxD with a unified KV buffer (n_stream = 1, like ctxP): a non-unified multi-seq ctxD has n_stream = n_seq and
    // llama_state_seq_set_data refuses the copy ("n_stream mismatch", found in run 1)
    llama_context* cD = make_ctx(2 * (LP + 64), 2, 512, 512, true);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(g_model));
    for (int rep = 0; rep < 4; rep++) {
      llama_memory_clear(llama_get_memory(cP), true); llama_memory_clear(llama_get_memory(cD), true);
      auto t = rand_tokens(LP, 777 + rep);
      double t0 = now_s(); decode_seq(cP, t, 0, 0); double tpf = now_s() - t0;
      for (int mode = 0; mode < 1; mode++) {  // mode 1 (ON_DEVICE) aborts across contexts: GGML_ASSERT(mem_storage.find(seq_id_read)) (run kv1)
        llama_state_seq_flags fl = mode ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE;
        llama_memory_seq_rm(llama_get_memory(cD), 1, -1, -1);
        t0 = now_s(); size_t sz = llama_state_seq_get_size_ext(cP, 0, fl); double tsz = now_s() - t0;
        std::vector<uint8_t> buf(sz);
        t0 = now_s(); size_t g = llama_state_seq_get_data_ext(cP, buf.data(), sz, 0, fl); double tg = now_s() - t0;
        t0 = now_s(); size_t s = llama_state_seq_set_data_ext(cD, buf.data(), g, 1, fl); llama_synchronize(cD); double ts = now_s() - t0;
        // correctness: next token logits at pos LP in both contexts
        llama_token nt = 4242;
        llama_batch b = llama_batch_init(1, 0, 1);
        b.n_tokens = 1; b.token[0] = nt; b.pos[0] = LP; b.n_seq_id[0] = 1; b.logits[0] = 1;
        b.seq_id[0][0] = 0; llama_decode(cP, b); std::vector<float> lp(llama_get_logits_ith(cP, 0), llama_get_logits_ith(cP, 0) + nv);
        llama_memory_seq_rm(llama_get_memory(cP), 0, LP, -1);
        b.seq_id[0][0] = 1; int rc = s > 0 ? llama_decode(cD, b) : -1;
        double maxd = NAN; int am1 = -1, am2 = -2;
        if (rc == 0 && s > 0) {
          const float* ld = llama_get_logits_ith(cD, 0); maxd = 0;
          for (int i = 0; i < nv; i++) maxd = std::max(maxd, (double)fabsf(ld[i] - lp[i]));
          am1 = std::max_element(lp.begin(), lp.end()) - lp.begin(); am2 = std::max_element(ld, ld + nv) - ld;
        }
        llama_batch_free(b);
        printf("rep %d %-9s prefill %.1f ms | size %.1f MiB (get_size %.2f ms) get %.2f ms set %.2f ms (set returned %zu) | "
               "next-token logits max|diff| %.3g argmax %d vs %d (decode rc %d)\n", rep, mode ? "ON_DEVICE" : "host", tpf * 1e3,
               sz / 1048576.0, tsz * 1e3, tg * 1e3, ts * 1e3, s, maxd, am1, am2, rc);
        fflush(stdout);
      }
    }
    llama_free(cP); llama_free(cD);
  }
  if (!strcmp(only, "subset")) {
    // is decode slower when only a subset of a multi-seq context's sequences decode? (llama-server symptom:
    // ITL p50 higher with slots partly occupied than with all slots busy)
    const int NS = 16;
    std::vector<std::pair<const char*, std::vector<int>>> sets = {
      {"6 contiguous {0..5}", {0,1,2,3,4,5}}, {"6 strided {0,3,..,15}", {0,3,6,9,12,15}},
      {"6 scattered {1,4,7,8,13,14}", {1,4,7,8,13,14}}, {"12 contiguous {0..11}", {0,1,2,3,4,5,6,7,8,9,10,11}},
      {"all 16", {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}}};
    for (int uni = 0; uni < 2; uni++) {
      for (int nseq : {6, NS}) {
        llama_context* c = make_ctx(nseq * 1088, nseq, 512, 512, uni == 1);
        std::vector<int> pos(nseq, 0);
        for (int q = 0; q < nseq; q++) { decode_seq(c, rand_tokens(L0, 100 + q), q, 0); pos[q] = L0; }
        for (auto& st : sets) {
          bool ok = true; for (int q : st.second) if (q >= nseq) ok = false;
          if (!ok) continue;
          for (int i = 0; i < 10; i++) decode_ids(c, st.second, pos, L0);
          std::vector<double> v; double e = now_s() + T;
          while (now_s() < e) v.push_back(decode_ids(c, st.second, pos, L0));
          printf("subset %s n_seq_max=%2d %-28s B=%2zu step p50/p99 %6.2f/%6.2f ms (n=%zu)\n", uni ? "UNIFIED    " : "non-unified", nseq,
                 st.first, st.second.size(), pct(v, .5), pct(v, .99), v.size());
          fflush(stdout);
        }
        llama_free(c);
      }
    }
  }
  // timestamped logs for the matched dual-process vs dual-context comparison:
  //  donly: decode B seqs for T s;  ponly: prefill LP repeatedly for T s;  both: same two loops in one process
  //  (decode thread for T s, prefill thread starts after T/3 and runs T/3).  Lines: "D <t_end_s> <ms>" / "P <t_end_s> <ms>"
  if (!strcmp(only, "donly") || !strcmp(only, "ponly") || !strcmp(only, "both")) {
    bool wantD = strcmp(only, "ponly") != 0, wantP = strcmp(only, "donly") != 0;
    DecodeState d{}; PrefillState p{}; d.B = B; d.L0 = L0; p.L = LP;
    std::thread td, tp;
    if (wantD) td = std::thread([&] { tl_name = "decode"; d.c = make_ctx(B * (L0 + 320), B, 512, 512); decode_setup(d); });
    if (wantP) tp = std::thread([&] { tl_name = "prefill"; p.c = make_ctx(LP + 64, 1, 2048, 512); prefill_iter(p); });
    if (td.joinable()) td.join(); if (tp.joinable()) tp.join();
    printf("READY %.6f\n", now_s()); fflush(stdout);
    std::mutex mu;
    auto runD = [&](double secs) { for (int i = 0; i < 10; i++) decode_step(d); d.steps.clear(); double e = now_s() + secs;
      while (now_s() < e) { decode_step(d); std::lock_guard<std::mutex> l(mu); printf("D %.6f %.3f\n", now_s(), d.steps.back()); } };
    auto runP = [&](double secs) { double e = now_s() + secs;
      while (now_s() < e) { prefill_iter(p); std::lock_guard<std::mutex> l(mu); printf("P %.6f %.3f\n", now_s(), p.iters.back()); } };
    if (!strcmp(only, "both")) {
      std::thread a([&] { runD(T); });
      std::thread b([&] { std::this_thread::sleep_for(std::chrono::duration<double>(T / 3)); runP(T / 3); });
      a.join(); b.join();
    } else if (wantD) runD(T); else runP(T);
    fflush(stdout);
    if (d.c) llama_free(d.c); if (p.c) llama_free(p.c);
  }
  if (!strcmp(only, "kv2")) {
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(g_model));
    // (1) non-unified source and destination with the SAME n_seq_max (=> same n_stream): does set_data accept it?
    for (int nseq : {2, B + 1}) {
      llama_context* cP = make_ctx(nseq * (LP + 64), nseq, 2048, 512, false);
      llama_context* cD = make_ctx(nseq * (LP + 64), nseq, 512, 512, false);
      for (int rep = 0; rep < 3; rep++) {
        llama_memory_clear(llama_get_memory(cP), true); llama_memory_clear(llama_get_memory(cD), true);
        auto t = rand_tokens(LP, 900 + rep); decode_seq(cP, t, 0, 0);
        size_t sz = llama_state_seq_get_size(cP, 0); std::vector<uint8_t> buf(sz);
        double t0 = now_s(); size_t g = llama_state_seq_get_data(cP, buf.data(), sz, 0); double tg = now_s() - t0;
        t0 = now_s(); size_t s = llama_state_seq_set_data(cD, buf.data(), g, 1); llama_synchronize(cD); double ts = now_s() - t0;
        double maxd = NAN;
        if (s > 0) {
          llama_batch b = llama_batch_init(1, 0, 1); b.n_tokens = 1; b.token[0] = 4242; b.pos[0] = LP; b.n_seq_id[0] = 1; b.logits[0] = 1;
          b.seq_id[0][0] = 0; llama_decode(cP, b); std::vector<float> lp(llama_get_logits_ith(cP, 0), llama_get_logits_ith(cP, 0) + nv);
          b.seq_id[0][0] = 1; llama_decode(cD, b); const float* ld = llama_get_logits_ith(cD, 0); maxd = 0;
          for (int i = 0; i < nv; i++) maxd = std::max(maxd, (double)fabsf(ld[i] - lp[i]));
          llama_memory_seq_rm(llama_get_memory(cP), 0, LP, -1); llama_batch_free(b);
        }
        printf("kv2 non-unified n_seq=%d rep %d: size %.1f MiB get %.2f ms set %.2f ms (set returned %zu) max|dlogit| %.3g\n",
               nseq, rep, sz / 1048576.0, tg * 1e3, ts * 1e3, s, maxd); fflush(stdout);
      }
      llama_free(cP); llama_free(cD);
    }
    // (2) decode-step cost at batch B, context L0: unified vs non-unified KV (same n_ctx)
    for (int uni = 0; uni < 2; uni++) {
      DecodeState d{}; d.B = B; d.L0 = L0;
      d.c = make_ctx((B + 1) * (LP + 64), B + 1, 512, 512, uni == 1);
      decode_setup(d);
      for (int i = 0; i < 20; i++) decode_step(d);
      d.steps.clear();
      double e = now_s() + T; while (now_s() < e) decode_step(d);
      printf("decode step B=%d L0=%d n_ctx=%d %s: p50/p99 %.2f/%.2f ms (n=%zu)\n", B, L0, (B + 1) * (LP + 64),
             uni ? "UNIFIED" : "non-unified", pct(d.steps, .5), pct(d.steps, .99), d.steps.size()); fflush(stdout);
      llama_free(d.c);
    }
  }
  llama_model_free(g_model);
  return 0;
}
