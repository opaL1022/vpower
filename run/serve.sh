#!/bin/bash
# Start one server in the foreground.   usage: run/serve.sh <arm> [workload a|b|c|d] [--print]
#   B0   SGLang mixed chunked prefill 4096 (baseline)     B0S  B0 + EAGLE3
#   L1   same-GPU PD: two loops, two streams, decode stream has priority, eager prefill
#   L2   L1 + prefill CUDA graph                          L3   L2 + short-first + adaptive 4096 chunks      L3S  L3 + EAGLE3
#   L4   L3 + BWA overlap control                         L4S  L4 + EAGLE3 (final system)
# --print shows the environment and command without starting anything. VP_OUT = directory for logs.
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARM="$1"; WL="${2:-a}"; [ "$WL" = --print ] && WL=a
workload "$WL"
OUT="${VP_OUT:-$VP_WORK/out/${ARM}_$WL}"
GRAPH_BS="128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3328 3584 3840 4096 4608 5120 5632 6144 6656 7168 7680 8192 8704 9216 9728 10240 10752 11264 11776 12288 12800 13312 13824 14336 14848 15360 15872 16384"

HOOK=pyhook41
E=(VP_DG_SMS_TABLE=1 VP_PD_ADAPT_T=5 VP_DEC_ATTN=v3 VP_DEC_ATTN_LOG=1 "VP_PD_ADAPT_LOG=$OUT/$ARM.adapt.csv"
   "SGLANG_MOE_CONFIG_DIR=${SGLANG_MOE_CONFIG_DIR:-$REPO/results/moecfg_tuned}"
   "TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$VP_WORK/cache/triton}" "DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-$VP_WORK/cache/deepgemm}")
A=(--model-path "$VP_MODEL" --host 127.0.0.1 --port "$VP_PORT" --mem-fraction-static 0.80 --context-length "$CTX"
   --max-running-requests 256 --disable-radix-cache --page-size 256)
mixed() { A+=(--chunked-prefill-size 4096 --enable-mixed-chunk); }
pd() {
  A+=(--chunked-prefill-size -1 --enable-pdmux --pdmux-config-path "$OUT/pdmux.yaml")
  E+=(VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed "VP_GC_LIB=$BUILD/vp_gc.so" VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1 VP_PDMUX_OVERLAP=1
      "VP_PDMUX_LOG=$OUT/$ARM.ctl.csv" VP_PD_FENCE=4 VP_PD_DEFER=1 VP_PD_REUSECHK=1)
}
graph()  { A+=(--cuda-graph-bs-prefill $GRAPH_BS); E+=(VP_PDMUX_PGRAPH=1); }
policy() { E+=(VP_PD_ADAPT=4 VP_PD_PIPE=1 VP_PD_SJF=1 VP_PD_CHUNK=4096); }
bwa() {
  E+=(VP_BWA=1 VP_BWA_SMAXIS=1 VP_BWA_REVERSE=1 VP_BWA_LEAD_K=4 VP_BWA_W=M2b "VP_PACE_LIB=$BUILD/vp_pace.so" "YS_LIB=$BUILD/yld_side_k.so"
      "VP_PH43_DIR=$REPO/src/pyhook43" "VP_PH41_DIR=$REPO/src/pyhook41" "VP_BWA_CTRL_DIR=$BUILD/ctrl"
      "VP_BWA_TREF=$REPO/src/pyhook43/tref.json" VP_BWA_TREF_MODE=fill "VP_BWA_TREF_LOG=$OUT/$ARM.tref.jsonl"
      "VP_BWA_LOG=$OUT/$ARM.bwa.jsonl" "VP_BWA_STEPLOG=$OUT/$ARM.steplog.jsonl"
      "VP_BWA_SLO_TPOT_MS=$SLO_TPOT" "VP_BWA_SLO_TTFT_MS=$SLO_TTFT" "VP_BWA_SLO_FILE=$OUT/$ARM.slo.json")
}
spec() {
  E+=(SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1)
  A+=(--attention-backend fa3 --speculative-algorithm EAGLE3 --speculative-draft-model-path "$VP_DRAFT"
      --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
}
case "$ARM" in
  B0)  mixed ;;
  B0S) mixed; spec ;;
  L1)  pd ;;
  L2)  pd; graph ;;
  L3)  pd; graph; policy ;;
  L3S) pd; graph; policy; spec ;;
  L4)  pd; graph; policy; bwa; HOOK=pyhook45 ;;
  L4S) pd; graph; policy; bwa; spec; HOOK=pyhook55 ;;
  *)   die "unknown arm '$ARM' (B0 B0S L1 L2 L3 L3S L4 L4S)" ;;
esac
E+=("PYTHONPATH=$REPO/src/$HOOK")
case " $* " in *" --print "*) printf 'env'; printf ' %q' "${E[@]}"; printf ' %q' "$VP_PY" -m sglang.launch_server "${A[@]}"; echo; exit 0 ;; esac

V=$("$VP_PY" -c 'import sglang; print(sglang.__version__)') || die "cannot import sglang with $VP_PY"
[ "$V" = 0.5.19 ] || die "SGLang $V found; the hooks patch internals of 0.5.19 only"
case "$ARM" in L*) [ -f "$BUILD/vp_gc.so" ] || die "run run/build.sh first" ;; esac
mkdir -p "$OUT" || die "cannot create $OUT"
printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > "$OUT/pdmux.yaml"   # required by SGLang; unused with VP_PDMUX_PRIO=1
PIN=(); [ -n "${VP_CPUS_SERVER:-}" ] && PIN=(taskset -c "$VP_CPUS_SERVER")
exec env "${E[@]}" "${PIN[@]}" "$VP_PY" -m sglang.launch_server "${A[@]}"
