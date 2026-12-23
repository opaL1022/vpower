#!/bin/bash
# Start an arm, measure it, stop it.   usage: run/bench.sh <arm> <workload a|b|c|d> "<rates in req/s>" [requests per rate, default 1000]
# Example: run/bench.sh L4S a "8 14 16" 300        Output: $VP_WORK/out/<arm>_<workload>/<arm>.{warm,solo,r<rate>}.json
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARM="$1"; WL="$2"; RATES="$3"; N="${4:-1000}"
[ -n "$RATES" ] || die 'usage: run/bench.sh <arm> <workload> "<rates>" [requests per rate]'
workload "$WL"
[ $(echo $RATES | wc -w) -le 14 ] || die "at most 14 rates (16 prompt slices, 2 used by warm-up and solo)"
[ -f "$PROMPTS/x3_pool_${POOL}_k0.json" ] || die "run run/make_prompts.sh first"
export VP_OUT="$VP_WORK/out/${ARM}_$WL"
[ -e "$VP_OUT" ] && die "$VP_OUT exists; move it away first"
mkdir -p "$VP_OUT" || die "cannot create $VP_OUT"
curl -s -m 2 "http://127.0.0.1:$VP_PORT/health" > /dev/null && die "port $VP_PORT is already in use; set VP_PORT"
R=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
[ $(( ${R:-0} & 0x88 )) -eq 0 ] || die "GPU is in hardware slowdown / power brake ($R); results would be meaningless"

bash "$REPO/run/serve.sh" "$ARM" "$WL" > "$VP_OUT/server.log" 2>&1 & SP=$!
trap 'kill $SP 2>/dev/null; for _ in $(seq 20); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null' EXIT
echo "waiting for the server (model load + CUDA graph capture; log: $VP_OUT/server.log)"
ok=0; T0=$SECONDS
while [ $((SECONDS - T0)) -lt "${VP_START_TIMEOUT:-1500}" ]; do
  kill -0 $SP 2>/dev/null || break
  curl -s -m 2 "http://127.0.0.1:$VP_PORT/health" > /dev/null && { ok=1; break; }
  sleep 2
done
[ $ok = 1 ] || { tail -20 "$VP_OUT/server.log"; die "server did not start"; }

K=0; FAIL=0
PIN=(); [ -n "${VP_CPUS_CLIENT:-}" ] && PIN=(taskset -c "$VP_CPUS_CLIENT")
bench() {  # bench <name> <seed> <requests> <rate> [max concurrency]
  local f="$VP_OUT/$ARM.$1" mc=(); [ -n "${5:-}" ] && mc=(--max-concurrency "$5")
  if [ -n "${VP_BARRIER:-}" ]; then   # demo only (off by default): start each phase together with the other arm(s)
    touch "$VP_BARRIER/$ARM.$1"
    local t0=$SECONDS
    until [ $(ls "$VP_BARRIER" | grep -c "\.$1\$") -ge "${VP_BARRIER_N:-2}" ] || [ $((SECONDS - t0)) -ge "${VP_BARRIER_TIMEOUT:-900}" ]; do sleep 0.5; done
  fi
  "${PIN[@]}" "$VP_PY" -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port "$VP_PORT" --dataset-name sharegpt \
    --dataset-path "$PROMPTS/x3_pool_${POOL}_k$K.json" --sharegpt-output-len $OL --sharegpt-context-len $CTX \
    --num-prompts "$3" --request-rate "$4" "${mc[@]}" --seed "$2" --tokenizer "$VP_MODEL" --disable-tqdm \
    --output-file "$f.json" --output-details > "$f.bench.log" 2>&1 || { echo "  $1 FAILED, see $f.bench.log"; FAIL=1; }
  K=$((K + 1))
  echo "  $1: $(grep -E 'Output token throughput|Median TTFT|Median TPOT|P99 ITL' "$f.bench.log" | tr -s ' ' | paste -sd'|')"
}
bench warm 3 64 inf
bench solo 7 64 inf 1
case "$ARM" in L4*) "$VP_PY" "$REPO/src/pd/slo_ref.py" "$VP_OUT/$ARM.solo.json" "$VP_OUT/$ARM.slo.json" "$REF" || die "no controller SLO" ;; esac
j=0; for r in $RATES; do bench "r$r" $((1000 + j)) "$N" "$r"; j=$((j + 1)); done
grep -E "Traceback|\[vp_bwa\] (installed|SLO)|\[vp_dec_attn\] installed" "$VP_OUT/server.log" | sort | uniq -c | cut -c1-200
echo "results: $VP_OUT"
exit $FAIL
