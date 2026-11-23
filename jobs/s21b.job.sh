#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:29:00
# vPower S21b: S21 with the GPU-side actuator (shim13 vf_milli, VP_SENS_DEFAULT=1 => on-stream idle insertion) for both
# our controller (vp_power10, regularised RLS) and the TGS-style one (vp_balloon8), and 12 CPUs (partition max per GPU). S21: two latency-sensitive tenants. Two independent SGLang servers (Qwen3-4B, prefill-heavy, in 3072 / out 8,
# 8 req/s each) share one H200, MPS 50/50, both under shim13 (duty actuator + busy accounting). Arms: each alone; both
# with none / TGS protecting A (duty AIMD on A2 from A's TTFT p90 vs 1.3x A-alone median) / TGS protecting A2 /
# shares (equal dynamic-power shares, vp_power9) / priority (low = A2). Question: does a victim-driven controller
# (TGS) sacrifice the other latency tenant, while shares protect both? (S20 header:) S20: head-to-head with interference-driven baselines in the S18d setting (same tenants, same metrics):
#   tgs   : TGS / GPUColo style -- AIMD pacing of B driven by A's TTFT p90 (SGLang /metrics) vs SLO = 1.3 x A-alone
#           median TTFT (vp_balloon4 aimd, metric ttft); needs the victim's application metric and SLO
#   hami  : HAMi style -- B's GPU time statically capped at 50 % (duty 50), regardless of contention
#   shares, priority, none : our controller (vp_power9) for reference, re-run on the same node
# (S18d header:) duty-cycle actuator (as S18b) + activity-based RLS attribution (shim13 busy_us, vp_power9) instead of
# pause probes (biased under the cap: S18b/S18c). (S18b:) S18 with the duty-cycle actuator (shim10 + vp_power7; S18 per-launch sleeps blew up the 1,000-kernel
# LLM prefill). S18: three power-isolation semantics for two tenants on one GPU (MPS 50/50 SM partition in every arm).
# A = SGLang Qwen3-4B prefill-heavy service (in 3072 / out 8), light (6 req/s) and heavy (12 req/s); B = GEMM 8192^3.
# Both under shim9 (kernel and graph launches gated). vp_power6 attributes dynamic power per tenant at runtime
# (round-robin 120 ms pauses every 3 s, NVML energy) and applies: none / priority (pace only B when the GPU is
# power- or thermal-limited) / static (each tenant capped at its share, 270 W dynamic) / shares (cap only under
# contention). References at the share: A alone + static, B alone + static. (previous header:) S16c: S16b with input 3072 / context 8192 (S16b requests exceeded the 4096 context and were rejected). S16b: S16 redone with --disable-radix-cache (S16 prompts hit the prefix cache), heavier prefill (6 req/s),
# balloon4 power mode also triggers on thermal / hw-slowdown clock events. S16: power interference across an SM partition, and two controllers. A = clock-sensitive LLM service
# (prefill-dominated: in 4096 / out 8, 4 req/s; metric TTFT); B = GEMM 8192^3 (power-heavy, low bandwidth) under shim7.
# MPS 50/50 partition in every arm. Controllers (vp_balloon3): none; slo (AIMD on A's TTFT p90 vs 2x A-solo median);
# power (black-box: NVML only, inflate while power-capped or >620 W). NVML logged every 200 ms.
# (old S15 header:) channel-aware balloon. B = mix (4x triad + 1x 8192^3 GEMM per iteration) under shim7, which classifies
# kernels by name (1 = bandwidth: triad..., 2 = compute/power: gemm/nvjet...) and paces per class. balloon2 (AIMD on A's
# ITL p90 vs 10 ms, deflates when A is idle) paces: all launches (cls 0) / bandwidth class only (1) / compute class only (2).
# Base setup = S14:
# Batch tenant B runs under the vPower shim (VP_TENANT=B); vp_balloon4.py reads tenant A's ITL histogram
# (SGLang /metrics) and paces B's launches (AIMD on A's ITL p90 vs SLO 10 ms). Neither tenant is modified.
# (setup as S13:)
#   tenant A: latency-sensitive LLM service (SGLang, Qwen3-4B bf16, CUDA graphs), random in 1024 / out 256, 8 req/s
#   tenant B: batch job (vp_tenant5): gemm (compute + power heavy) or triad (bandwidth heavy), runs through A's bench
# Isolation mechanisms (A server restarted per mechanism):
#   none : both clients unrestricted
#   part : SM partition by MPS active-thread percentage (A 50%, B 50%)
#   prio : no partition, B at MPS client priority 1 (below normal)
# References: A alone; B alone (full GPU and 50%).
# NVML sampled every 200 ms during each bench (power, SM clock, temperature, clock event reasons).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/s21b_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
M=$HOME/models/Qwen3-4B
T="$VP_DIR/vp_tenant6"
PORT=$((31000 + RANDOM % 1000)); PORT2=$((PORT + 1000))
echo "== node $(hostname) $(date -Is) port $PORT"
# node health preflight: an idle GPU must not report HW slowdown (0x8) or HW power brake (0x80) clock events
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE (HW slowdown / power brake at idle), abort"; exit 3; fi
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
COMMON="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"

nvlog() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 200 > "$1" 2>&1 & echo $!; }
SH="LD_PRELOAD=$VP_DIR/vp_shim13.so VP_GGATE=1 VP_VDVFS=1 VP_SENS_DEFAULT=1.0 VP_PROBE_MS=1000000000"
P50="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"
C1="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
C2="--model-path $M --host 127.0.0.1 --port $PORT2 --mem-fraction-static 0.35 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"
rm -f /dev/shm/vp_A /dev/shm/vp_A2
env $P50 $SH VP_TENANT=A  timeout 2400 $PY -m sglang.launch_server $C1 > $OUT/srvA.log 2>&1 & S1=$!
sleep 30
env $P50 $SH VP_TENANT=A2 timeout 2400 $PY -m sglang.launch_server $C2 > $OUT/srvA2.log 2>&1 & S2=$!
for p in $PORT $PORT2; do for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$p/health > /dev/null 2>&1 && break; sleep 3; done; done
echo "== servers up $(date +%T)"
for p in $PORT $PORT2; do timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $p --dataset-name random-ids \
  --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 --tokenizer $M --disable-tqdm > /dev/null 2>&1; done
bench() {  # bench <port> <name>
  timeout 200 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $1 --dataset-name random-ids \
    --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 320 --request-rate 8 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$2.json > $OUT/$2.bench.log 2>&1
}
run() {  # run <name> <who: A|A2|both> <policy: none|tgsA|tgsA2|shares|priority>
  local name=$1 who=$2 pol=$3 cp=""
  local nv=$(nvlog $OUT/$name.nvml.csv)
  case $pol in
    tgsA)  timeout 100 $PY $VP_DIR/vp_balloon8.py --url http://127.0.0.1:$PORT/metrics  --tenant A2 --metric ttft --slo_ms $SLO_A  --mode aimd --period 1.0 --min_n 3 --log $OUT/$name.ctl.csv --secs 60 > $OUT/$name.ctl.log 2>&1 & cp=$! ;;
    tgsA2) timeout 100 $PY $VP_DIR/vp_balloon8.py --url http://127.0.0.1:$PORT2/metrics --tenant A  --metric ttft --slo_ms $SLO_A2 --mode aimd --period 1.0 --min_n 3 --log $OUT/$name.ctl.csv --secs 60 > $OUT/$name.ctl.log 2>&1 & cp=$! ;;
    *)     timeout 100 $PY $VP_DIR/vp_power10.py --tenants A,A2 --policy $pol --target_w 650 --low A2 --log $OUT/$name.ctl.csv --secs 60 > $OUT/$name.ctl.log 2>&1 & cp=$! ;;
  esac
  sleep 2
  case $who in
    A)    bench $PORT  ${name}_A ;;
    A2)   bench $PORT2 ${name}_A2 ;;
    both) bench $PORT ${name}_A & b1=$!; bench $PORT2 ${name}_A2; wait $b1 ;;
  esac
  kill $cp 2>/dev/null; wait $cp 2>/dev/null; kill $nv 2>/dev/null
  echo "-- $name ($who, $pol)"
  for t in A A2; do [ -f $OUT/${name}_$t.bench.log ] && echo "   $t: $(grep -E 'Median E2E|Median TTFT|P99 TTFT' $OUT/${name}_$t.bench.log | awk '{printf "%s=%s  ", $1" "$2, $NF}')"; done
  awk -F', ' '{gsub(/ W/,"",$2); gsub(/ MHz/,"",$3); p+=$2; c+=$3; k++; if($5!="0x0000000000000000"&&$5!="0x0000000000000001") t++} END{if(k) printf "   GPU %.0f W, %.0f MHz, limited %.0f%%\n", p/k, c/k, 100*t/k}' $OUT/$name.nvml.csv
  sleep 3
}
run aloneA  A  none
run aloneA2 A2 none
SLO_A=$(awk '/Median TTFT/{printf "%.0f", 1.3*$NF}' $OUT/aloneA_A.bench.log); SLO_A=${SLO_A:-200}
SLO_A2=$(awk '/Median TTFT/{printf "%.0f", 1.3*$NF}' $OUT/aloneA2_A2.bench.log); SLO_A2=${SLO_A2:-200}
echo "   SLO_A=$SLO_A ms  SLO_A2=$SLO_A2 ms"
run both_none     both none
run both_tgsA     both tgsA
run both_tgsA2    both tgsA2
run both_shares   both shares
run both_priority both priority
run both_none2    both none
kill $S1 $S2 2>/dev/null; sleep 5; kill -9 $S1 $S2 2>/dev/null
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
