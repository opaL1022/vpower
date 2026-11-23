#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=25a-hgpn[005-012],25a-hgpn[036-039]
#SBATCH --time=00:29:00
# vPower S20: head-to-head with interference-driven baselines in the S18d setting (same tenants, same metrics):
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
OUT="$VP_DIR/s20_$SLURM_JOB_ID"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
M=$HOME/models/Qwen3-4B
T="$VP_DIR/vp_tenant6"
PORT=$((31000 + RANDOM % 2000))
echo "== node $(hostname) $(date -Is) port $PORT"
# node health preflight: an idle GPU must not report HW slowdown (0x8) or HW power brake (0x80) clock events
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== idle clock event reasons: $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "== UNHEALTHY NODE (HW slowdown / power brake at idle), abort"; exit 3; fi
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
COMMON="--model-path $M --host 127.0.0.1 --port $PORT --mem-fraction-static 0.45 --context-length 8192 --max-running-requests 128 --enable-metrics --disable-radix-cache"

nvlog() { nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 200 > "$1" 2>&1 & echo $!; }
SH="LD_PRELOAD=$VP_DIR/vp_shim13.so VP_GGATE=1 VP_VDVFS=1 VP_PROBE_MS=1000000000"
start_server() {
  local name=$1 envp=$2
  rm -f /dev/shm/vp_A
  env $envp $SH VP_TENANT=A timeout 1500 $PY -m sglang.launch_server $COMMON > $OUT/$name.server.log 2>&1 &
  SP=$!; local ok=0
  for i in $(seq 1 150); do
    curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $SP 2>/dev/null || break; sleep 3
  done
  echo "== server $name healthy=$ok after ~$((i*3)) s"
  timeout 120 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
    --random-input-len 1024 --random-output-len 8 --random-range-ratio 1.0 --num-prompts 32 --request-rate 8 \
    --tokenizer $M --disable-tqdm > /dev/null 2>&1
}
stop_server() { kill $SP 2>/dev/null; sleep 5; kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3; }
# run <name> <A rate or none> <B: gemm|none> <policy> <tenants>
run() {
  local name=$1 rate=$2 bk=$3 pol=$4 ten=$5 bp="" cp=""
  local nv=$(nvlog $OUT/$name.nvml.csv)
  if [ "$bk" != none ]; then
    rm -f /dev/shm/vp_B
    env CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 $SH VP_TENANT=B timeout 120 "$T" --groups=native --kind=$bk --secs=55 --tag=B > $OUT/$name.B.out 2>&1 &
    bp=$!; sleep 1
  fi
  case $pol in
    tgs)  timeout 100 $PY $VP_DIR/vp_balloon4.py --url http://127.0.0.1:$PORT/metrics --tenant B --metric ttft \
            --slo_ms $SLO_TTFT --mode aimd --log $OUT/$name.power.csv --secs 70 > $OUT/$name.power.log 2>&1 & ;;
    hami) $PY - <<'PY' &
import ctypes, mmap, os, time
p = "/dev/shm/vp_B"
t0 = time.time()
while not (os.path.exists(p) and os.path.getsize(p) >= 19072) and time.time() - t0 < 60:
    time.sleep(0.05)
mm = mmap.mmap(os.open(p, os.O_RDWR), 19072)
ctypes.c_uint32.from_buffer(mm, 19052).value = 10000   # duty_period_us
ctypes.c_uint32.from_buffer(mm, 19048).value = 50      # duty_pct
time.sleep(70)
ctypes.c_uint32.from_buffer(mm, 19048).value = 0
PY
          ;;
    *)    timeout 100 $PY $VP_DIR/vp_power9.py --tenants $ten --policy $pol --shares A=270,B=270 --target_w 650 --low B \
            --log $OUT/$name.power.csv --secs 70 > $OUT/$name.power.log 2>&1 & ;;
  esac
  cp=$!; sleep 2
  if [ "$rate" != none ]; then
    timeout 200 $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name random-ids \
      --random-input-len 3072 --random-output-len 8 --random-range-ratio 1.0 --num-prompts $((rate*40)) --request-rate $rate \
      --tokenizer $M --disable-tqdm --output-file $OUT/$name.json > $OUT/$name.bench.log 2>&1
  else
    sleep 45
  fi
  [ -n "$bp" ] && wait $bp
  kill $cp 2>/dev/null; wait $cp 2>/dev/null; kill $nv 2>/dev/null
  echo "-- $name (A=$rate B=$bk policy=$pol)  rejected=$(grep -c 'longer than the model' $OUT/*.server.log 2>/dev/null | awk -F: '{s+=$NF} END{print s+0}')"
  [ "$rate" != none ] && grep -E "Median E2E|P99 E2E|Median TTFT" $OUT/$name.bench.log | sed 's/^/   /'
  [ -n "$bp" ] && grep -h "^TENANT" $OUT/$name.B.out | sed 's/^/   /'
  python3 - $OUT/$name.power.csv <<'PY' 2>/dev/null
import csv, sys
r = [x for x in csv.DictReader(open(sys.argv[1])) if x["phase"] == "ctl"]
if r:
    cols = [k for k in r[0] if k.startswith(("dyn_", "duty_"))]
    print("   power mean=%.0f W  " % (sum(float(x["P"]) for x in r) / len(r)) + "  ".join("%s=%.0f" % (k, sum(float(x[k]) for x in r) / len(r)) for k in cols))
PY
  head -2 $OUT/$name.power.csv 2>/dev/null | tail -1 | sed 's/^/   init: /'
  awk -F', ' '{gsub(/ MHz/,"",$3); c+=$3; k++; if($5!="0x0000000000000000"&&$5!="0x0000000000000001") t++} END{if(k) printf "   MHz=%.0f limited=%.0f%%\n", c/k, 100*t/k}' $OUT/$name.nvml.csv
}
P50="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"
start_server part "$P50"
for L in 6 12; do
  run A${L}_alone        $L none none   A
  SLO_TTFT=$(awk '/Median TTFT/{printf "%.0f", 1.3*$NF}' $OUT/A${L}_alone.bench.log); SLO_TTFT=${SLO_TTFT:-200}
  echo "   TGS SLO (TTFT p90) = $SLO_TTFT ms"
  run A${L}_mix_none     $L gemm none     A,B
  run A${L}_mix_tgs      $L gemm tgs      A,B
  run A${L}_mix_hami     $L gemm hami     A,B
  run A${L}_mix_shares   $L gemm shares   A,B
  run A${L}_mix_priority $L gemm priority A,B
done
run B_alone_static none gemm static B
stop_server
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
