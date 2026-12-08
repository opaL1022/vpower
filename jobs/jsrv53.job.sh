#!/bin/bash
# jsrv53 = jsrv52 + 4-GPU comparison arms (pd/MULTIGPU_4GPU_COMPARE.md; same-GPU PD vs cross-GPU disagg vs colocate), 0-SU dry-run mode.
#   x2<base>   two TP2 instances of <base> (GPUs = first / second half of CUDA_VISIBLE_DEVICES, server CPUs split in half) behind
#              sglang_router (--worker-urls, $ROUTER_FLAGS) on $PORT; instance k on PORT+1+k. Per-instance files: every
#              "$OUT/$arm" prefix in the arm's env becomes "$OUT/$arm.i<k>" (VP_TP2_LOG, ctl/adapt/bwa logs ...),
#              server logs $arm.i<k>.server.log, router log $arm.router.log ($arm.server.log is never written for x2 / xpd arms,
#              so no scorer can mistake the router log for a server log).
#   xpd<_p256> cross-GPU SGLang PD disaggregation 1P(TP) + 1D(TP): both processes see ALL listed GPUs (UCX cuda_ipc needs the peer
#              GPU visible), prefill --base-gpu-id 0 / decode --base-gpu-id $TP; nixl (UCX) KV transfer, UCX_PROTO_INFO=y
#              (XPD_UCX_TLS=<list> sets UCX_TLS); prefill --chunked-prefill-size ${XPD_CHUNK:-16384}; decode
#              --max-running-requests ${XPD_DMAXRUN:-2*MAXRUN} --cuda-graph-max-bs (same); memory 0.80 / 0.80 (XPD_MEM_P / XPD_MEM_D).
#              Logs $arm.prefill.log, $arm.decode.log, $arm.router.log. Router: --pd-disaggregation + $ROUTER_FLAGS.
#   ROUTER_FLAGS default "--policy round_robin --disable-retries --disable-circuit-breaker" (identical for every router arm).
#   NOHOOK=1   no PYTHONPATH hook for any arm (symmetric fallback if the hook misbehaves under disagg; not valid for PD arms).
#   WL=b1k     in 512 / out 1024 (b prompt pool); WL=ph = phase-shift trace: warm + solo from $PH_DIR/ph_solo.json, then one
#              ordered trace $PH_DIR/ph_trace.json with per-segment Poisson rates ($PH_DIR/ph_sched.json, clienthook
#              VP_RATE_SCHEDULE + VP_NO_SHUFFLE, src/clienthook53 staged as $VP_DIR/clienthook53); output lengths from the trace (no --sharegpt-output-len). CTXLEN 9216.
#   POOLPFX=x3_pool2  prompt-pool family for TEXTPOOL (default x3_pool; x3_pool2_{a,c}_k* = 2000 / 1200 prompts per slice).
#   clicpu.txt /proc/stat lines of the 2 client CPUs every 1 s ("t <epoch>" then cpuN lines; busy share = 1 - idle+iowait delta)
#   gpu.csv    now index,timestamp,utilization.gpu,... for every listed GPU every ${GPU_LMS:-200} ms; $OUT/phases.tsv = name, start /
#              end epoch of every bench phase (per-phase / per-GPU-pair telemetry and per-rate instance balance in mg_cmp4.py).
#   DRYRUN=1   no GPU work, no server: prints each arm's effective env, server / router / bench command lines and checks that
#              every referenced file exists (lines "DRY MISSING ..."); runs on a login node.
# jsrv52 (P2 section 50) + arm suffix _dcap: VP_TP2_D_CA_MAXBLK=auto NCCL_MAX_CTAS=${DCAP_CTAS:-24} (D custom all-reduce grid <= SMs - NCCL
#   CTA bound; pyhook47 tp2_route). Write it between _pn and _cg1: <base>_pn_dcap_cg1 (stripped after _cg1, before _pn).
# jsrv52 =jsrv51 + knob _kd<W> (BWA on TP2, src/pyhook47, P2 section 45): like _kc<W> but no SM axis (8 rungs Y1..pm40), no side check;
#   controller on rank 0 only, rung agreed in the single gloo consensus. Needs HOOK=pyhook47. _kdF<rung> (or BWA_FIXED=<rung>) pins a rung (controller M2b still logs).
#   P2 section 47: _kd also builds $OUT/vp_pace47.so (pyhook47) and sets VP_BWA_MARK=${BWA_MARK:-own} (own = per-layer sleep from this
#   rank's own GPU time, all-reduces excluded; BWA_MARK=old = the 989646 behaviour, negative control).
# jsrv51 = jsrv50 + two-digit repeat suffix _s<kk> (P2 section 40: n=14 production confirmation).
# jsrv50 = jsrv49 + arm suffix _cg1 (NCCL_CGA_CLUSTER_SIZE=1: NCCL kernels launched without thread-block clusters, primary fix for the PRIO TP2 deadlock, P2 section 38; NCCL_DEBUG=INFO SUBSYS=ENV,INIT so the env pick-up is logged).
# jsrv49 = jsrv48 + arm suffix _gx (VP_PRIO_GCTX=1: PRIO streams in two whole-GPU green contexts, fix (h), P2 section 32; lib $VP_DIR/vp_pq_h.so).
# jsrv48 = jsrv47 + arm suffixes _poff / _ppool (VP_TP2_PROBE_MODE=off|pool) and _s<k> (repeat k); P2 section 29.
# jsrv47 = jsrv46 + arm suffixes _pn (VP_TP2_P_NCCL=1) and _fuse (per-arm SRV_XARGS off; P2 gate 4 mixed+fusion reference arm).
# jsrv46 = jsrv45 for tensor parallelism (12-06 multi-GPU P2, pd/MULTIGPU_P2_DESIGN.md): CUDA_VISIBLE_DEVICES may list several GPUs;
#   TP=<n> (default 2) -> --tp-size n for every arm; arm suffix _t1 = this arm at TP 1 on the first listed GPU (report-only reference);
#   every arm gets VP_TP2_LOG=$OUT/<arm> (pyhook46 step log / probe / agreement-cost / rank-check files); health checks every listed GPU.
# jsrv45 = jsrv44 + BWA_SLO_REF: controller SLO from the reference (mixed) solo per input length, the scorer's v1 SLO (g3/slo_ref.py).
# jsrv44 = jsrv43 + knob _kc (G3 v2, src/pyhook44; pd/MEASURE.md "G3 權重 (A) 修正", "G3 反方向階"; DRAFT 12-05, not run):
#   _kcD / _kcA2  VP_BWA=1, SM axis, reverse rungs Y1/Y2/Y4 (VP_BWA_REVERSE=1), ES9 + directional gate, T_v with yield gaps,
#                 weights D (attainment sensitivity) / A2 (fixed (A)); SLOs: BWA_SLO_TPOT / BWA_SLO_TTFT (ms) of the pack line until
#                 the arm's solo phase is done, then 7.5 x its solo medians ($OUT/<arm>.slo.json). _kdF<rung> (or BWA_FIXED=<rung>) pins a rung (controller M2b still logs).
#                 Controller / side modules + bwa_ctrl6 are read from $VP_DIR/pyhook44 (stage them there); use HOOK=pyhook44.
# jsrv43 = jsrv42 + knob _kb (BWA controller in serving, src/pyhook43; pd/BWA_PLAN.md 7a, MEASURE "G3 serving smoke"):
# 12-05: _kb* arms default to the self-filling reference table (VP_BWA_TREF_MODE=fill, BWA_TREF_MODE=static to reproduce 972150/972208); table snapshots -> $OUT/<arm>.tref.jsonl.
#   _kb          VP_BWA=1, SM axis on (part / pm@40 prefill graphs captured on side-placed green contexts), lead k 4, calib off
#   _kbF<rung>   same with the rung pinned (part | pmoe | pm85 | pm70 | pm55 | pm40 | p40 = pm@40)
#   builds vp_pace.so + yld_side_k.so into $OUT when an arm has _kb; the controller / side modules are read from $VP_DIR/pyhook43.
#   Use with HOOK=pyhook43 (pyhook43 without VP_BWA = pyhook41 unchanged, exec of its source).
# jsrv42 = jsrv41 + knob _ks (VP_PF_SLACK=1, pyhook42 SLO-slack yield) and the last yield-count lines of the server log in the .out.
# jsrv40 = jsrv39 with collision-free server ports (job id + GPU slot, checked free).
# jsrv39 = jsrv38 + VP_PD_ADAPT_LOG=$OUT/<arm>.adapt.csv for pyhook40 (_kX3).
# jsrv38 = jsrv37 with _kX<n> -> VP_PD_ADAPT=n (pyhook39: n=2 chunk by default, whole batches while the prefill queue is long).
# jsrv37 = jsrv36 + knob _kX (VP_PD_ADAPT=1 VP_PD_PIPE=1, pyhook38: adaptive chunking + middle chunks skip the merge).
# jsrv36 = jsrv35 + knob _kI (VP_PD_FENCE=4, pyhook37: prefill waits only for the allocator-update event; use with _kL).
# jsrv35 = jsrv34 + knobs _kV<N> (VP_PD_CHUNK=N, pyhook36 chunked prefill in the PD worker) and _kO (VP_PD_SJF=1 short-first with aging).
# jsrv34 = jsrv33 + knob _kJ (VP_PD_FENCE=3: prefill waits only for the schedule stream; use with _kL).
# jsrv33 = jsrv32 + knob _kL (VP_PD_DEFER=1, pyhook35 deferred free; use instead of _kH).
# jsrv32 = jsrv31 + router --prometheus-port PORT+4 (two routers on one node collided on the default metrics port, job
#   858105/858106) and MPS clients use CUDA_VISIBLE_DEVICES=0 (ordinal relative to the GPU the MPS daemon was started on;
#   with the pack ordinal 1..3 the clients saw no GPU).
# jsrv31 = jsrv30 with the native-PD memory split fixed (0.28 / 0.88) and VP_DG_SMS_TABLE=0 for MPS arms.
# jsrv30 = jsrv29 + native SGLang PD arms on ONE GPU: npd (prefill + decode servers, KV over nixl, sglang_router
#   --pd-disaggregation in front; no MPS = time slicing) and npdmps<P> (user MPS daemon, prefill process
#   CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=<P>, decode 100-<P>). Each process holds its own copy of the weights:
#   --mem-fraction-static NPD_MEM_P (0.28) / NPD_MEM_D (0.88). SGLang sizes the KV pool as frac x (free memory at
#   start-up) - weights, and the decode server starts second (sees the prefill process), so 0.28 / 0.88 gives the prefill
#   ~10 GB KV and the decode ~55 GB (colocate: 82 GB); with 0.38 / 0.42 (smoke 857919) the decode got only 58k tokens and
#   decode KV pool is much smaller than colocate's (logged: "max_total_num_tokens" of each server).
# jsrv29 = jsrv28 + LRATES/LNREQ (low-rate grid with its own request count, run before RATES).
# jsrv29 knobs: _kH (VP_PD_FENCE=2, fresh decode-stream event + schedule stream), _kK (SGLANG_FORCE_COARSE_WAR_BARRIER=1), _kU (lightweight CUDA coredump on GPU exception -> $OUT/<arm>.core_<pid>.nvcudmp)
# jsrv28 = jsrv27 + knobs _kR (VP_PD_FENCE=1, pyhook34: prefill stream waits for the last decode launch) and _kC (VP_PD_REUSECHK=1, count req-pool row reuse vs the in-flight decode step)
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn[101-177]
#SBATCH --time=00:29:00
#SBATCH --no-requeue
# jsrv (round J; my copy of x3srv): adds pdspread40 (decode 40 | prefill 92, pyhook11 layout spread40) and runs every
# arm with pyhook11 (= pyhook10 + the spread40 layout). X3 smoke: decode attention v3 (pyhook10, VP_DEC_ATTN=v3) in serving. Derived from a0srv8.job.sh. Arm suffix _v3 turns
# the hook on; every arm (on or off) runs with PYTHONPATH=pyhook10 (a superset of pyhook8, inert unless enabled), so the
# only difference between X and X_v3 is VP_DEC_ATTN. Step 0 is the kernel gate (x3_decattn_test.py).
# env: ARMS="chunk2048 chunk4096 ..."  WL=a|b  RATES="4 8 12"  NREQ=1000  NSOLO=64  MODEL=30b|8b  TAG=...
#   arms: chunk<N> | mixed<N> | mixfix<N> (mixed + FA3 num_splits=1 patch for mixed batches) | pdprio
# Radix cache disabled for every arm (random-ids prompts would otherwise hit across rate points); each rate point uses
# its own seed (1000+i, identical across arms), solo uses seed 7, warmup seed 3.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
TAG="${TAG:-x3srv}"; KEEPTEXT=${KEEPTEXT:-1}
OUT="$VP_DIR/${TAG}_${SLURM_JOB_ID}${SUBID:-}"; mkdir -p "$OUT" "$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export DG_JIT_CACHE_DIR="$VP_DIR/dgcache"
# MAXRUN=<n>: --max-running-requests (default 128)
# MOECFG=<dir>: use locally tuned fused_moe configs (<dir>/configs/triton_<ver>/..., up + _down) for every arm
[ -n "$MOECFG" ] && export SGLANG_MOE_CONFIG_DIR=$MOECFG
case "${MODEL:-30b}" in
  8b) M=/work/$USER/models/Qwen3-8B-FP8 ;;
  *)  M=/work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8 ;;
esac
case "${WL:-a}" in
  a) IN=2048; OL=256 ;;
  b) IN=512; OL=512 ;;
  c) IN=8192; OL=256; CTXLEN=${CTXLEN:-9216} ;;
  d) IN=512; OL=32 ;;   # short-output smoke / repro workload
  e) IN=256; OL=1024 ;;
  m) IN=2048; OL=256; CTXLEN=${CTXLEN:-9216} ;;
  b1k) IN=512; OL=1024; POOLWL=${POOLWL:-b} ;;   # jsrv53: decode-heavy calibration shape for the phase-shift trace (b prompts)
  ph) IN=512; OL=128; CTXLEN=${CTXLEN:-9216}; PH_DIR=${PH_DIR:?WL=ph needs PH_DIR} ;;   # jsrv53: phase-shift trace (IN/OL nominal)   # (d) long/short mix (TEXTPOOL x3_pool_m: 80% 512 + 20% 8192 tokens, real text)   # decode-heavy (power ledger): one wave of CONC requests, then ~1000 pure decode steps
esac
# jsrv40: port from the job id and the GPU slot (unique per job and slot; random ports collided across two jobs on one
# node in 869840/869841), then move up until PORT..PORT+4 are free (native PD uses PORT+1..+4)
# jsrv41: (1) base below the ephemeral range (32768-60999 on nano4; 40340 looked busy in 883017, probably an outbound
#   socket) ; (2) a miss steps +20000 (keeps the slot offset and the job residue, so it can never land on another arm's
#   or neighbouring job's base) ; (3) the port is RESERVED with an atomic mkdir lock in node-local /tmp/$USER, not just
#   checked (883017: g0 walked onto g1's base, both checks passed because neither server had bound yet) ; (4) every
#   skip is logged with its reason ; (5) after /health, the arm's own server must be alive and free of Errno 98 before
#   any bench traffic is sent (883017 g1's benches went to g0's server)
PLD=/tmp/${USER:-u}/vp_ports; ( umask 077; mkdir -p $PLD )
G0=${CUDA_VISIBLE_DEVICES:-0}; G0=${G0%%,*}   # jsrv46: first listed GPU (port slot, TP-1 arms)
PORT=$((10000 + (${SLURM_JOB_ID:-$RANDOM} % 1000) * 20 + G0 * 5))
PLOCK=""
for _try in 1 2; do   # base, then base+20000 (both < 65536)
  if ! mkdir $PLD/$PORT 2>/dev/null; then echo "   port $PORT skipped: lock $PLD/$PORT held"; PORT=$((PORT + 20000)); continue; fi
  why=$(python3 -c "
import socket,sys
p=int(sys.argv[1])
for q in range(p, p+5):
    s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try: s.bind(('127.0.0.1', q))
    except OSError as e: print(q, e); sys.exit(1)
    finally: s.close()
" $PORT 2>&1) && { PLOCK=$PLD/$PORT; break; }
  echo "   port $PORT skipped: $why"; rmdir $PLD/$PORT; PORT=$((PORT + 20000))
done
[ -n "$PLOCK" ] || { echo "FATAL: no free port for this arm"; exit 5; }
trap 'rmdir $PLOCK 2>/dev/null' EXIT
echo "== node $(hostname) $(date -Is) port $PORT model $M wl=$WL in=$IN out=$OL arms=$ARMS rates=$RATES nreq=${NREQ:-1000} moecfg=${MOECFG:-default}"
DRY=${DRYRUN:-0}
if [ "$DRY" = 1 ]; then
  echo "== DRYRUN: skipping builds, GPU health checks, decode-attention gate and the gpu.csv logger"
else
case "$ARMS" in *_auto*)
  echo "== build + gate x3_v6.so $(date +%T)"
  ( cd $VP_DIR/pd && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -lcuda -o $OUT/x3_v6.so > $OUT/v6_build.log 2>&1 ) || { echo "v6 build failed"; exit 4; }
  VP_V6_LIB=$OUT/x3_v6.so PYTHONPATH=$VP_DIR/pd timeout 300 $PY $VP_DIR/pd/x3_v6_test.py > $OUT/v6_test.log 2>&1 || { echo "v6 gate failed"; tail -4 $OUT/v6_test.log; exit 4; }
  tail -1 $OUT/v6_test.log | sed 's/^/   /' ;;
esac
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
for RS in $(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=clocks_event_reasons.active --format=csv,noheader); do   # jsrv46: every listed GPU
  if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
done
REF=$(awk -F, -v n="$(hostname)" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1); [ -z "$REF" ] && REF=1.394
timeout 200 $PY $VP_DIR/pd/health2.py 2>/dev/null > $OUT/health2.csv
while IFS= read -r H; do
  GM=$(echo "$H" | cut -d, -f5); CK=$(echo "$H" | cut -d, -f6)
  echo "== health2: $H  (idx,reasons,temp,power,gemm_ms,load_mhz,load_reasons)  ref_ms $REF"
  [ "$(awk -v g="$GM" -v r="$REF" 'BEGIN{print (g!="" && g<=r*1.05)?1:0}')" = 1 ] || { echo "HEALTH FAIL: GEMM $GM vs $REF"; exit 3; }
done < $OUT/health2.csv
[ -s $OUT/health2.csv ] || { echo "HEALTH FAIL: health2 printed nothing"; exit 3; }
# record-only: a 60 s bf16 GEMM burn power-caps every node at ~1,440-1,470 MHz (0x4), so the 1,850 MHz rule cannot be
# applied to this load (same decision as pack5.job.sh); set MIN_LOAD_MHZ to enforce a threshold.
[ "${CK:-0}" -ge "${MIN_LOAD_MHZ:-0}" ] || { echo "HEALTH FAIL: 60 s load clock ${CK} MHz < ${MIN_LOAD_MHZ}"; exit 3; }
echo "   60 s load clock ${CK} MHz (record only)"
echo "== decode-attention gate $(date +%T)"
PYTHONPATH=$VP_DIR/pyhook10 timeout 300 $PY $VP_DIR/pd/x3_decattn_test.py > $OUT/decattn_test.log 2>&1; GRC=$?
sed 's/^/   /' $OUT/decattn_test.log | tail -6; [ $GRC = 0 ] || { echo "gate failed -> exit 4"; exit 4; }
# jsrv53: index + utilization.gpu (P pair vs D pair in the xpd arm), 200 ms default
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=index,timestamp,utilization.gpu,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active,utilization.memory,clocks.mem --format=csv -lms ${GPU_LMS:-200} > $OUT/gpu.csv 2>&1 &
SMI=$!
fi
# CPU pinning (same for every arm): the client gets the last CLI_N (default 2) CPUs of the NUMA node holding most of the job's
# CPUs, the servers get the rest. jsrv53: RTR_N > 0 splits the client into router CPUs (first RTR_N; RCLI) and bench_serving CPUs
# (rest; BCLI) -- J2 990764: router + bench on 2 shared CPUs hit 100% with 1024-token streams (26-64 req/s).
read SRV CLI RCLI BCLI < <(taskset -cp $$ | sed 's/.*: //' | CLI_N=${CLI_N:-2} RTR_N=${RTR_N:-0} $PY -c "
import sys, os, glob
s=[]
for p in sys.stdin.read().strip().split(','):
    a,_,b=p.partition('-'); s+=list(range(int(a),int(b or a)+1))
def node(c):
    g=glob.glob(f'/sys/devices/system/cpu/cpu{c}/node*'); return g[0].rsplit('node',1)[1] if g else '0'
n=int(os.environ['CLI_N']); r=int(os.environ['RTR_N'])
by={}
for c in s: by.setdefault(node(c),[]).append(c)
big=max(by, key=lambda k: len(by[k])); cli=by[big][-n:]
srv=[c for c in s if c not in cli]
# jsrv53 9.5: two instances need node-pure halves. Option 2: h CPUs per instance, one node each (h = min(half, both nodes));
# option 1: both instances + the client on the biggest node. Take the larger h (>= 4); every CPU not given to an instance goes
# to the client (router first RTR_N, bench the rest). DRY 0-11,56-67 with CLI_N 7 had left node 0 with 3 server CPUs = straddle.
if len(by) == 2:
    a, b = sorted(by, key=lambda k: -len(by[k])); S = len(s) - n
    h2 = min(S // 2, len(by[a]), len(by[b])); h1 = (len(by[a]) - n) // 2
    if max(h1, h2) >= 4:
        srv = by[a][:2 * h1] if h1 >= h2 else by[a][:h2] + by[b][:h2]
        cli = [c for c in s if c not in srv]
rc, bc = (cli[:r], cli[r:]) if 0 < r < len(cli) else (cli, cli)
f=lambda v: ','.join(map(str,v))
print(f(srv), f(cli), f(rc), f(bc))")
if [ "$DRY" != 1 ]; then   # jsrv53: client-CPU load: /proc/stat lines of the client CPUs, and per process (router / bench) utime+stime, 1 s
  ( pat="^cpu(${CLI//,/|}) "; while :; do echo "t $(date +%s.%N)"; grep -E "$pat" /proc/stat
      for q in $(pgrep -u $USER -f "sglang::router|sglang_router.launch_router|sglang.bench_serving"); do   # the router renames itself sglang::router
        case "$(cat /proc/$q/comm 2>/dev/null)" in timeout|taskset|env|bash) continue;; esac
        k=router; tr '\0' ' ' < /proc/$q/cmdline 2>/dev/null | grep -q bench_serving && k=bench
        echo "p $k $q $(cut -d' ' -f14,15 /proc/$q/stat 2>/dev/null) $(ls /proc/$q/task 2>/dev/null | wc -l)"; done
      sleep 1; done ) > $OUT/clicpu.txt 2>&1 &
  CCPU=$!
fi
echo "   cpus: server $SRV | client $CLI (router $RCLI, bench $BCLI) ; triton $($PY -c 'import triton; print(triton.__version__)' 2>/dev/null)"
printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > $OUT/pdmux.yaml
printf 'sm_group_num: 3\nmanual_divisions:\n  - [92, 40, 0]\n' > $OUT/pdmux40.yaml
printf 'sm_group_num: 6\nmanual_divisions:\n  - [108, 24, 0]\n  - [92, 40, 0]\n  - [68, 64, 0]\n  - [44, 88, 0]\n' > $OUT/pdmuxdyn.yaml
# MuxWise slo_config sharegpt.yml splits (prefill SM, decode SM, decode_bs threshold), thresholds rescaled from
# MuxWise's saturation point decode_bs_divisor=36 to our --max-running-requests 128 (x128/36; the first stays 1)
if [ "${MAXRUN:-128}" = 256 ]; then MWT="36 71 107 142 178"; else MWT="18 36 53 71 89"; fi; set -- $MWT
printf "sm_group_num: 8\nmanual_divisions:\n  - [112, 20, 1]\n  - [104, 28, $1]\n  - [96, 36, $2]\n  - [80, 52, $3]\n  - [64, 68, $4]\n  - [56, 76, $5]\nsplit_forward_token_budget: 65536\ndecode_bs_divisor: 36\n" > $OUT/muxwise.yaml
BASE="--model-path $M --tp-size ${TP:-2} --host 127.0.0.1 --port $PORT --mem-fraction-static 0.80 --context-length ${CTXLEN:-4096} --max-running-requests ${MAXRUN:-128} --disable-radix-cache"
bench_txt() {  # bench_txt <name> <seed> <nprompts> <rate>: real-text prompts (x3_textset.json, ShareGPT format), output 256
  timeout ${BTO:-900} taskset -c $BCLI $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --dataset-name sharegpt \
    --dataset-path $VP_DIR/x3/x3_textset.json --sharegpt-output-len $OL --num-prompts $3 --request-rate $4 --seed $2 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$1.json --output-details > $OUT/$1.bench.log 2>&1
  echo "   $1 rc=$? $(date +%T) $(grep -E "Output token throughput|Median TTFT|Median TPOT|P99 ITL" $OUT/$1.bench.log | awk -F: '{gsub(/ /,"",$2); printf "%s=%s ", $1, $2}')"
}
nswin() {  # nswin <phase name>: if NSYS=1 and the phase is in NSYS_PHASES, capture an nsys window (kernels + 10 kHz GPU
  # metrics, gh100-ct set) of NSYS_WIN s starting NSYS_DELAY s after the phase starts; runs in the background
  [ "${NSYS:-0}" = 1 ] || return 0
  case " ${NSYS_PHASES:-} " in *" ${1##*.} "*) ;; *) return 0;; esac
  ( sleep ${NSYS_DELAY:-15}
    nsys start --session=$NSS -o $OUT/$1 --gpu-metrics-devices=cuda-visible --gpu-metrics-set=gh100-ct --gpu-metrics-frequency=10000 > $OUT/$1.nsys.log 2>&1 \
      || nsys start --session=$NSS -o $OUT/$1 >> $OUT/$1.nsys.log 2>&1
    sleep ${NSYS_WIN:-8}; nsys stop --session=$NSS >> $OUT/$1.nsys.log 2>&1 ) &
}
spywin() {  # spywin <phase name>: if PYSPY=1 and the phase is in PYSPY_PHASES, record the scheduler process with py-spy
  # (raw collapsed stacks, per thread): A = all threads incl. idle, with native frames (who waits on the GIL, take_gil),
  # B = only the thread holding the GIL at each sample (--gil). Each PYSPY_SECS s, A then B, starting PYSPY_DELAY s in.
  [ "${PYSPY:-0}" = 1 ] || return 0
  case " ${PYSPY_PHASES:-} " in *" ${1##*.} "*) ;; *) return 0;; esac
  ( sleep ${PYSPY_DELAY:-12}
    pid=$(pgrep -u $USER -f "sglang::scheduler" | head -1)
    [ -n "$pid" ] || { echo "no scheduler pid" > $OUT/$1.spy.log; exit 0; }
    SPY=$(dirname $PY)/py-spy
    timeout $(( ${PYSPY_SECS:-12} + 20 )) $SPY record -p $pid -r ${PYSPY_RATE:-200} -d ${PYSPY_SECS:-12} --threads --idle --native --nonblocking -f raw -o $OUT/$1.spyA.txt > $OUT/$1.spy.log 2>&1
    timeout $(( ${PYSPY_SECS:-12} + 20 )) $SPY record -p $pid -r ${PYSPY_RATE:-200} -d ${PYSPY_SECS:-12} --threads --gil --nonblocking -f raw -o $OUT/$1.spyB.txt >> $OUT/$1.spy.log 2>&1 ) &
}
bench_e() {  # bench_e <name> <seed> <conc>: decode-heavy reference (in 256 / out 1024) at fixed concurrency
  local IN=256 OL=1024; bench $1 $2 $3 inf $3
}
case "$DRY$ARMS" in 0*_kb*|0*_kc*|0*_kd*)   # jsrv53: no builds in DRYRUN
  echo "== build vp_pace.so + yld_side_k.so (pyhook43) $(date +%T)"
  ( cd $VP_DIR/pyhook43 && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC vp_pace.cu -o $OUT/vp_pace.so && \
    nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_side_k.cu -o $OUT/yld_side_k.so ) > $OUT/bwa_build.log 2>&1 || { echo "bwa build failed"; tail -10 $OUT/bwa_build.log; exit 4; }
  md5sum $VP_DIR/pyhook43/*.py $VP_DIR/pyhook43/*.cu | sed "s#$HOME#~#g; s/^/   /"
  case "$ARMS" in *_kc*|*_kd*) md5sum $VP_DIR/pyhook44/*.py | sed "s#$HOME#~#g; s/^/   /";; esac
  case "$ARMS" in *_kd*)   # P2 section 47: own layer mark (W stop / start around prefill all-reduces); includes ../pyhook43/vp_pace.cu
    echo "== build vp_pace47.so (pyhook47) $(date +%T)"
    ( cd $VP_DIR/pyhook47 && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC vp_pace47.cu -o $OUT/vp_pace47.so ) \
      >> $OUT/bwa_build.log 2>&1 || { echo "bwa build (vp_pace47) failed"; tail -10 $OUT/bwa_build.log; exit 4; }
    md5sum $VP_DIR/pyhook47/*.py $VP_DIR/pyhook47/*.cu | sed "s#$HOME#~#g; s/^/   /";;
  esac
esac
dsize() {  # dsize <json>: number of entries (DRYRUN check: bench_serving silently sends fewer prompts than asked when the file is short)
  $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0
}
bench() {  # bench <name> <seed> <nprompts> <rate|inf> [max-concurrency]
  local mc=""; [ -n "$5" ] && mc="--max-concurrency $5"
  nswin $1
  spywin $1
  local ds="--dataset-name random-ids --random-input-len $IN --random-output-len $OL --random-range-ratio 1.0"
  if [ "${TEXTPOOL:-0}" = 1 ]; then   # non-overlapping prompt slice per phase of this server run (k = 0, 1, ...)
    ds="--dataset-name sharegpt --dataset-path $VP_DIR/x3/${POOLPFX:-x3_pool}_${POOLWL:-${WL:-a}}_k${BENCH_K:-0}.json --sharegpt-output-len $OL --sharegpt-context-len ${CTXLEN:-4096}"
    echo "   $1 uses prompt slice k${BENCH_K:-0}"; BENCH_K=$(( ${BENCH_K:-0} + 1 ))
  fi
  [ "${TEXT:-0}" = 1 ] && [ "${TEXTPOOL:-0}" != 1 ] && ds="--dataset-name sharegpt --dataset-path $VP_DIR/x3/x3_text_${WL:-a}${TEXTSFX:-}.json --sharegpt-output-len $OL --sharegpt-context-len ${CTXLEN:-4096}"
  local benv=""; [ -n "${BURST:-}" ] && benv="env PYTHONPATH=$VP_DIR/clienthook VP_GAMMA_SHAPE=$BURST"
  if [ "${WL:-a}" = ph ]; then   # jsrv53: warm / solo of the phase-trace arm = mixed-length solo set with its own output lengths, in file order
    ds="--dataset-name sharegpt --dataset-path $PH_DIR/ph_solo.json --sharegpt-context-len ${CTXLEN:-9216}"
    benv="env PYTHONPATH=$VP_DIR/clienthook53 VP_NO_SHUFFLE=1"
  fi
  bench_run "$1" "$2" "$3" "$4" "$mc" "$ds" "$benv"
}
bench_run() {  # bench_run <name> <seed> <nprompts> <rate> <mc> <ds> <benv>: run (or, DRYRUN, print and check) one bench_serving phase
  if [ "${NCLI:-1}" -gt 1 ] && [ "$4" != inf ] && [ -z "$5" ]; then   # jsrv53: one arrival process dealt to NCLI parallel clients (9.5)
    bench_multi "$@"; return
  fi
  local dsf; dsf=$(echo "$6" | sed -n 's/.*--dataset-path \([^ ]*\).*/\1/p')
  if [ "$DRY" = 1 ]; then
    if [ -n "$dsf" ]; then
      local n; n=$(dsize $dsf); [ "$n" -ge "$3" ] || echo "DRY MISSING dataset $dsf has $n entries < $3 requested"
    fi
    echo "   DRY bench $1: $7 taskset -c $BCLI $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT $6 --num-prompts $3 --request-rate $4 $5 --seed $2 ..." | sed "s#$HOME#~#g"
    return 0
  fi
  local w0 l0 rc; w0=$(date +%s.%N); l0=$(date '+%F %T')
  timeout ${BTO:-900} $7 taskset -c $BCLI $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT $6 \
    --num-prompts $3 --request-rate $4 $5 --seed $2 \
    --tokenizer $M --disable-tqdm --output-file $OUT/$1.json --output-details > $OUT/$1.bench.log 2>&1
  rc=$?
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$w0" "$(date +%s.%N)" "$l0" "$(date '+%F %T')" >> $OUT/phases.tsv   # jsrv53: phase windows (epoch s + node-local time) for telemetry / balance
  echo "   $1 rc=$rc $(date +%T) $(grep -E "Output token throughput|Median TTFT|Median TPOT|P99 ITL" $OUT/$1.bench.log | awk -F: '{gsub(/ /,"",$2); printf "%s=%s ", $1, $2}')"
}
bench_multi() {  # bench_multi <name> <seed> <n> <rate> <mc> <ds> <benv> [times json]: NCLI clients replaying one arrival process
  # (pd/split_clients.py: Poisson(rate) from seed, or the trace's ph_times.json; request j -> client j mod NCLI, absolute times
  # from a common start t0 = the last client's ready time + 1 s, a file barrier in clienthook53), then pd/merge_clients.py -> $OUT/<name>.json in the original order.
  local dsf pre i rc=0 w0 l0 pids="" tsrc
  dsf=$(echo "$6" | sed -n 's/.*--dataset-path \([^ ]*\).*/\1/p'); pre=$OUT/cl/$1; mkdir -p $OUT/cl   # per-client files in cl/: $OUT/<arm>.r48.cl.c0.json would match the .r*.json globs of mg_cmp4 / score_multi
  if [ -n "$8" ]; then tsrc="times=$8"; else tsrc="rate=$4 seed=$2"; fi
  if [ "$DRY" = 1 ]; then
    echo "   DRY bench $1: $NCLI clients, split of $dsf ($3 requests, $tsrc), each: env PYTHONPATH=$VP_DIR/clienthook53 VP_NO_SHUFFLE=1 VP_ARRIVALS=$pre.c<i>.t.json VP_BARRIER_DIR=$pre.bar (t0 = last ready + 1 s) taskset -c $BCLI $PY -m sglang.bench_serving ... --dataset-path $pre.c<i>.json --num-prompts <n/NCLI> --request-rate $4 --seed <$2+i>" | sed "s#$HOME#~#g"
    $PY $VP_DIR/pd/split_clients.py $dsf $3 $NCLI $pre $tsrc | sed 's/^/   DRY /' || echo "DRY MISSING split $1"
    rm -f $pre.*; return 0
  fi
  w0=$(date +%s.%N); l0=$(date '+%F %T')
  $PY $VP_DIR/pd/split_clients.py $dsf $3 $NCLI $pre $tsrc | sed 's/^/   /' || { echo "   $1 split FAILED"; return 1; }
  local ds0; ds0=$(echo "$6" | sed "s#--dataset-path [^ ]*##")
  rm -rf $pre.bar; mkdir -p $pre.bar
  for i in $(seq 0 $((NCLI - 1))); do
    local ni; ni=$(dsize $pre.c$i.json)
    timeout ${BTO:-900} env PYTHONPATH=$VP_DIR/clienthook53 VP_NO_SHUFFLE=1 VP_ARRIVALS=$pre.c$i.t.json VP_BARRIER_DIR=$pre.bar VP_NCLI=$NCLI VP_CLIENT_I=$i VP_CLIENT_LOG=$pre.c$i.hook.json \
      taskset -c $BCLI $PY -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT $ds0 --dataset-path $pre.c$i.json \
      --num-prompts $ni --request-rate $4 --seed $(( $2 + i )) --tokenizer $M --disable-tqdm --output-file $pre.c$i.out.json --output-details \
      > $pre.c$i.bench.log 2>&1 &
    pids="$pids $!"
  done
  for i in $pids; do wait $i || rc=$?; done
  $PY $VP_DIR/pd/merge_clients.py $pre $OUT/$1.json > /dev/null 2>&1 || { echo "   $1 MERGE FAILED (see $1.bench.log)"; rc=9; }
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$w0" "$(date +%s.%N)" "$l0" "$(date '+%F %T')" >> $OUT/phases.tsv
  echo "   $1 rc=$rc $(date +%T) $(head -1 $OUT/$1.bench.log) $(grep -E "Output token throughput|Median TTFT|Median TPOT|P99 ITL" $OUT/$1.bench.log | awk -F: '{gsub(/ /,"",$2); printf "%s=%s ", $1, $2}')"
}
bench_ph() {  # bench_ph <name> <seed>: jsrv53 phase-shift trace, sent in file order with per-segment Poisson rates (clienthook)
  local n mr
  n=$(dsize $PH_DIR/ph_trace.json)
  mr=$($PY -c "import json,sys; s=json.load(open(sys.argv[1])); print(round(sum(c for c, _ in s) / sum(c / r for c, r in s), 3))" $PH_DIR/ph_sched.json 2>/dev/null || echo 0)
  [ "$DRY" = 1 ] && [ ! -f $PH_DIR/ph_sched.json ] && echo "DRY MISSING $PH_DIR/ph_sched.json"
  if [ "${NCLI:-1}" -gt 1 ]; then   # jsrv53 9.5: the pre-built trace (ph_times.json) dealt to NCLI clients
    [ "$DRY" = 1 ] && [ ! -f $PH_DIR/ph_times.json ] && echo "DRY MISSING $PH_DIR/ph_times.json"
    bench_multi "$1" "$2" "$n" "$mr" "" "--dataset-name sharegpt --dataset-path $PH_DIR/ph_trace.json --sharegpt-context-len ${CTXLEN:-9216}" "" $PH_DIR/ph_times.json
    return
  fi
  bench_run "$1" "$2" "$n" "$mr" "" "--dataset-name sharegpt --dataset-path $PH_DIR/ph_trace.json --sharegpt-context-len ${CTXLEN:-9216}" \
    "env PYTHONPATH=$VP_DIR/clienthook53 VP_NO_SHUFFLE=1 VP_RATE_SCHEDULE=$PH_DIR/ph_sched.json"
}
ROUTER_FLAGS="${ROUTER_FLAGS:---policy round_robin --disable-retries --disable-circuit-breaker}"
dry_exists() {  # DRYRUN: every absolute path in the given text that looks like a file / dir we read must exist (outputs under $OUT excluded)
  local w
  for w in $(echo "$*" | tr ' =:' '\n\n\n' | grep -E '^/' | grep -v "^$OUT" | sort -u); do
    [ -e "$w" ] || echo "DRY MISSING path $w"
  done
}
wait_health() {  # wait_health <port> <pid> <name>: 0 when /health answers while the pid lives
  local i
  for i in $(seq 1 $(( ${HWAIT:-600} / 3 ))); do
    curl -s -m 2 http://127.0.0.1:$1/health > /dev/null 2>&1 && { echo "   $3 healthy after ~$((i*3)) s"; return 0; }
    kill -0 $2 2>/dev/null || { echo "   $3 died before /health"; return 1; }
    sleep 3
  done
  echo "   $3 not healthy after ${HWAIT:-600} s"; return 1
}
launch_jsrv53() {  # jsrv53: x2 / xpd launch (and DRYRUN printing for every arm). Sets LSP = pid whose /health on $PORT gates the
  # benches (router, or the single server), XPIDS = instance / P / D pids, SLOGS = every server-side log of the arm.
  local gl sl ng nh ns SA SB k gk cpk pk ek bk tk urls=""
  gl=(${CUDA_VISIBLE_DEVICES//,/ }); ng=${#gl[@]}; nh=$((ng / 2))
  sl=(${SRV//,/ }); ns=${#sl[@]}
  SA=$(echo "${sl[@]:0:$((ns / 2))}" | tr ' ' ','); SB=$(echo "${sl[@]:$((ns / 2))}" | tr ' ' ',')
  # NUMA: an allocation spanning two NUMA nodes is split by node (each instance / P / D on one node), never half-and-half:
  # J1 990290 got 0-9 + 56-65; the plain halves gave instance 1 cpu 9 + 56-63 and a 25% slower bs1 decode (TPOT 4.4 vs 3.52 ms)
  local nA="" nB="" c nd n0=""
  for c in "${sl[@]}"; do
    nd=$(ls -d /sys/devices/system/cpu/cpu$c/node* 2>/dev/null | head -1); nd=${nd##*node}
    [ -z "$n0" ] && n0=$nd
    if [ "$nd" = "$n0" ]; then nA="$nA,$c"; else nB="$nB,$c"; fi
  done
  if [ -n "$nB" ] && [ $(echo ${nA//,/ } | wc -w) -ge 4 ] && [ $(echo ${nB//,/ } | wc -w) -ge 4 ]; then SA=${nA#,}; SB=${nB#,}; echo "   NUMA split: instance 0 / P cpus $SA (node $n0) | instance 1 / D cpus $SB"; fi
  XPIDS=""; LSP=""
  if [ $x2 = 1 ]; then
    { [ $ng -ge 2 ] && [ $((ng % 2)) = 0 ]; } || { echo "FATAL: x2 arm needs an even GPU count, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; return 1; }
    SLOGS="$OUT/$arm.router.log $OUT/$arm.i0.server.log $OUT/$arm.i1.server.log"
    for k in 0 1; do
      if [ $k = 0 ]; then gk=$(echo "${gl[@]:0:$nh}" | tr ' ' ','); cpk=$SA; else gk=$(echo "${gl[@]:$nh}" | tr ' ' ','); cpk=$SB; fi
      pk=$((PORT + 1 + k)); urls="$urls http://127.0.0.1:$pk"
      ek=$(echo "$envp" | sed "s#$OUT/$arm\b#$OUT/$arm.i$k#g"); tk=""
      case " $ek " in *" VP_BWA=1 "*)   # pyhook47 bwa_tp2 binds a fixed $TMPDIR/vptt.sock: one private TMPDIR per instance
        tk=${TMPDIR:-/tmp}/vp53i$k.$$; { ( umask 077; mkdir -p "$tk" ) && [ -O "$tk" ] && [ ! -L "$tk" ]; } || { echo "FATAL: instance TMPDIR $tk"; return 1; }
        ek="$ek TMPDIR=$tk";;
      esac
      bk=$(echo "$BASE" | sed "s/--port $PORT /--port $pk /")
      echo "   x2 instance $k: env CUDA_VISIBLE_DEVICES=$gk $ek  args: $bk $extra  (taskset -c $cpk) > $arm.i$k.server.log" | sed "s#$HOME#~#g"
      [ "$DRY" = 1 ] && { dry_exists "$ek $bk $extra"; [ -n "$tk" ] && rmdir "$tk"; tk=""; continue; }
      env $ek CUDA_VISIBLE_DEVICES=$gk timeout ${SRV_TO:-1700} taskset -c $cpk $NSL $PY -m sglang.launch_server $bk $extra > $OUT/$arm.i$k.server.log 2>&1 &
      XPIDS="$XPIDS $!"
    done
    echo "   router: launch_router --worker-urls$urls --host 127.0.0.1 --port $PORT --prometheus-port $((PORT + 4)) $ROUTER_FLAGS (taskset -c $RCLI) > $arm.router.log"
    [ "$DRY" = 1 ] && return 0
    set -- $XPIDS
    wait_health $((PORT + 1)) $1 "instance 0" || return 1
    wait_health $((PORT + 2)) $2 "instance 1" || return 1
    timeout ${SRV_TO:-1700} taskset -c $RCLI $PY -m sglang_router.launch_router --worker-urls$urls --host 127.0.0.1 --port $PORT \
      --prometheus-port $((PORT + 4)) $ROUTER_FLAGS > $OUT/$arm.router.log 2>&1 &
    LSP=$!
    return 0
  fi
  if [ $xpd = 1 ]; then
    local tp=${TP:-2} dmr=${XPD_DMAXRUN:-$(( 2 * ${MAXRUN:-128} ))} PP=$((PORT + 1)) PDp=$((PORT + 2)) PB=$((PORT + 3)) ux ep ed pargs dargs
    [ $ng -ge $((2 * tp)) ] || { echo "FATAL: xpd needs 2 x TP GPUs, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; return 1; }
    SLOGS="$OUT/$arm.router.log $OUT/$arm.prefill.log $OUT/$arm.decode.log"
    ux="UCX_PROTO_INFO=y${XPD_UCX_TLS:+ UCX_TLS=$XPD_UCX_TLS}"
    ep=$(echo "$envp" | sed "s#$OUT/$arm\b#$OUT/$arm.P#g"); ed=$(echo "$envp" | sed "s#$OUT/$arm\b#$OUT/$arm.D#g")
    pargs="$(echo "$BASE" | sed "s/--port $PORT /--port $PP /; s/--mem-fraction-static 0.80/--mem-fraction-static ${XPD_MEM_P:-0.80}/") $extra --base-gpu-id 0 --disaggregation-mode prefill --disaggregation-transfer-backend ${XPD_BACKEND:-nixl} --disaggregation-bootstrap-port $PB --chunked-prefill-size ${XPD_CHUNK:-16384}"
    dargs="$(echo "$BASE" | sed "s/--port $PORT /--port $PDp /; s/--mem-fraction-static 0.80/--mem-fraction-static ${XPD_MEM_D:-0.80}/; s/--max-running-requests [0-9]*/--max-running-requests $dmr/") $extra --base-gpu-id $tp --disaggregation-mode decode --disaggregation-transfer-backend ${XPD_BACKEND:-nixl} --cuda-graph-max-bs $dmr"
    echo "   xpd prefill: env CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $ux $ep  args: $pargs  (taskset -c $SA) > $arm.prefill.log" | sed "s#$HOME#~#g"
    echo "   xpd decode : env CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $ux $ed  args: $dargs  (taskset -c $SB) > $arm.decode.log" | sed "s#$HOME#~#g"
    echo "   router: launch_router --pd-disaggregation --prefill http://127.0.0.1:$PP $PB --decode http://127.0.0.1:$PDp --host 127.0.0.1 --port $PORT --prometheus-port $((PORT + 4)) $ROUTER_FLAGS (taskset -c $RCLI) > $arm.router.log"
    [ "$DRY" = 1 ] && { dry_exists "$ep $pargs"; return 0; }
    env $ep $ux CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES timeout ${SRV_TO:-1700} taskset -c $SA $PY -m sglang.launch_server $pargs > $OUT/$arm.prefill.log 2>&1 &
    XPIDS=$!
    wait_health $PP $XPIDS "prefill" || return 1
    env $ed $ux CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES timeout ${SRV_TO:-1700} taskset -c $SB $PY -m sglang.launch_server $dargs > $OUT/$arm.decode.log 2>&1 &
    XPIDS="$XPIDS $!"
    wait_health $PDp $! "decode" || return 1
    timeout ${SRV_TO:-1700} taskset -c $RCLI $PY -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:$PP $PB \
      --decode http://127.0.0.1:$PDp --host 127.0.0.1 --port $PORT --prometheus-port $((PORT + 4)) $ROUTER_FLAGS > $OUT/$arm.router.log 2>&1 &
    LSP=$!
    return 0
  fi
  # DRYRUN, plain single-server arm
  echo "   DRY server: env $envp timeout ${SRV_TO:-1700} taskset -c $SRV $PY -m sglang.launch_server $BASE $extra > $arm.server.log" | sed "s#$HOME#~#g"
  dry_exists "$envp $BASE $extra"
  return 0
}
PGBS_DENSE="128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3328 3584 3840 4096 4608 5120 5632 6144 6656 7168 7680 8192 8704 9216 9728 10240 10752 11264 11776 12288 12800 13312 13824 14336 14848 15360 15872 16384"
for arm in $ARMS; do
  BENCH_K=0
  envp="X=1"; extra=""; base=${arm%_r2}; ov=""; v3=""
  x2=0; case $base in x2*) x2=1; base=${base#x2};; esac   # jsrv53: two instances behind a router
  SLOGS="$OUT/$arm.server.log"; XPIDS=""
  tpx=""; tpenv=""; case $base in *_t1) base=${base%_t1}; tpx="--tp-size 1"; tpenv="CUDA_VISIBLE_DEVICES=$G0";; esac   # jsrv46
  fzx="${SRV_XARGS:-}"; case $base in *_fuse) base=${base%_fuse}; fzx="";; esac
  case $base in *_s[0-9]) base=${base%_s[0-9]};; *_s[0-9][0-9]) base=${base%_s[0-9][0-9]};; esac   # jsrv51: _s<k> or _s<kk>
  cgx=""; case $base in *_cg1) base=${base%_cg1}; cgx="NCCL_CGA_CLUSTER_SIZE=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ENV,INIT";; esac   # jsrv50
  # P2 section 50: _dcap (parsed after _cg1, before _pn) = D-group CA grid cap: VP_TP2_D_CA_MAXBLK=auto = num_SMs - NCCL bound,
  # NCCL_MAX_CTAS=${DCAP_CTAS:-24} (24 = NCCL 2.29.7's own coll channel count on 2x H100 NVLink, "24 coll channels" in every logged
  # init, NCCL AR grid 24x544 in the 35.1 dumps: the bound is made explicit, P's NCCL grid is unchanged; D cap 132-24 = 108)
  dcx=""; case $base in *_dcap) base=${base%_dcap}; dcx="VP_TP2_D_CA_MAXBLK=auto NCCL_MAX_CTAS=${DCAP_CTAS:-24}"
    case $arm in *_pn*) ;; *) echo "   WARNING arm $arm: _dcap without _pn leaves the P group on custom all-reduce (CA-vs-CA cycle not removed)";; esac
    case $arm in *_cg1) ;; *) echo "   WARNING arm $arm: _dcap without _cg1 (the cap assumes single-SM NCCL CTAs; cluster-4 NCCL needs 4 free SMs in one GPC)";; esac
    case $arm in *_fuse*) echo "   WARNING arm $arm: _dcap with _fuse re-enables FlashInfer AR fusion (an uncapped spinning D kernel)";; esac;; esac
  gxx=""; case $base in *_gx) base=${base%_gx}; gxx="VP_PRIO_GCTX=1 VP_PQ_LIB=$VP_DIR/vp_pq_h.so";; esac   # jsrv49   # jsrv48: _s<k> = repeat k of the same arm (own server start, own files)
  pmx=""; case $base in *_poff) base=${base%_poff}; pmx="VP_TP2_PROBE_MODE=off";; *_ppool) base=${base%_ppool}; pmx="VP_TP2_PROBE_MODE=pool";; esac   # jsrv48
  pnx=""; case $base in *_pn) base=${base%_pn}; pnx="VP_TP2_P_NCCL=1";; esac   # jsrv47: _pn = prefill group without custom all-reduce (P2 section 23)   # jsrv47: _fuse = this arm without SRV_XARGS (FlashInfer AR fusion left at SGLang's default)
  # prefill-share knobs (pyhook17): trailing _kBeq/_kBgt (boost), _kY<k> (yield every k decode steps), _kT<q> (trigger);
  # P6 (pyhook18): _kP (on), _kA<alpha>, _kS1 (shrink chunk to the TBT budget); thresholds from VP_P6_TTFT_MS / VP_P6_TBT_MS (pack line)
  kn=""; PGBS_ARM=""; spx=""
  while :; do case $base in
    *_k[BYTPASDWZGEFMNQRCHKULJVOIXsb]*) t=${base##*_k}; base=${base%_k*}
      case $t in Q*) kn="$kn SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1"; spx="--attention-backend fa3 --speculative-algorithm EAGLE3 --speculative-draft-model-path ${EAGLE3_PATH:-/work/$USER/models/eagle3-qwen3-30b-a3b-2507-specforge-nex} --speculative-num-steps ${t#Q} --speculative-eagle-topk 1 --speculative-num-draft-tokens $(( ${t#Q} + 1 ))";; N*) spx="--speculative-algorithm NGRAM --speculative-num-draft-tokens ${t#N} --speculative-ngram-max-bfs-breadth 1";; F*) kn="$kn VP_DYN_FORCE=${t#F}";; M*) kn="$kn VP_DYN_TARGET_MS=${t#M}";; G*) kn="$kn VP_SWITCH_US=${t#G}";; E) PGBS_ARM="$PGBS_DENSE";; R) kn="$kn VP_PD_FENCE=1";; H) kn="$kn VP_PD_FENCE=2";; L) kn="$kn VP_PD_DEFER=1";; J) kn="$kn VP_PD_FENCE=3";; V*) kn="$kn VP_PD_CHUNK=${t#V}";; O) kn="$kn VP_PD_SJF=1";; I) kn="$kn VP_PD_FENCE=4";; X*) xa=${t#X}; kn="$kn VP_PD_ADAPT=${xa:-1} VP_PD_PIPE=1";; K) kn="$kn SGLANG_FORCE_COARSE_WAR_BARRIER=1";; U) kn="$kn CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_FILE=$OUT/$arm.core_%p.nvcudmp";; C) kn="$kn VP_PD_REUSECHK=1";; Z) kn="$kn VP_PF_PAUSE=1";; b*) bm=${t#b}; kn="$kn VP_BWA=1 VP_BWA_SMAXIS=1 VP_BWA_LEAD_K=${BWA_K:-4} VP_PACE_LIB=$OUT/vp_pace.so YS_LIB=$OUT/yld_side_k.so VP_BWA_CTRL_DIR=$VP_DIR/pyhook43 VP_BWA_LOG=$OUT/$arm.bwa.jsonl VP_BWA_TREF=${BWA_TREF:-$VP_DIR/pyhook43/tref.json} VP_BWA_STEPLOG=$OUT/$arm.steplog.jsonl VP_BWA_TREF_MODE=${BWA_TREF_MODE:-fill} VP_BWA_TREF_LOG=$OUT/$arm.tref.jsonl"; case $bm in F*) fx=${bm#F}; [ "$fx" = p40 ] && fx=pm@40; kn="$kn VP_BWA_FIXED=$fx";; A) kn="$kn VP_BWA_W=A VP_BWA_SLO_TPOT_MS=${BWA_SLO_TPOT:-27.1} VP_BWA_SLO_TTFT_MS=${BWA_SLO_TTFT:-281}";; esac;; d*) dm=${t#d}; dfx="${BWA_FIXED:-}"; case $dm in F*) dfx=${dm#F}; dm=M2b;; esac; kn="$kn VP_BWA=1 VP_BWA_REVERSE=1 VP_BWA_LEAD_K=${BWA_K:-4} VP_PACE_LIB=$OUT/vp_pace.so VP_PACE47_LIB=$OUT/vp_pace47.so VP_BWA_MARK=${BWA_MARK:-own} VP_PH43_DIR=$VP_DIR/pyhook43 VP_PH41_DIR=$VP_DIR/pyhook41 VP_BWA_CTRL_DIR=$VP_DIR/pyhook44 VP_BWA_LOG=$OUT/$arm.bwa.jsonl VP_BWA_TREF=${BWA_TREF:-$VP_DIR/pyhook43/tref.json} VP_BWA_STEPLOG=$OUT/$arm.steplog.jsonl VP_BWA_TREF_MODE=${BWA_TREF_MODE:-fill} VP_BWA_TREF_LOG=$OUT/$arm.tref.jsonl VP_BWA_W=$dm VP_BWA_SLO_TPOT_MS=${BWA_SLO_TPOT:?BWA_SLO_TPOT} VP_BWA_SLO_TTFT_MS=${BWA_SLO_TTFT:?BWA_SLO_TTFT} VP_BWA_SLO_FILE=$OUT/$arm.slo.json ${dfx:+VP_BWA_FIXED=$dfx}";; c*) cm=${t#c}; kn="$kn VP_BWA=1 VP_BWA_SMAXIS=1 VP_BWA_REVERSE=1 VP_BWA_LEAD_K=${BWA_K:-4} VP_PACE_LIB=$OUT/vp_pace.so YS_LIB=$OUT/yld_side_k.so VP_PH43_DIR=$VP_DIR/pyhook43 VP_PH41_DIR=$VP_DIR/pyhook41 VP_BWA_CTRL_DIR=$VP_DIR/pyhook44 VP_BWA_LOG=$OUT/$arm.bwa.jsonl VP_BWA_TREF=${BWA_TREF:-$VP_DIR/pyhook43/tref.json} VP_BWA_STEPLOG=$OUT/$arm.steplog.jsonl VP_BWA_TREF_MODE=${BWA_TREF_MODE:-fill} VP_BWA_TREF_LOG=$OUT/$arm.tref.jsonl VP_BWA_W=$cm VP_BWA_SLO_TPOT_MS=${BWA_SLO_TPOT:?BWA_SLO_TPOT} VP_BWA_SLO_TTFT_MS=${BWA_SLO_TTFT:?BWA_SLO_TTFT} VP_BWA_SLO_FILE=$OUT/$arm.slo.json ${BWA_FIXED:+VP_BWA_FIXED=$BWA_FIXED}";; D) kn="$kn VP_PDMUX_DEC_PIN=1";; W*) kn="$kn VP_PF_PWR_W=${t#W}";; P) kn="$kn VP_P6=1";; A*) kn="$kn VP_P6_ALPHA=${t#A}";; S*) kn="$kn VP_P6_SHRINK=${t#S}";; B*) kn="$kn VP_PF_BOOST=${t#B}";; Y*) kn="$kn VP_PF_YIELD_K=${t#Y}";; T*) kn="$kn VP_PF_TRIG=${t#T}";; s) kn="$kn VP_PF_SLACK=1";; esac;;
    *) break;; esac; done
  fi=""
  case $base in *_v3t*) t=${base##*_v3t}; base=${base%_v3t*}; v3="VP_DEC_ATTN=v3 VP_DEC_ATTN_LOG=1 VP_DEC_ATTN_MIN_BS=$t";; esac
  case $base in *_v3) base=${base%_v3}; v3="VP_DEC_ATTN=v3 VP_DEC_ATTN_LOG=1";; esac
  case $base in *_auto) base=${base%_auto}; v3="VP_DEC_ATTN=auto VP_DEC_ATTN_LOG=1 VP_V6_LIB=$OUT/x3_v6.so";; esac
  case $base in *_fi) base=${base%_fi}; fi="--decode-attention-backend flashinfer";; esac
  pg=""; case $base in *_p256) base=${base%_p256}; pg="--page-size 256";; esac
  case $base in *_noov) base=${base%_noov}; ov="--disable-overlap-schedule";; esac
  case $base in
    chunk*)  extra="--chunked-prefill-size ${base#chunk}" ;;
    mixed*)  extra="--chunked-prefill-size ${base#mixed} --enable-mixed-chunk" ;;
    mixfix*) extra="--chunked-prefill-size ${base#mixfix} --enable-mixed-chunk"; envp="PYTHONPATH=$VP_DIR/pd/fa3fix VP_FA3_MIXED_SPLITS=1" ;;
    pdprio)  extra="--chunked-prefill-size -1 --disable-overlap-schedule --enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
             envp="PYTHONPATH=$VP_DIR/pyhook7 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
    pdspread) extra="--chunked-prefill-size -1 --disable-overlap-schedule --enable-pdmux --pdmux-config-path $OUT/pdmux.yaml"
             envp="PYTHONPATH=$VP_DIR/pyhook7 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_LAYOUT=spread VP_PDMUX_SMIDS=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
    pdspreadg) extra="--chunked-prefill-size -1 --disable-overlap-schedule --enable-pdmux --pdmux-config-path $OUT/pdmux.yaml --cuda-graph-bs-prefill ${PGBS_ARM:-${PGBS:-128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3584 4096 4608 5120 6144 7168 8192 10240 12288 16384}}"
             envp="PYTHONPATH=$VP_DIR/pyhook8 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_LAYOUT=spread VP_PDMUX_SMIDS=1 VP_PDMUX_PGRAPH=1 VP_PGRAPH_GROUP=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
    xpd*) extra="" ;;   # jsrv53: cross-GPU PD disaggregation, launched in launch_jsrv53
    npd*) extra="" ;;   # native PD: launched in the npd branch below (two servers + router)
    muxwise) extra="--chunked-prefill-size -1 --disable-overlap-schedule --enable-pdmux --pdmux-config-path $OUT/muxwise.yaml --sm-group-num 8"
             envp="PYTHONPATH=$VP_DIR/pyhook7 VP_PDMUX_FIX=1 VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_SMIDS=1" ;;
    pdspread40) extra="--chunked-prefill-size -1 --disable-overlap-schedule --enable-pdmux --pdmux-config-path $OUT/pdmux40.yaml --cuda-graph-bs-prefill ${PGBS_ARM:-${PGBS:-128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3584 4096 4608 5120 6144 7168 8192 10240 12288 16384}}"
             envp="PYTHONPATH=$VP_DIR/pyhook8 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_LAYOUT=spread40 VP_PDMUX_SMIDS=1 VP_PDMUX_PGRAPH=1 VP_PGRAPH_GROUP=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
    pdspread40go) extra="--chunked-prefill-size -1 --enable-pdmux --pdmux-config-path $OUT/pdmux40.yaml --cuda-graph-bs-prefill ${PGBS_ARM:-${PGBS:-128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3584 4096 4608 5120 6144 7168 8192 10240 12288 16384}}"
             envp="PYTHONPATH=$VP_DIR/pyhook8 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_LAYOUT=spread40 VP_PDMUX_SMIDS=1 VP_PDMUX_PGRAPH=1 VP_PDMUX_OVERLAP=1 VP_PGRAPH_GROUP=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
    pddyn) extra="--chunked-prefill-size -1 --enable-pdmux --pdmux-config-path $OUT/pdmuxdyn.yaml --cuda-graph-bs-prefill ${PGBS_ARM:-${PGBS:-128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3584 4096 4608 5120 6144 7168 8192 10240 12288 16384}}"
             envp="PYTHONPATH=$VP_DIR/pyhook8 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_LAYOUT=dyn VP_DYN=1 VP_PDMUX_SMIDS=1 VP_PDMUX_PGRAPH=1 VP_PDMUX_OVERLAP=1 VP_PGRAPH_GROUP=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
    pdpriog) extra="--chunked-prefill-size -1 --disable-overlap-schedule --enable-pdmux --pdmux-config-path $OUT/pdmux.yaml --cuda-graph-bs-prefill ${PGBS_ARM:-${PGBS:-128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3584 4096 4608 5120 6144 7168 8192 10240 12288 16384}}"
             envp="PYTHONPATH=$VP_DIR/pyhook8 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1 VP_PDMUX_PGRAPH=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
    pdpriogo) extra="--chunked-prefill-size -1 --enable-pdmux --pdmux-config-path $OUT/pdmux.yaml --cuda-graph-bs-prefill ${PGBS_ARM:-${PGBS:-128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3584 4096 4608 5120 6144 7168 8192 10240 12288 16384}}"
             envp="PYTHONPATH=$VP_DIR/pyhook8 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1 VP_PDMUX_PGRAPH=1 VP_PDMUX_OVERLAP=1 VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
    pdpriog2) extra="--chunked-prefill-size -1 --disable-overlap-schedule --enable-pdmux --pdmux-config-path $OUT/pdmux.yaml --cuda-graph-bs-prefill ${PGBS_ARM:-${PGBS:-128 256 384 512 640 768 896 1024 1280 1536 1792 2048 2304 2560 2816 3072 3584 4096 4608 5120 6144 7168 8192 10240 12288 16384}}"
             envp="PYTHONPATH=$VP_DIR/pyhook9 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1 VP_PDMUX_PGRAPH=1 VP_PDMUX_INFLIGHT=${INFLIGHT:-2} VP_PDMUX_LOG=$OUT/$arm.ctl.csv" ;;
  esac
  envp=$(echo "$envp" | sed "s#PYTHONPATH=$VP_DIR/pyhook[0-9]*#PYTHONPATH=$VP_DIR/${HOOK:-pyhook11}#"); case "$envp" in *PYTHONPATH=*) ;; *) envp="$envp PYTHONPATH=$VP_DIR/${HOOK:-pyhook11}";; esac
  [ "${NOHOOK:-0}" = 1 ] && envp=$(echo "$envp" | sed 's#PYTHONPATH=[^ ]*##')   # jsrv53: symmetric no-hook fallback
  [ -n "$pnx" ] && envp="$envp $pnx"
  [ -n "$pmx" ] && envp="$envp $pmx"   # jsrv48
  [ -n "$gxx" ] && envp="$envp $gxx"   # jsrv49
  [ -n "$cgx" ] && envp="$envp $cgx"   # jsrv50
  [ -n "$dcx" ] && envp="$envp $dcx"   # P2 section 50
  envp="$envp $v3$kn"
  [ "${PFLOG:-0}" = 1 ] && envp="$envp VP_PFLOG=$OUT/$arm.pf.csv"
  envp="$envp VP_PD_ADAPT_LOG=$OUT/$arm.adapt.csv VP_TP2_LOG=$OUT/$arm $tpenv"
  echo "== arm $arm $(date +%T) $([ "$DRY" = 1 ] || nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=temperature.gpu,clocks_event_reasons.active --format=csv,noheader)"
  extra="$extra $ov $pg $fi $spx $tpx $fzx"   # jsrv46: SRV_XARGS = extra server args for every arm (P2 design 10)
  echo "   env: $envp  args: $BASE $extra  (taskset -c $SRV)" | sed "s#$HOME#~#g"
  NSL=""; [ "${NSYS:-0}" = 1 ] && { NSS="vp${SLURM_JOB_ID}${SUBID:-}${arm//[^a-z0-9]/}"; NSL="nsys launch --session-new=$NSS --trace=cuda --cuda-graph-trace=node --wait=all"; }
  npd=0; case $base in npd*) npd=1;; esac
  xpd=0; case $base in xpd*) xpd=1;; esac   # jsrv53
  if [ $x2 = 1 ] || [ $xpd = 1 ] || [ "$DRY" = 1 ]; then
    launch_jsrv53; sp=$LSP; ok=0
  elif [ $npd = 1 ]; then
    # ---- native PD: prefill server, then decode server (after the prefill is healthy), then the router on $PORT
    PP=$((PORT + 1)); PDp=$((PORT + 2)); PB=$((PORT + 3)); mpsenv_p=""; mpsenv_d=""
    case $base in npdmps*)
      pct=${base#npdmps}; pct=${pct%%_*}
      umask 077; MPSD=$(mktemp -d /tmp/$USER/mps.XXXXXX) || { echo "mps dir failed"; exit 5; }
      export CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe CUDA_MPS_LOG_DIRECTORY=$MPSD/log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
      nvidia-cuda-mps-control -d; sleep 2
      echo "   MPS daemon (user, pipe dir private): $(echo get_server_list | nvidia-cuda-mps-control 2>&1 | head -1) ; prefill ${pct}% decode $((100 - pct))%"
      # VP_DG_SMS_TABLE=0: under MPS the device reports only its share of SMs, and the table's fixed DeepGEMM SM counts
      # (104-128) exceed it (DeepGEMM asserts new_num_sms <= multiProcessorCount, smoke 857919)
      mpsenv_p="CUDA_VISIBLE_DEVICES=0 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$pct VP_DG_SMS_TABLE=0"; mpsenv_d="CUDA_VISIBLE_DEVICES=0 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$((100 - pct)) VP_DG_SMS_TABLE=0";;
    esac
    NBP=$(echo "$BASE" | sed "s/--port $PORT/--port $PP/; s/--mem-fraction-static 0.80/--mem-fraction-static ${NPD_MEM_P:-0.28}/")
    NBD=$(echo "$BASE" | sed "s/--port $PORT/--port $PDp/; s/--mem-fraction-static 0.80/--mem-fraction-static ${NPD_MEM_D:-0.88}/")
    echo "   native PD: prefill :$PP (bootstrap $PB, mem ${NPD_MEM_P:-0.28}) decode :$PDp (mem ${NPD_MEM_D:-0.88}) router :$PORT backend ${NPD_BACKEND:-nixl}"
    env $envp $mpsenv_p timeout ${SRV_TO:-1700} taskset -c $SRV $PY -m sglang.launch_server $NBP $extra --disaggregation-mode prefill \
        --disaggregation-transfer-backend ${NPD_BACKEND:-nixl} --disaggregation-bootstrap-port $PB --chunked-prefill-size ${NPD_CHUNK:-16384} \
        > $OUT/$arm.prefill.log 2>&1 &
    spp=$!
    for i in $(seq 1 $(( ${HWAIT:-600} / 3 ))); do curl -s -m 2 http://127.0.0.1:$PP/health > /dev/null 2>&1 && break; kill -0 $spp 2>/dev/null || break; sleep 3; done
    echo "   prefill server healthy after ~$((i*3)) s: $(grep -ao "max_total_num_tokens=[0-9]*" $OUT/$arm.prefill.log | head -1)"
    env $envp $mpsenv_d timeout ${SRV_TO:-1700} taskset -c $SRV $PY -m sglang.launch_server $NBD $extra --disaggregation-mode decode \
        --disaggregation-transfer-backend ${NPD_BACKEND:-nixl} > $OUT/$arm.decode.log 2>&1 &
    spd=$!
    for i in $(seq 1 $(( ${HWAIT:-600} / 3 ))); do curl -s -m 2 http://127.0.0.1:$PDp/health > /dev/null 2>&1 && break; kill -0 $spd 2>/dev/null || break; sleep 3; done
    echo "   decode server healthy after ~$((i*3)) s: $(grep -ao "max_total_num_tokens=[0-9]*" $OUT/$arm.decode.log | head -1)"
    timeout ${SRV_TO:-1700} taskset -c $SRV $PY -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:$PP $PB \
        --decode http://127.0.0.1:$PDp --host 127.0.0.1 --port $PORT --prometheus-port $((PORT + 4)) > $OUT/$arm.server.log 2>&1 &
    sp=$! ok=0
  else
  env $envp timeout ${SRV_TO:-1700} taskset -c $SRV $NSL $PY -m sglang.launch_server $BASE $extra > $OUT/$arm.server.log 2>&1 &
  sp=$! ok=0
  fi
  if [ "$DRY" = 1 ]; then ok=1; i=0
  elif [ -n "$sp" ]; then
  for i in $(seq 1 $(( ${HWAIT:-600} / 3 ))); do
    curl -s -m 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    kill -0 $sp 2>/dev/null || break; sleep 3
  done
  fi
  echo "   healthy=$ok after ~$((i*3)) s"
  for q in $XPIDS; do kill -0 $q 2>/dev/null || { [ $ok = 1 ] && echo "   FATAL: instance pid $q of $arm is dead"; ok=0; }; done   # jsrv53
  if [ $ok = 1 ] && [ "$DRY" != 1 ] && { ! kill -0 $sp 2>/dev/null || cat $SLOGS 2>/dev/null | tr '\r' '\n' | grep -aq "Errno 98"; }; then
    echo "   FATAL: /health answered on :$PORT but this arm's server is dead or failed to bind -- skipping all benches"; ok=0
  fi
  if [ $ok = 1 ]; then
    if [ "$DRY" != 1 ]; then
      if [ $x2 = 1 ]; then for k in 0 1; do curl -s -m 10 http://127.0.0.1:$((PORT + 1 + k))/get_server_info > $OUT/$arm.i$k.server_info.json; done
      elif [ $xpd = 1 ]; then curl -s -m 10 http://127.0.0.1:$((PORT + 1))/get_server_info > $OUT/$arm.P.server_info.json; curl -s -m 10 http://127.0.0.1:$((PORT + 2))/get_server_info > $OUT/$arm.D.server_info.json
      else curl -s -m 10 http://127.0.0.1:$PORT/get_server_info > $OUT/$arm.server_info.json; fi
    fi
    bench $arm.warm 3 64 inf
    # effective decode-attention kernel(s) of this arm, from the server log (custom .so arms must show their kernel)
    cat $SLOGS 2>/dev/null | tr '\r' '\n' | grep -aoE "\[vp_dec_attn\] (installed mode [a-z0-9]+|auto: stream [0-9a-fx]+ [0-9]+ SM -> v[0-9]+|calls v3 [0-9]+ v6 [0-9]+ fa3 fallbacks [0-9]+|fallback to FA3: v6 no VP_V6_LIB)" | sort | uniq -c | sed 's/^/   kernel: /'
    case $arm in *_auto*) cat $SLOGS 2>/dev/null | tr '\r' '\n' | grep -aq -- "-> v6" || echo "   kernel: WARNING arm $arm never selected v6";; esac
    [ "${NSOLO:-64}" -gt 0 ] && bench $arm.solo 7 ${NSOLO:-64} inf 1
    case $arm in *_kc*|*_kd*)   # jsrv45: the controller's SLO = the scorer's (BWA_SLO_REF = reference solo json; else this arm's own solo)
      $PY $VP_DIR/g3/slo_ref.py $OUT/$arm.solo.json $OUT/$arm.slo.json "${BWA_SLO_REF:-}" || echo "   WARNING: no SLO file (env SLOs stay)"
      [ $x2 = 1 ] && for k in 0 1; do cp $OUT/$arm.slo.json $OUT/$arm.i$k.slo.json 2>/dev/null; done;;   # jsrv53: per-instance controller file
    esac
    j=0
    for r in ${LRATES:-}; do   # jsrv29: low-rate grid first, NREQ per point = LNREQ (default NREQ)
      bench $arm.r$r $((1100 + j)) ${LNREQ:-${NREQ:-1000}} $r; j=$((j + 1))
    done
    j=0
    for r in $RATES; do
      bench $arm.r$r $((1000 + j)) ${NREQ:-1000} $r; j=$((j + 1))
    done
    [ "${WL:-a}" = ph ] && bench_ph $arm.ph 5000   # jsrv53: phase-shift trace
    for c in ${CONCS_E:-}; do bench_e $arm.c${c}e $((4000 + c)) $c; done
    for c in ${CONCS:-}; do   # fixed-concurrency waves; window epochs for the power ledger (gpu.csv)
      w0=$(date +%s.%N); bench $arm.c$c $((3000 + c)) $c inf $c; w1=$(date +%s.%N); echo "   cwin $arm.c$c $w0 $w1"
    done
    for r in ${TXTRATES:-}; do bench_txt $arm.t$r 2000 ${NTXT:-300} $r; done
    [ -n "${GSM8K:-}" ] && timeout 900 $PY $VP_DIR/pd/gsm8k_eval.py $PORT $GSM8K $OUT/$arm.gsm8k.json ${GSM8K_N:-200} ${GSM8K_CONC:-32} 2>&1 | tail -2 | sed "s/^/   $arm./"   # jsrv46: P2 gate 3 v2 quality probe
    [ "${LPCHECK:-0}" = 1 ] && timeout 300 $PY $VP_DIR/pd/lp_probe.py $PORT $VP_DIR/x3/x3_text_${WL:-a}.json $OUT/$arm.lp.json 8 16 2>&1 | tail -1 | sed 's/^/   /'
    [ "$DRY" = 1 ] || curl -s -m 30 http://127.0.0.1:$PORT/generate -H "Content-Type: application/json" \
      -d '{"text":"List the first five prime numbers:","sampling_params":{"temperature":0,"max_new_tokens":24}}' | head -c 200 | sed 's/^/   gen: /'; echo
  fi
  [ "${NSYS:-0}" = 1 ] && sleep $(( ${NSYS_DELAY:-15} + ${NSYS_WIN:-8} + 5 ))
  [ "${PYSPY:-0}" = 1 ] && sleep $(( ${PYSPY_DELAY:-12} + 2 * ${PYSPY_SECS:-12} + 10 ))
  [ "$DRY" = 1 ] || { kill $sp 2>/dev/null; sleep 5; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null; }
  [ -n "$XPIDS" ] && { kill $XPIDS 2>/dev/null; sleep 5; kill -9 $XPIDS 2>/dev/null; wait $XPIDS 2>/dev/null; }   # jsrv53: instances / P / D
  if [ "${npd:-0}" = 1 ]; then
    kill $spp $spd 2>/dev/null; sleep 5; kill -9 $spp $spd 2>/dev/null; wait $spp $spd 2>/dev/null
    [ -n "${MPSD:-}" ] && { echo quit | nvidia-cuda-mps-control; sleep 2; rm -rf $MPSD; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY MPSD; }
  fi
  if [ "${NSYS:-0}" = 1 ]; then
    nsys shutdown --session=$NSS --kill none > /dev/null 2>&1
    for rep in $OUT/$arm.*.nsys-rep; do
      [ -f "$rep" ] || continue
      timeout 600 nsys export --type sqlite --force-overwrite true -o ${rep%.nsys-rep}.sqlite $rep > /dev/null 2>&1
      timeout 600 $PY $VP_DIR/pd/nsys_mech.py ${rep%.nsys-rep}.sqlite > ${rep%.nsys-rep}.mech.txt 2>&1
      echo "   nsys $(basename $rep): $(ls -la $rep | awk '{print $5}') bytes; $(head -2 ${rep%.nsys-rep}.mech.txt | tail -1 | cut -c1-150)"
      rm -f ${rep%.nsys-rep}.sqlite
    done
  fi
  grep -hoE "(Config file not found at|Using MoE kernel config from|Fallback to triton version|Down MoE config file not found)[^,]*" $SLOGS 2>/dev/null | sed "s#$HOME#~#g" | sort -u | head -4 | sed 's/^/   moecfg: /'
  cat $SLOGS 2>/dev/null | tr '\r' '\n' | grep -aE "\[vp_pdmux\] prefill launches|\[vp_slack\]|prefill-share knobs" | tail -3 | cut -c1-260 | sed 's/^/   yields: /'
  cat $SLOGS 2>/dev/null | tr '\r' '\n' | grep -a "\[vp_bwa\]" | cut -c1-260 | head -14 | sed 's/^/   bwa: /'
  [ -f $OUT/$arm.bwa.jsonl ] && $PY -c "
import json,sys,collections
w=[json.loads(l) for l in open(sys.argv[1])]; c=collections.Counter(x['rung'] for x in w)
print('   bwa windows', len(w), 'contended', sum(1 for x in w if x['cont']), 'observed', sum(1 for x in w if x['tv'] is not None and x['tl'] is not None), 'rungs', dict(c))" $OUT/$arm.bwa.jsonl
  grep -hE "vp_pdmux|vp_fa3|vp_dec_attn|Traceback|Error" $SLOGS 2>/dev/null | grep -v "error_" | cut -c1-250 | head -6 | sed 's/^/   log: /'
  # keep outputs small: generated texts are not needed for scoring
  [ "${KEEPTEXT:-0}" = 1 ] || $PY - "$OUT" "$arm" <<'EOF'
import json, glob, sys, os
for f in glob.glob(os.path.join(sys.argv[1], sys.argv[2] + ".*.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if "generated_texts" in d:
        d["generated_texts"] = [t[:64] for t in d["generated_texts"]]
        json.dump(d, open(f, "w"))
EOF
  [ "$DRY" = 1 ] || sleep 3
done
[ "$DRY" = 1 ] && { echo "== DRYRUN done (OUT $OUT removed)"; rm -rf $OUT; exit 0; }
echo "== compare $(date +%T)"; $PY $VP_DIR/pd/x3_srv_cmp.py $OUT $ARMS 2>&1 | sed 's/^/   /'
kill $SMI $CCPU 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
