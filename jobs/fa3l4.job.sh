#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:25:00
#SBATCH --no-requeue
# fa3l4: L3, L3 + rule Q (yielding prefill FA3 only while nobody waits) and L4 on the same arrivals (docs/fa3-l4-prereg.md). Dummy weights, no profiler attached.
# Servers one after another: L3 (reps 0-3, S and Q) -> L4 (reps 0-7) -> L3 (reps 4-7). SMOKE=1: only the L4 server with one rep. No set -e / -u (HPC rule).
umask 077; T00=$(date +%s); LIMIT=${LIMIT:-1500}; STOP=$((T00 + LIMIT - 130)); SMOKE=${SMOKE:-0}
REPO="${REPO:-$HOME/vpower}"; VP_DIR="${VP_DIR:-$HOME/vp}"; VENV="${VENV:-/work/$USER/qwen-pd/envs/sglang-0.5.19-cu130}"; LIB="${LIB:-$VP_DIR/fa3np/lib}"
OUT="$VP_DIR/fa3l4/${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp" "$OUT/src" "$OUT/rate4" "$VP_DIR/cache/dg" "$VP_DIR/cache/triton"; chmod 700 "$VP_DIR/fa3l4" "$OUT"
export VP_PY=$VENV/bin/python3 VP_MODEL="${VP_MODEL:-$VP_DIR/models/Qwen3-30B-A3B-Instruct-2507-FP8}" VP_WORK=$OUT/work VP_PORT=$((20000 + SLURM_JOB_ID % 20000))
export TMPDIR=$OUT/tmp HF_HUB_OFFLINE=1 DG_JIT_CACHE_DIR=$VP_DIR/cache/dg TRITON_CACHE_DIR=$VP_DIR/cache/triton CUDA_HOME=/usr/local/cuda PATH=$VENV/bin:/usr/local/cuda/bin:$PATH
cp -p $REPO/src/pd/{fa3np_load.py,fa3l4_an.py} $REPO/docs/fa3-l4-prereg.md $REPO/run/serve.sh $OUT/src/; cp -p $REPO/src/pyhook41n/sitecustomize.py $OUT/src/pyhook41n.py; cp -p $REPO/src/pyhook45/sitecustomize.py $OUT/src/pyhook45.py; cp -p "$0" $OUT/src/job.sh; ( cd $OUT/src && md5sum * | sed 's/^/   /' )
G=${CUDA_VISIBLE_DEVICES:-0}; RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) reasons $RS repo $(git -C $REPO rev-parse --short HEAD) dirty $(git -C $REPO status --porcelain | wc -l) smoke $SMOKE limit $LIMIT s"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS -> exit 3"; exit 3; fi
[ "$(md5sum < $LIB/fa3_B.so | cut -c1-8) $(md5sum < $LIB/fa3_N.so | cut -c1-8)" = "03f10549 21a467a2" ] || { echo "FA3 libs are not the ones checked in job 1148677"; exit 4; }
bash $REPO/run/build.sh || exit 4
SHM=$(mktemp -d /dev/shm/vpXXXXXXXX) && chmod 700 $SHM || exit 4; CTL=$SHM/ctl; head -c 32 /dev/zero > $CTL; trap 'rm -rf "$SHM"' EXIT
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,utilization.gpu,clocks_event_reasons.active --format=csv,noheader,nounits -lms 200 > $OUT/gpu.csv 2>&1 & SMI=$!
SP=""
finish() { [ -n "$SP" ] || return; kill $SP 2>/dev/null; pkill -u $USER -f "launch_server.*--port $VP_PORT" 2>/dev/null; sleep 6; pkill -9 -u $USER -f "launch_server.*--port $VP_PORT" 2>/dev/null; kill -9 -- -$SP 2>/dev/null; wait $SP 2>/dev/null; SP=""; echo "== server stopped $(date +%T); tracebacks $(grep -c Traceback $VP_OUT/server.log)"; }
fail() { echo "FAIL: $1"; tail -${2:-5} $VP_OUT/server.log | cut -c1-300; finish; kill $SMI 2>/dev/null; chmod -R go-rwx $OUT; exit 5; }
start() {  # start <dir name> <L3|L4>
  export VP_OUT=$OUT/$1; mkdir -p $VP_OUT; printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > $VP_OUT/pdmux.yaml   # same file serve.sh writes when it starts a server
  local C; C=$(bash $REPO/run/serve.sh $2 c --print) || exit 4
  C="${C%%--cuda-graph-bs-prefill*}--cuda-graph-bs-prefill 512 1024 2048 3072 4096 6144 8192 12288 16384 --load-format dummy"
  if [ $2 = L3 ]; then C="${C/src\/pyhook41 /src/pyhook41n }"; C="env VP_FA3N_CTL=$CTL VP_FA3N_LIB=$LIB VP_FA3N_WAIT_MS=300 ${C#env }"; case "$C" in *pyhook41n*) ;; *) echo "hook not set"; exit 4 ;; esac
  else case "$C" in *VP_BWA=1*pyhook45*) ;; *) echo "L4 hook not set"; exit 4 ;; esac; fi
  echo "$C" | sed "s#$HOME#~#g; s#$USER#<user>#g" > $VP_OUT/cmd.txt
  head -c 32 /dev/zero | dd of=$CTL conv=notrunc 2>/dev/null
  eval "setsid $C" > $VP_OUT/server.log 2>&1 & SP=$!
  local ok=0 T0=$SECONDS
  while [ $((SECONDS - T0)) -lt 420 ]; do
    curl -s -m 2 http://127.0.0.1:$VP_PORT/health > /dev/null && { ok=1; break; }
    kill -0 $SP 2>/dev/null || pgrep -u $USER -f "launch_server.*--port $VP_PORT" > /dev/null || break
    sleep 2
  done
  echo "== server $1 ($2) ok=$ok after $((SECONDS - T0)) s, $(date +%T)"; [ $ok = 1 ] || fail "server $1 did not start" 40
}
L="$VP_PY $OUT/src/fa3np_load.py $VP_PORT $CTL"; export FA3_SEED0=200
l3() {  # l3 <dir name> <first rep> <reps>
  start $1 L3; grep -q "\[vp_fa3n\] prefill FA3 switch installed" $VP_OUT/server.log || fail "FA3 switch not installed"
  for a in S Q; do timeout 60 $L $VP_OUT block warm_$a $a 9 8192 64 12 0; done | tee $VP_OUT/warm.txt
  { grep -q "NOT PURE" $VP_OUT/warm.txt || [ $(grep -c "ok 12/12" $VP_OUT/warm.txt) != 2 ]; } && fail "an arm did not take effect"
  FA3_ARMS=S,Q FA3_REP0=$2 timeout 700 $L $OUT/rate4 ab $3 8192 256 120 4 $STOP; echo "   rc=$?"; finish
}
l4() {  # l4 <reps>    warm-up, solo, SLO file, load: the order of run/bench.sh
  start l4 L4; grep -q "\[vp_bwa\] installed" $VP_OUT/server.log || fail "controller not installed"
  timeout 60 $L $VP_OUT block warm_L4 L4 9 8192 64 12 0 | tee $VP_OUT/warm.txt; grep -q "ok 12/12" $VP_OUT/warm.txt || fail "warm-up"
  timeout 60 $L $VP_OUT solo 8 8192 256; echo '{"ttft_ms": 1090.0, "tpot_ms": 28.2, "src": "scoring targets"}' > $VP_OUT/L4.slo.json
  for _ in $(seq 24); do grep -q "SLO from" $VP_OUT/server.log && break; sleep 0.5; done; grep -q "SLO from scoring targets" $VP_OUT/server.log || fail "SLO file not loaded"
  FA3_ARMS=L4 timeout 700 $L $OUT/rate4 ab $1 8192 256 120 4 $STOP; echo "   rc=$?"
  grep "\[vp_bwa\]" $VP_OUT/server.log | grep -vE "windows [0-9]+, observed|per-length" | sed "s#$HOME#~#g" | sort | uniq -c | cut -c1-260 | head -40; finish
}
if [ "$SMOKE" = 1 ]; then l4 1; else l3 l3a 0 4; l4 8; l3 l3b 4 4; fi
kill $SMI 2>/dev/null
$VP_PY $OUT/src/fa3l4_an.py $OUT $([ "$SMOKE" = 1 ] && echo smoke) 2>&1 | tee $OUT/an.txt
chmod -R go-rwx $OUT; rm -rf $OUT/tmp; du -sh $OUT; echo "== done $(date -Is) after $(( $(date +%s) - T00 )) s"
