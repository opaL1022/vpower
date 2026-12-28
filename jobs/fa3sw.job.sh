#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
# fa3sw: choose the prefill FA3 build per call from the waiting queue (docs/fa3-switch-prereg.md). One L3 server (dummy weights, no profiler attached);
# arms S, N, Q, W switched between blocks: 4 reps at 4 req/s (judged), then 2 reps at 3.5 req/s (record only). No set -e / -u (HPC rule).
umask 077; T00=$(date +%s)
REPO="${REPO:-$HOME/vpower}"; VP_DIR="${VP_DIR:-$HOME/vp}"; VENV="${VENV:-/work/$USER/qwen-pd/envs/sglang-0.5.19-cu130}"; LIB="${LIB:-$VP_DIR/fa3np/lib}"
OUT="$VP_DIR/fa3sw/${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp" "$OUT/src" "$OUT/rate4" "$OUT/rate35" "$VP_DIR/cache/dg" "$VP_DIR/cache/triton"; chmod 700 "$VP_DIR/fa3sw" "$OUT"
export VP_PY=$VENV/bin/python3 VP_MODEL="${VP_MODEL:-$VP_DIR/models/Qwen3-30B-A3B-Instruct-2507-FP8}" VP_WORK=$OUT/work VP_OUT=$OUT VP_PORT=$((20000 + SLURM_JOB_ID % 20000))
export TMPDIR=$OUT/tmp HF_HUB_OFFLINE=1 DG_JIT_CACHE_DIR=$VP_DIR/cache/dg TRITON_CACHE_DIR=$VP_DIR/cache/triton CUDA_HOME=/usr/local/cuda PATH=$VENV/bin:/usr/local/cuda/bin:$PATH
cp -p $REPO/src/pd/{fa3np_load.py,fa3np_check.py,fa3sw_an.py} $REPO/docs/fa3-switch-prereg.md $REPO/run/serve.sh $REPO/src/pyhook41n/sitecustomize.py $OUT/src/; cp -p "$0" $OUT/src/job.sh; ( cd $OUT/src && md5sum * | sed 's/^/   /' ); ( cd $LIB && md5sum fa3_*.so | sed 's/^/   /' )
G=${CUDA_VISIBLE_DEVICES:-0}; RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) reasons $RS repo $(git -C $REPO rev-parse --short HEAD) dirty $(git -C $REPO status --porcelain | wc -l)"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS -> exit 3"; exit 3; fi
[ -s $LIB/fa3_B.so ] && [ -s $LIB/fa3_N.so ] || { echo "libs missing"; exit 4; }
bash $REPO/run/build.sh || exit 4
echo "== check $(date +%T)"; timeout 150 $VP_PY $OUT/src/fa3np_check.py $LIB 2>&1 | grep -v USDT > $OUT/check.txt; grep -E "8192|CHECK|Error" $OUT/check.txt | cut -c1-200; grep -q "CHECK OK" $OUT/check.txt || exit 6
SHM=$(mktemp -d /dev/shm/vpXXXXXXXX) && chmod 700 $SHM || exit 4; CTL=$SHM/ctl; head -c 32 /dev/zero > $CTL; trap 'rm -rf "$SHM"' EXIT
printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > $OUT/pdmux.yaml      # same file serve.sh writes when it starts a server
CMD=$(bash $REPO/run/serve.sh L3 c --print) || exit 4
CMD="${CMD%%--cuda-graph-bs-prefill*}--cuda-graph-bs-prefill 512 1024 2048 3072 4096 6144 8192 12288 16384 --load-format dummy"
CMD="${CMD/src\/pyhook41 /src/pyhook41n }"; CMD="env VP_FA3N_CTL=$CTL VP_FA3N_LIB=$LIB VP_FA3N_WAIT_MS=300 ${CMD#env }"; case "$CMD" in *pyhook41n*) ;; *) echo "hook not set"; exit 4 ;; esac
echo "$CMD" | sed "s#$HOME#~#g; s#$USER#<user>#g" > $OUT/cmd.txt
eval "setsid $CMD" > $OUT/server.log 2>&1 & SP=$!
finish() { kill $SP 2>/dev/null; pkill -u $USER -f "launch_server.*--port $VP_PORT" 2>/dev/null; sleep 6; pkill -9 -u $USER -f "launch_server.*--port $VP_PORT" 2>/dev/null; kill -9 -- -$SP 2>/dev/null; wait $SP 2>/dev/null; }
ok=0; T0=$SECONDS
while [ $((SECONDS - T0)) -lt 420 ]; do
  curl -s -m 2 http://127.0.0.1:$VP_PORT/health > /dev/null && { ok=1; break; }
  kill -0 $SP 2>/dev/null || pgrep -u $USER -f "launch_server.*--port $VP_PORT" > /dev/null || break
  sleep 3
done
echo "== server ok=$ok after $((SECONDS - T0)) s"
[ $ok = 1 ] && grep -q "\[vp_fa3n\] prefill FA3 switch installed" $OUT/server.log || { tail -40 $OUT/server.log | cut -c1-300; finish; exit 5; }
L="$VP_PY $OUT/src/fa3np_load.py $VP_PORT $CTL"; export FA3_ARMS=S,N,Q,W
echo "== warm $(date +%T)"; for a in S N Q W; do timeout 100 $L $OUT block warm_$a $a 9 8192 64 12 0; done | tee $OUT/warm.txt; grep "\[vp_fa3n\]" $OUT/server.log | sort | uniq -c | cut -c1-200
if grep -q "NOT PURE" $OUT/warm.txt || [ $(grep -c "ok 12/12" $OUT/warm.txt) != 4 ]; then echo "WARM FAIL: an arm did not take effect -> stop"; finish; exit 7; fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,utilization.gpu,clocks_event_reasons.active --format=csv,noheader,nounits -lms 200 > $OUT/gpu.csv 2>&1 & SMI=$!
echo "== 4 req/s $(date +%T)"; timeout 900 $L $OUT/rate4 ab 4 8192 256 120 4 $((T00 + 1080)); echo "   rc=$?"
echo "== 3.5 req/s $(date +%T)"; timeout 450 $L $OUT/rate35 ab 2 8192 256 105 3.5 $((T00 + 1080)); echo "   rc=$?"
kill $SMI 2>/dev/null; finish; echo "== server stopped $(date +%T); tracebacks $(grep -c Traceback $OUT/server.log)"
$VP_PY $OUT/src/fa3sw_an.py $OUT 2>&1 | tee $OUT/an.txt
chmod -R go-rwx $OUT; rm -rf $OUT/tmp; du -sh $OUT; echo "== done $(date -Is)"
