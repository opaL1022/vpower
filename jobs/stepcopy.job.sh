#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
# stepcopy: do same-GPU copies on the serving decode stream wait behind prefill kernels? (docs/step-copy-prereg.md)
# L3 server with dummy weights under an nsys session; one 4 s window per load. No set -e / -u (HPC rule).
umask 077
REPO="${REPO:-$HOME/vpower}"; VP_DIR="${VP_DIR:-$HOME/vp}"; VENV="${VENV:-/work/$USER/qwen-pd/envs/sglang-0.5.19-cu130}"
OUT="$VP_DIR/stepcopy/${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp" "$OUT/src" "$VP_DIR/cache/dg" "$VP_DIR/cache/triton"; chmod 700 "$OUT"
export VP_PY=$VENV/bin/python3 VP_MODEL="${VP_MODEL:-$VP_DIR/models/Qwen3-30B-A3B-Instruct-2507-FP8}" VP_WORK=$OUT/work VP_OUT=$OUT VP_PORT=$((20000 + SLURM_JOB_ID % 20000))
export TMPDIR=$OUT/tmp HF_HUB_OFFLINE=1 DG_JIT_CACHE_DIR=$VP_DIR/cache/dg TRITON_CACHE_DIR=$VP_DIR/cache/triton CUDA_HOME=/usr/local/cuda PATH=$VENV/bin:/usr/local/cuda/bin:$PATH
cp -p $REPO/src/pd/stepcopy_an.py $REPO/src/pd/stepcopy_load.py $REPO/docs/step-copy-prereg.md $REPO/run/serve.sh $REPO/src/pyhook41/sitecustomize.py $OUT/src/; cp -p "$0" $OUT/src/job.sh; ( cd $OUT/src && md5sum * | sed 's/^/   /' )
G=${CUDA_VISIBLE_DEVICES:-0}; RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) reasons $RS repo $(git -C $REPO rev-parse --short HEAD) dirty $(git -C $REPO status --porcelain | wc -l)"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS -> exit 3"; exit 3; fi
bash $REPO/run/build.sh || exit 4
printf 'sm_group_num: 3\nmanual_divisions:\n  - [68, 64, 0]\n' > $OUT/pdmux.yaml      # same file serve.sh writes when it starts a server
CMD=$(bash $REPO/run/serve.sh L3 c --print) || exit 4
CMD="${CMD%%--cuda-graph-bs-prefill*}--cuda-graph-bs-prefill 512 1024 2048 3072 4096 6144 8192 12288 16384 --load-format dummy"
echo "$CMD" | sed "s#$HOME#~#g; s#$USER#<user>#g" > $OUT/cmd.txt
S=vpsc$SLURM_JOB_ID
eval "nsys launch --session-new=$S --trace=cuda --cuda-graph-trace=node --wait=all $CMD" > $OUT/server.log 2>&1 & SP=$!
finish() { kill $SP 2>/dev/null; sleep 5; nsys shutdown --session=$S --kill sigkill > /dev/null 2>&1; pkill -9 -u $USER -f "launch_server.*--port $VP_PORT" 2>/dev/null; wait $SP 2>/dev/null; }
ok=0; T0=$SECONDS
while [ $((SECONDS - T0)) -lt 540 ]; do
  curl -s -m 2 http://127.0.0.1:$VP_PORT/health > /dev/null && { ok=1; break; }
  kill -0 $SP 2>/dev/null || pgrep -u $USER -f "launch_server.*--port $VP_PORT" > /dev/null || break
  sleep 3
done
echo "== server ok=$ok after $((SECONDS - T0)) s"; grep -E "\[vp_(pdmux|pgraph|dec_attn)\]" $OUT/server.log | sort | uniq -c | cut -c1-200 | head -12
[ $ok = 1 ] || { tail -40 $OUT/server.log | cut -c1-300; finish; exit 5; }
bench() { timeout 200 $VP_PY $OUT/src/stepcopy_load.py $VP_PORT $2 256 $3 $4 $OUT/$1.json > $OUT/$1.load.log 2>&1; echo "   $1 rc=$? $(tail -1 $OUT/$1.load.log | cut -c1-260)"; }   # <name> <input len> <requests> <rate>
window() {  # window <name>: 4 s of steady state
  sleep 16; nsys start --session=$S -o $OUT/$1 > $OUT/$1.nsys.log 2>&1; sleep 4; nsys stop --session=$S >> $OUT/$1.nsys.log 2>&1; echo "   window $1 stopped $(date +%T)"
}
echo "== warm $(date +%T)"; bench warm 2048 48 inf
for L in "p2048 2048 420 14" "p8192 8192 120 4"; do set -- $L; echo "== $L $(date +%T)"; bench $1 $2 $3 $4 & BP=$!; window $1; wait $BP; done
finish; echo "== server stopped $(date +%T); tracebacks $(grep -c Traceback $OUT/server.log)"
for n in p2048 p8192; do
  timeout 150 nsys export --type sqlite --force-overwrite true -o $OUT/$n.sqlite $OUT/$n.nsys-rep > $OUT/$n.export.log 2>&1; echo "== $n export rc=$? $(du -h $OUT/$n.nsys-rep 2>/dev/null | cut -f1)"
  $VP_PY $OUT/src/stepcopy_an.py $OUT/$n.sqlite 2>&1 | tee $OUT/$n.an.txt
done
chmod -R go-rwx $OUT; rm -rf $OUT/tmp; du -sh $OUT; echo "== done $(date -Is)"
