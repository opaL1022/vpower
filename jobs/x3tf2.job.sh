#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn[101-177]
#SBATCH --time=00:29:00
#SBATCH --no-requeue
# X3 (cont. 5) teacher-forced decode logits: FA3 (generate) / FA3 rerun / v3 (pyhook10) / FlashInfer decode, same token
# stream, prefill FA3 in all; then x3_tf_cmp.py. (health check = health2.py, load clock recorded only)
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
TAG="${TAG:-x3tf}"; KEEPTEXT=${KEEPTEXT:-1}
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
esac
PORT=$((31000 + RANDOM % 2000))
echo "== node $(hostname) $(date -Is) port $PORT model $M wl=$WL in=$IN out=$OL arms=$ARMS rates=$RATES nreq=${NREQ:-1000} moecfg=${MOECFG:-default}"
RS=$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
H=$(timeout 200 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1); GM=$(echo "$H" | cut -d, -f5); CK=$(echo "$H" | cut -d, -f6)
REF=$(awk -F, -v n="$(hostname)" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1); [ -z "$REF" ] && REF=1.394
echo "== health2: $H  (idx,reasons,temp,power,gemm_ms,load_mhz,load_reasons)  ref_ms $REF"
[ "$(awk -v g="$GM" -v r="$REF" 'BEGIN{print (g!="" && g<=r*1.05)?1:0}')" = 1 ] || { echo "HEALTH FAIL: GEMM $GM vs $REF"; exit 3; }
# record-only: a 60 s bf16 GEMM burn power-caps every node at ~1,440-1,470 MHz (0x4), so the 1,850 MHz rule cannot be
# applied to this load (same decision as pack5.job.sh); set MIN_LOAD_MHZ to enforce a threshold.
[ "${CK:-0}" -ge "${MIN_LOAD_MHZ:-0}" ] || { echo "HEALTH FAIL: 60 s load clock ${CK} MHz < ${MIN_LOAD_MHZ}"; exit 3; }
echo "   60 s load clock ${CK} MHz (record only)"
TFA="--model-path $M --page-size 256 --mem-fraction-static 0.80 --context-length 4096 --disable-radix-cache --batch-size 64 --tf-out $OUT/tf --tf-text $VP_DIR/x3/x3_textset.json --tf-steps ${TFSTEPS:-32}"
run_tf() {  # run_tf <tag> <env...> -- <extra args>
  local tag=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "== tf $tag $(date +%T)"
  env "${envs[@]}" timeout 600 $PY $VP_DIR/pd/x3_tf.py $TFA --tf-tag $tag "$@" > $OUT/tf_$tag.log 2>&1
  echo "   rc=$? $(grep -hE "x3_tf |Traceback|Error|vp_dec_attn\] (installed|calls|fallback)" $OUT/tf_$tag.log | tail -4 | tr '\n' ' ' | cut -c1-300)"
}
echo "== build x3_v6.so $(date +%T)"
( cd $VP_DIR/pd && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -lcuda -o $OUT/x3_v6.so > $OUT/v6_build.log 2>&1 ); echo "   rc=$?"
VP_V6_LIB=$OUT/x3_v6.so PYTHONPATH=$VP_DIR/pd timeout 300 $PY $VP_DIR/pd/x3_v6_test.py > $OUT/v6_test.log 2>&1 || { echo "v6 kernel gate failed"; tail -5 $OUT/v6_test.log; exit 4; }
tail -1 $OUT/v6_test.log | sed 's/^/   /'
run_tf fa3 X=1 -- --attention-backend fa3 --tf-gen
[ "${DO_FA3R:-0}" = 1 ] && run_tf fa3r X=1 -- --attention-backend fa3
run_tf v3 PYTHONPATH=${HOOKDIR:-$VP_DIR/pyhook10} VP_DEC_ATTN=v3 VP_DEC_ATTN_LOG=1 -- --attention-backend fa3
run_tf v6 PYTHONPATH=${HOOKDIR:-$VP_DIR/pyhook10} VP_DEC_ATTN=v6 VP_DEC_ATTN_LOG=1 VP_V6_LIB=$OUT/x3_v6.so -- --attention-backend fa3
run_tf fi X=1 -- --prefill-attention-backend fa3 --decode-attention-backend flashinfer
echo "== compare $(date +%T)"; $PY $VP_DIR/pd/x3_tf_cmp.py $OUT/tf 2>&1 | sed 's/^/   /'
rm -f $OUT/tf/*.decode.pt $OUT/tf/*.prefill.pt
kill $SMI 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
