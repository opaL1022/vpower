#!/bin/bash
# xint.job.sh -- interference split with x3_graphpd.py (graph-captured decode / prefill layers on their own green
# contexts, no SGLang): for each decode partition size in XCFG ("40 48 64"), decode = the first N/8 GPC-aware 8-SM
# groups, prefill = the rest + remainder. Arms per config (X3P_SECS each, nvidia-smi power / SM clock every 100 ms):
#   pre  = prefill alone on its partition                     (reference)
#   dec  = decode alone on its partition                      (decode's own power / step time)
#   both = decode + prefill                                   (the serving situation: total slowdown of prefill)
#   burn = register-only MMA loop on the decode partition     (power only, no memory traffic)
#   pre+burn                                                  (prefill slowdown from power / clock alone)
#   strm = streaming read on the decode partition             (HBM / L2 bandwidth, little power)
#   pre+strm                                                  (prefill slowdown from bandwidth alone)
# run under pack5.job.sh (health check, 1 GPU per line).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/${TAG:-xint}_${SLURM_JOB_ID}${SUBID:-}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x3
export VP_X3_MOECFG=${VP_X3_MOECFG:-$VP_DIR/moetune_gc8b/M128.json} VP_BURN_LIB=$VP_DIR/pd/x3_burn.so
export X3P_SECS=${X3P_SECS:-12}
echo "== node $(hostname) $(date -Is) gpu ${CUDA_VISIBLE_DEVICES:-0} cfg ${XCFG:-40 48 64}"
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=name,power.limit,clocks.max.sm --format=csv,noheader
ARMS="pre:pre84;dec:dec48;both:dec48+pre84;burn:burn48;pre+burn:pre84+burn48;strm:stream48;pre+strm:pre84+stream48;pre_again:pre84;both_again:dec48+pre84"
for n in ${XCFG:-40 48 64}; do
  k=$((n / 8)); dg=$(seq -s, 0 $((k - 1))); pg="$k,R"
  echo "== cfg decode $n SM: X3P_DEC_G=$dg X3P_PRE_G=$pg $(date +%T)"
  X3P_DEC_G=$dg X3P_PRE_G=$pg X3G_ARMS="$ARMS" timeout 900 $PY $VP_DIR/pd/x3_graphpd.py > $OUT/x3g_dec$n.log 2>&1
  echo "   rc=$?"; grep -E "^green contexts|^captured|^arm,|Traceback|Error" $OUT/x3g_dec$n.log | cut -c1-400 | sed 's/^/   /'
done
echo "== done $(date +%T)"
