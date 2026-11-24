#!/bin/bash
# xub.job.sh -- pd_dyn upper bound (graph harness x3_graphpd2.py, no SGLang, handoff cost 0). For decode bs in XBS:
#   partition 24/108: (A) dec24 alone, pre108 alone, dec24+pre108; (C) dec132 alone, pre132 alone;
#                     (B) dec132hi + pre132lo (pd_prio style: whole GPU, decode high priority)
#   partition 40/92 : (A) dec40 alone, pre92 alone, dec40+pre92
# decode ctx X3P_CTX (default 2176 = (a) input 2048 + half of the 256 output), prefill chunk 2048.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/${TAG:-xub}_${SLURM_JOB_ID}${SUBID:-}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x3
export VP_X3_MOECFG=${VP_X3_MOECFG:-$VP_DIR/moetune_gc8b/M128.json} VP_BURN_LIB=$VP_DIR/pd/x3_burn.so
export X3P_SECS=${X3P_SECS:-10} X3P_CTX=${X3P_CTX:-2176}
echo "== node $(hostname) $(date -Is) gpu ${CUDA_VISIBLE_DEVICES:-0} bs ${XBS:-32 48 64} ctx $X3P_CTX"
for bs in ${XBS:-32 48 64}; do
  echo "== bs $bs partition 24/108 $(date +%T)"
  X3P_BS=$bs X3P_DEC_G=0,1,2 X3P_PRE_G=3,R X3G_ARMS="A_dec:dec48;A_pre:pre84;A_both:dec48+pre84;C_dec:dec132;C_pre:pre132;B_both:dec132hi+pre132lo;A_both2:dec48+pre84" \
    timeout 600 $PY $VP_DIR/pd/x3_graphpd2.py > $OUT/xub_bs${bs}_24.log 2>&1
  echo "   rc=$?"; grep -E "^green|^arm,|Traceback|Error" $OUT/xub_bs${bs}_24.log | cut -c1-330 | sed 's/^/   /'
  echo "== bs $bs partition 40/92 $(date +%T)"
  X3P_BS=$bs X3P_DEC_G=0,1,2,3,4 X3P_PRE_G=5,R X3G_ARMS="A_dec:dec48;A_pre:pre84;A_both:dec48+pre84" \
    timeout 600 $PY $VP_DIR/pd/x3_graphpd2.py > $OUT/xub_bs${bs}_40.log 2>&1
  echo "   rc=$?"; grep -E "^green|^arm,|Traceback|Error" $OUT/xub_bs${bs}_40.log | cut -c1-330 | sed 's/^/   /'
done
echo "== done $(date +%T)"
