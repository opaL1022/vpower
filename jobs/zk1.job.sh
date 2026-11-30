#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn009,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH -J zk1
# A4 gate 1 (2026-12-01): MoE-only, decode 40 SM (fused_moe M=128, real topk) || prefill 92 SM (fused_moe M=2048) = S,
# vs ONE fused_moe over prefill+decode rows on 132 SM = M (weights read once). x3_graphpd.py X3G_MOE_ONLY=1; 3 interleaved reps.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/zk1_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
NODE=$(hostname)
echo "== node $NODE $(date -Is)"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
H=$(timeout 200 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
GM=$(echo "$H" | cut -d, -f5); CK=$(echo "$H" | cut -d, -f6)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health2: $H  ref_ms $REF"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
echo "$(date +%F),$NODE,$G,$RS,,,${GM},$REF,$OK,$SLURM_JOB_ID,$CK" >> $OUT/node_health_row.csv
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
export VP_GC_LIB=$VP_DIR/vp_gc.so VP_BURN_LIB=$VP_DIR/pd/x3_burn.so HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x3
export VP_X3_MOECFG=$VP_DIR/moetune_gc8b/M128.json X3P_DEC_G=0,1,2,3,4 X3G_MOE_ONLY=1 X3P_SECS=${SECS:-8}
A1="dec40:dec48;pre92:pre84;S:dec48+pre84;dec132:dec132;pre132:pre132;M:mix132"
echo "== moe-only S/M arms x3 $(date +%T)"
X3P_PRE_G=5,R X3G_ARMS="$A1;$A1;$A1" timeout 900 $PY $VP_DIR/pd/x3_graphpd.py > $OUT/x3g_moe.log 2>&1
echo "   rc=$?"; grep -E "^arm|captured|green|experts|Traceback|Error" $OUT/x3g_moe.log | sed 's/^/   /' | cut -c1-330
kill $SMI 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
