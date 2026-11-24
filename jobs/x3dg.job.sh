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
# X3 microbench B: DeepGEMM set_num_sms sweep on Qwen3-30B-A3B qkv_proj / o_proj (48 layers, whole GPU, real weights),
# M = 16 .. 8192 (powers of two plus serving chunk sizes), num_sms = default / 132 / 128 / 120 / 112 / 104 (pdm.py --vp-mode dgsms).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x3dg_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
BIN=${X3BIN:-$VP_DIR/pd/x3bw2}
NODE=$(hostname)
echo "== node $NODE $(date -Is) bin $BIN"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
H=$(timeout 200 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
GM=$(echo "$H" | cut -d, -f5); CK=$(echo "$H" | cut -d, -f6)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health2: $H  ref_ms $REF  (60 s load clock ${CK} MHz, record only: every node power-caps ~1,450 MHz under this load)"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
echo "$(date +%F),$NODE,$G,$RS,,,${GM},$REF,$OK,$SLURM_JOB_ID,$CK" >> $OUT/node_health_row.csv
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export DG_JIT_CACHE_DIR="$VP_DIR/dgcache" VP_DG_SMS=${VP_DG_SMS:-132,128,120,112,104}
M=/work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8
SA="--model-path $M --mem-fraction-static 0.85 --context-length 8192 --max-running-requests 512 --disable-prefill-cuda-graph --batch-size 64 --log-level warning"
echo "== pdm dgsms $(date +%T) num_sms $VP_DG_SMS"
timeout 1300 $PY $VP_DIR/pd/pdm.py $SA --vp-mode dgsms --vp-out $OUT --vp-n ${DG_N:-16,32,64,128,256,512,1024,1536,2048,3072,4096,6144,8192} --vp-reps 7 --vp-bs 64 --vp-ctx 64 > $OUT/pdm.stdout 2>&1
echo "   rc=$?"; grep -E "model loaded|num_sms|dgsms|Error|Traceback" $OUT/pdm.stdout | cut -c1-250 | head -20 | sed 's/^/   /'
kill $SMI 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
