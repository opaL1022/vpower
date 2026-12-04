#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:05:00
#SBATCH --no-requeue
# G3 reference table for the busy-time T (pd/MEASURE.md "G3 busy-time T"): the smoke's arm 2 server (exact env / args of 971990)
# held at the whole-card rung without pacing (VP_BWA_FIXED=pmoe), step log on (per decode step: bs + GPU ms; per prefill layer
# interval: call ntok + GPU ms). tref_drive.py sends solo prefills, a solo decode bs sweep (2048-token prompts) twice (A, B) and a
# smoke-like mixed phase; tref_tool.py builds the table from rep A and replays T on rep B and the mixed phase, plus a lower-bound
# replay of the 971990 / 971953 window logs. v2 (after 972131): 300 output tokens so steady bs = N exists, one pass with an
# even / odd window split (build / hold-out), SM axis off (the whole-card rung replays the same base graph either way; saves 41 s).
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/g3/yk25_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export DG_JIT_CACHE_DIR="$VP_DIR/dgcache" SGLANG_MOE_CONFIG_DIR=$VP_DIR/moecfg_tuned VP_DG_SMS_TABLE=1 VP_PD_ADAPT_T=5
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) reasons $RS"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS -> exit 3"; exit 3; fi
md5sum $VP_DIR/pyhook43/*.py $VP_DIR/pyhook43/*.cu | sed 's/^/   /'
( cd $VP_DIR/pyhook43 && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC vp_pace.cu -o $OUT/vp_pace.so && \
  nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_side_k.cu -o $OUT/yld_side_k.so ) > $OUT/build.log 2>&1 || { tail -10 $OUT/build.log; exit 4; }
cp $VP_DIR/yba1_971953_g0/pdmux.yaml $OUT/pdmux.yaml
PORT=$((30000 + ${SLURM_JOB_ID:-0} % 1000 * 7))
echo "== server $(date +%T)"
env PYTHONPATH=$VP_DIR/pyhook43 VP_PDMUX_FIX=1 VP_PDMUX_CTL=fixed VP_GC_LIB=$VP_DIR/vp_gc.so VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1 \
    VP_PDMUX_PGRAPH=1 VP_PDMUX_OVERLAP=1 VP_PDMUX_LOG=$OUT/ctl.csv VP_DEC_ATTN=v3 VP_DEC_ATTN_LOG=1 VP_BWA=1 VP_BWA_SMAXIS=0 \
    VP_BWA_LEAD_K=4 VP_PACE_LIB=$OUT/vp_pace.so YS_LIB=$OUT/yld_side_k.so VP_BWA_CTRL_DIR=$VP_DIR/pyhook43 VP_BWA_LOG=$OUT/bwa.jsonl \
    VP_PD_REUSECHK=1 VP_PD_ADAPT=4 VP_PD_PIPE=1 VP_PD_SJF=1 VP_PD_CHUNK=4096 VP_PD_FENCE=4 VP_PD_DEFER=1 VP_PD_ADAPT_LOG=$OUT/adapt.csv \
    VP_BWA_FIXED=pmoe VP_BWA_STEPLOG=$OUT/steplog.jsonl \
  timeout 480 $PY -m sglang.launch_server --model-path /work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8 --host 127.0.0.1 --port $PORT \
    --mem-fraction-static 0.80 --context-length 4096 --max-running-requests 256 --disable-radix-cache --chunked-prefill-size -1 \
    --enable-pdmux --pdmux-config-path $OUT/pdmux.yaml --cuda-graph-bs-prefill 128 256 384 512 640 768 896 1024 1280 1536 1792 2048 \
    2304 2560 2816 3072 3328 3584 3840 4096 4608 5120 5632 6144 6656 7168 7680 8192 8704 9216 9728 10240 10752 11264 11776 12288 \
    12800 13312 13824 14336 14848 15360 15872 16384 --page-size 256 > $OUT/server.log 2>&1 &
SP=$!
( timeout 400 $PY $VP_DIR/pyhook43/tref_drive.py $PORT /work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8 $VP_DIR/x3/x3_text_a.json $OUT/phases.json > $OUT/req.log 2>&1 & )
for i in $(seq 1 230); do
  grep -aqE "requests done" $OUT/req.log 2>/dev/null && break
  tr '\r' '\n' < $OUT/server.log | grep -aqE "Traceback" && break
  kill -0 $SP 2>/dev/null || break; sleep 2
done
sleep 3; pkill -P $SP 2>/dev/null; kill $SP 2>/dev/null; sleep 3; kill -9 $SP 2>/dev/null
echo "== server stopped $(date +%T) after ~$((i * 2)) s"; cat $OUT/req.log
tr '\r' '\n' < $OUT/server.log | grep -aE "\[vp_bwa\]|prefill CUDA graph (begin|end)|Load weight end|Traceback|Error" | cut -c1-400
echo "== table + replay $(date +%T)"; wc -l $OUT/steplog.jsonl
cd $VP_DIR/pyhook43
$PY tref_tool.py build $OUT/steplog.jsonl $OUT/phases.json $OUT/tref.json
$PY tref_tool.py replay $OUT/steplog.jsonl $OUT/phases.json $OUT/tref.json
for b in $VP_DIR/yba1_971990_g0 $VP_DIR/yba1_971953_g0; do $PY tref_tool.py bound $b/pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_kb.bwa.jsonl $OUT/tref.json 45; done
