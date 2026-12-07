#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=2
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
# P2 section 50: prefill all-reduce microbench for the D-CA cap / NCCL CTA bound (src/pd/p_ar_bench.py, staged as $VP_DIR/pd/).
# One process launch per config (NCCL reads its env at communicator init). Every config runs with NCCL_CGA_CLUSTER_SIZE=1 (the
# shipped _cg1 setting) and NCCL_DEBUG=INFO SUBSYS=ENV,INIT so the channel count of every communicator is logged.
#   ca        SGLang CA v2 as P uses it today (> 16 MiB: the NCCL fallback P takes)        tokens 256..16384
#   n0 / n24  NCCL default CTAs / NCCL_MAX_CTAS=24 (the chosen bound), ABBA: n0 n24 n24 n0   tokens 256..16384
#   n16 n8    information only: slope below the chosen bound                               tokens 256..16384
#   cad cad108  information only: CA at decode sizes, default grid vs the D cap 108          tokens 1..256
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
BENCH=${PARB:-$VP_DIR/pd/p_ar_bench.py}
OUT=$VP_DIR/mgparb_${SLURM_JOB_ID:-x}; mkdir -p $OUT && chmod 700 $OUT; export TMPDIR=$OUT/tmp; mkdir -p $TMPDIR
echo "== mg_parb $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $BENCH | sed "s#$HOME#~#g; s/^/   /"
nvidia-smi --query-gpu=index,clocks_event_reasons.active,temperature.gpu,power.draw --format=csv,noheader | sed 's/^/   idle: /'
for RS in $(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader); do
  if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
done
DEC="1 8 32 64 128 256"
CG="NCCL_CGA_CLUSTER_SIZE=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ENV,INIT"
run() {  # run <tag> <path> <env...>
  local tag=$1 path=$2; shift 2
  env $CG "$@" timeout 120 $PY $BENCH $tag $path $OUT/parb.jsonl > $OUT/$tag.log 2> $OUT/$tag.err
  echo "   $tag rc=$? $(date +%T) $(grep -ahoE "[0-9]+ coll channels|Max CTAs[a-z ]*[0-9]+|NCCL_MAX_CTAS set by environment to [0-9]+" $OUT/$tag.err | sort | uniq -c | tr '\n' ' ')"
}
run ca     ca
run n0a    nccl
run n24a   nccl NCCL_MAX_CTAS=24
run n24b   nccl NCCL_MAX_CTAS=24
run n0b    nccl
run n16    nccl NCCL_MAX_CTAS=16
run n8     nccl NCCL_MAX_CTAS=8
run cad    ca PARB_TOKENS="$DEC"
run cad108 ca PARB_TOKENS="$DEC" PARB_CA_MAXBLK=108
echo "== summary (us_med eager | graph; taken path; grid of the collective kernel)"
$PY - $OUT/parb.jsonl <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
key = {}
for r in rows:
    key.setdefault((r["tag"], r["tokens"]), {})[r["mode"]] = r
for (tag, n), d in key.items():
    e, g = d.get("eager", {}), d.get("graph", {})
    gr = ";".join(f'{k[:40]} {v.get("grid")}x{v.get("block")}' if isinstance(v, dict) else f"{k} {v}"
                  for k, v in (d.get("grid", {}).get("grids") or {}).items())
    print(f'   {tag:7s} {n:6d} tok  eager {e.get("us_med")} ({e.get("taken")}, ok {e.get("correct")})  graph {g.get("us_med")} '
          f'({g.get("taken")}, ok {g.get("correct")})  grids {gr}')
EOF
rm -rf $OUT/tmp
echo "== mg_parb done $(date -Is)"
