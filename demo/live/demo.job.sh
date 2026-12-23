#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=20
#SBATCH --mem=320G
#SBATCH --exclude=25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:35:00
#SBATCH --no-requeue
# Demo v3 for the course video: B0 and L4S, one GPU each, workload d, rates 8 9.5 11, every phase started together
# (VP_BARRIER in run/bench.sh); probe.py streams the same chat request to both servers once per rate.
# No set -e / -u (HPC rule).
umask 077
R=/work/$USER/vpd/repo
module load cuda/13.0 > /dev/null 2>&1
export CUDA_HOME=${CUDA_HOME:-$(dirname $(dirname $(command -v nvcc)))}
echo "== $(hostname) $(date -Is) gpus $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,clocks_event_reasons.active,temperature.gpu --format=csv,noheader
bash $R/run/build.sh || exit 1
[ -f /work/$USER/vpd/work/prompts/x3_pool_m_k0.json ] || bash $R/run/make_prompts.sh || exit 1
echo "== prompts done $(date -Is)"
C=($(taskset -pc $$ | sed 's/.*: //' | tr ',' '\n' | while IFS=- read a b; do seq $a ${b:-$a}; done))
G=(${CUDA_VISIBLE_DEVICES//,/ })
nvidia-smi dmon -s pu -o T > /work/$USER/vpd/work/dmon.log 2>&1 & dm=$!
run() {  # run <arm> <gpu index> <port> <first cpu index>
  local i=$4
  CUDA_VISIBLE_DEVICES=${G[$2]} VP_PORT=$3 VP_CPUS_SERVER=$(IFS=,; echo "${C[*]:$i:8}") VP_CPUS_CLIENT=$(IFS=,; echo "${C[*]:$((i+8)):2}") \
    bash $R/run/bench.sh $1 d "$RATES" > /work/$USER/vpd/work/demo_$1.log 2>&1
  echo "== $1 rc=$? $(date -Is)"
}
RATES="8 9.5 11"; W=/work/$USER/vpd/work
export VP_BARRIER=$W/barrier; rm -rf $VP_BARRIER; mkdir -p $VP_BARRIER
. $R/run/config.sh
"$VP_PY" /work/$USER/vpd/probe.py $W "$RATES" > $W/probe.log 2>&1 & pp=$!
run B0 0 31000 0 & p1=$!
run L4S 1 31100 10 & p2=$!
wait $p1; wait $p2; kill $pp 2>/dev/null
kill $dm 2>/dev/null
cat /work/$USER/vpd/work/demo_B0.log /work/$USER/vpd/work/demo_L4S.log
bash $R/run/score.sh d 9.5 B0 L4S
cat $W/probe.log
echo "== done $(date -Is)"
