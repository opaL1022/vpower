#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010
#SBATCH --time=00:29:00
#SBATCH --no-requeue
# X3 (cont.): build FA3 variants (x3fb.job.sh body) then time them (x3fk.job.sh body, incl. GPU health check) in one job.
# env: VARIANTS (build) TAGS (time) NCU_TAGS
VP_DIR="${VP_DIR:-/work/$USER/vp}"
bash $VP_DIR/x3fb.job.sh
bash $VP_DIR/x3fk.job.sh
