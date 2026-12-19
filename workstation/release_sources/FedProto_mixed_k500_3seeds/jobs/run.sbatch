#!/bin/bash
#SBATCH --job-name=fedproto_k500
#SBATCH --partition=small
#SBATCH --gres=gpu:1g.18gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=72:00:00

set -euo pipefail
ROOT="$(pwd -P)"
RUN_ID="${1:?Supply the suite run ID}"
source "$ROOT/private.env.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export XDG_CACHE_HOME="$ROOT/control/cache"
"$DACN_PYTHON" "$ROOT/tools/manage.py" verify-package --root "$ROOT"
nvidia-smi
"$DACN_PYTHON" "$ROOT/check_environment.py" --gpu
"$DACN_PYTHON" -B -u "$ROOT/suite.py" run --root "$ROOT" --output "$ROOT/runs/$RUN_ID" --threads "$OMP_NUM_THREADS"
