#!/bin/bash
#SBATCH --job-name=hcfg_pair
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00

set -euo pipefail
ROOT="$(pwd -P)"
RUN_ID="${1:?Supply the suite run ID}"
DATASET="${2:?Supply the dataset}"
FLEET="${3:?Supply the fleet}"
source "$ROOT/private.env.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export XDG_CACHE_HOME="$ROOT/control/cache"
"$DACN_PYTHON" "$ROOT/tools/manage.py" verify-package --root "$ROOT"
nvidia-smi
"$DACN_PYTHON" "$ROOT/check_environment.py" --gpu
"$DACN_PYTHON" -B -u "$ROOT/suite.py" run --root "$ROOT" --output "$ROOT/runs/$RUN_ID" \
    --dataset "$DATASET" --fleet "$FLEET" --threads "$OMP_NUM_THREADS"
