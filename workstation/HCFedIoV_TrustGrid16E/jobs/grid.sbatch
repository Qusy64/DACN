#!/bin/bash
#SBATCH --job-name=trust_grid16E
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=logs/grid_%j.out
#SBATCH --error=logs/grid_%j.err
# Tier-16 Trust-IoV grid: 180 harness runs (validation split only), 4 worker processes sharing one 2g.35gb slice.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?run through submit.sh}"
cd "$ROOT"
source "$ROOT/private.env.sh"
: "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$ROOT/control/matplotlib" XDG_CACHE_HOME="$ROOT/control/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
nvidia-smi
"$DACN_PYTHON" "$ROOT/check_gpu.py"
"$DACN_PYTHON" "$ROOT/grid_runner.py" --jobs grid/jobs.json --results results --workers 4 --threads 2 --device cuda
