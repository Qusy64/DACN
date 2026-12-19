#!/bin/bash
# Prepared resource estimate: small MIG, 4 CPUs, 16G RAM, 36h default; coordinator selects the backbone wall time.
#SBATCH --job-name=cafedcl_s2042
#SBATCH --partition=small
#SBATCH --gres=gpu:1g.18gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=36:00:00

set -euo pipefail
ROOT="$(pwd -P)"
test -f "$ROOT/run_case.py"
: "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$ROOT/control/matplotlib"
export XDG_CACHE_HOME="$ROOT/control/cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
# The suite coordinator uses this verified prefix when creating its job script.
RUN_ID="$1"
"$DACN_PYTHON" -u "$ROOT/runs/$RUN_ID/source/suite_seed2042.py" _run --root "$ROOT" --run-id "$RUN_ID"
