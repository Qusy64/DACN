#!/bin/bash
#SBATCH --job-name=fedsa_dags_seed42
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00

set -euo pipefail
# manage.py passes --chdir explicitly; Slurm executes a spooled script copy.
ROOT="$(pwd -P)"
test -f "$ROOT/run_case.py"
: "${DACN_PYTHON:?Set DACN_PYTHON to the GPU environment Python}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$ROOT/control/matplotlib"
export XDG_CACHE_HOME="$ROOT/control/cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
RUN_ID="$1"
DATASET="$2"
CLIENTS="$3"
ALPHA="$4"
KIND="$5"
EXTRA=()
if [[ "$KIND" == pilot ]]; then EXTRA+=(--pilot); fi
# Slurm controls CUDA_VISIBLE_DEVICES. Never replace it with a physical GPU ID.
"$DACN_PYTHON" -u "$ROOT/run_case.py" --run-id "$RUN_ID" \
  --dataset "$DATASET" --clients "$CLIENTS" --alpha "$ALPHA" \
  --device cuda "${EXTRA[@]}"
