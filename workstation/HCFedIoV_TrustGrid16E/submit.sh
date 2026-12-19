#!/bin/bash
# REAL SUBMISSION: one Slurm job (normal partition, 2g.35gb, 8 CPUs, 32G, max 72h) for the tier-16E (episode partition) Trust-IoV grid.
# Finished runs are skipped, so submitting again after a stop or time-out resumes the grid.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
source "$ROOT/private.env.sh"
: "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"
: "${DACN_SLURM_ACCOUNT:?Set DACN_SLURM_ACCOUNT in private.env.sh}"
sha256sum -c --quiet SHA256SUMS
mkdir -p logs
printf '%s\n' 'REAL SUBMISSION: one tier-16E (episode partition) grid job (180 runs) on normal, 2g.35gb, 8 CPUs, 32G, max 72h'
sbatch --account="$DACN_SLURM_ACCOUNT" jobs/grid.sbatch
