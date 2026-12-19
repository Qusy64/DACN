#!/bin/bash
# REAL SUBMISSION: one Slurm job, 12 sequential FedMRL/DAGSNet seed42 cases.
# Invoke only after reviewing resources, scope, account limits and backup plan.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/private.env.sh"
: "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"
: "${DACN_SLURM_ACCOUNT:?Set DACN_SLURM_ACCOUNT in private.env.sh}"
printf '%s\n' 'REAL SUBMISSION: 1 job / 12 cases / seed42 / small 1g.18gb / 4 CPU / 16G RAM / max72h'
"$DACN_PYTHON" "$ROOT/suite_seed42.py" submit --root "$ROOT"
