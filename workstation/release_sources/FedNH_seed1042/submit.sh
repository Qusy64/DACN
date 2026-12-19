#!/bin/bash
# REAL SUBMISSION: one Slurm job, 12 sequential FedNH seed1042 cases.
# Invoke only after reviewing resources, scope, account limits and backup plan.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/private.env.sh"
: "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"
: "${DACN_SLURM_ACCOUNT:?Set DACN_SLURM_ACCOUNT in private.env.sh}"
MODEL="${1:?Supply one exact backbone name}"
printf 'REAL SUBMISSION: one 12-case seed-1042 FedNH job for %s on small
' "$MODEL"
"$DACN_PYTHON" "$ROOT/suite_seed1042.py" submit --root "$ROOT" --model "$MODEL"
