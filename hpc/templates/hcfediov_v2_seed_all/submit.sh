#!/bin/bash
# REAL SUBMISSION: one Slurm job for the selected HC-FedIoV V2 seed-{{SEED}} scope.
# Invoke only after reviewing resources, scope, account limits and backup plan.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/private.env.sh"
: "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"
: "${DACN_SLURM_ACCOUNT:?Set DACN_SLURM_ACCOUNT in private.env.sh}"
MODEL="${1:?Supply all or one exact backbone name}"
if [[ "$MODEL" == all ]]; then
    printf '%s\n' 'REAL SUBMISSION: one 72-case HC-FedIoV V2 seed-{{SEED}} job on small, max 72h'
else
    printf 'REAL SUBMISSION: one 12-case seed-{{SEED}} HC-FedIoV V2 job for %s on small\n' "$MODEL"
fi
"$DACN_PYTHON" "$ROOT/suite_seed{{SEED}}.py" submit --root "$ROOT" --model "$MODEL"
