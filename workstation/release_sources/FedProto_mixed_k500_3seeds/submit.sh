#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/private.env.sh"
if [[ " ${*} " == *' --dry-run '* ]]; then
    printf '%s\n' 'PREFLIGHT ONLY. No Slurm job is submitted.'
else
    printf '%s\n' 'REAL SUBMISSION. One FedProto K=500 mixed-fleet job, 18 cases, small, one 1g.18gb MIG GPU, 4 CPUs, 16 GiB RAM, 72h by default.'
fi
"$DACN_PYTHON" -B "$ROOT/suite.py" submit --root "$ROOT" "$@"
