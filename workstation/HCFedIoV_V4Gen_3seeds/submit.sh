#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/private.env.sh"
if [[ " ${*} " == *' --dry-run '* ]]; then
    printf '%s\n' 'PREFLIGHT ONLY. No Slurm job is submitted.'
else
    printf '%s\n' 'REAL SUBMISSION. One paired HC-FedIoV V4 job, 18 cases, normal, one 2g.35gb GPU slice, 8 CPUs, 32 GiB RAM, 72h.'
fi
"$DACN_PYTHON" -B "$ROOT/suite.py" submit --root "$ROOT" "$@"
