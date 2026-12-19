#!/bin/bash
# Submit the complete seed42 suite as ONE Slurm job.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
sha256sum -c SUITE_PATCH.sha256
source "$ROOT/private.env.sh"
: "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"
: "${DACN_SLURM_ACCOUNT:?Set DACN_SLURM_ACCOUNT in private.env.sh}"
"$DACN_PYTHON" "$ROOT/suite_seed42.py" submit --root "$ROOT"
