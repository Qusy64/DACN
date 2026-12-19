#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$ROOT/private.env.sh" ]]; then source "$ROOT/private.env.sh"; fi
: "${DACN_PYTHON:?Copy private.env.sh.example and fill it privately first}"
: "${DACN_SLURM_ACCOUNT:?Set your allocated account privately}"
"$DACN_PYTHON" "$ROOT/tools/manage.py" submit --root "$ROOT" "$@"
