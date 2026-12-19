#!/bin/bash
# Run environment provisioning only where permitted by the university.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${TORCH_INDEX_URL:?Set the official PyTorch CUDA wheel index appropriate to the installed driver}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3,12), "Python 3.12 or later is required"'
export PIP_CACHE_DIR="$ROOT/control/pip-cache"
mkdir -p "$PIP_CACHE_DIR"
"$PYTHON_BIN" -m venv "$ROOT/environments/fedsa"
PYTHON="$ROOT/environments/fedsa/bin/python"
"$PYTHON" -m pip install --index-url "$TORCH_INDEX_URL" -r "$ROOT/requirements-torch.txt"
"$PYTHON" -m pip install -r "$ROOT/requirements.txt"
"$PYTHON" -m pip check
printf 'GPU environment prepared at %s\nValidate CUDA inside your Slurm pilot.\n' "$PYTHON"
