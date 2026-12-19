#!/bin/bash
# Run only on the laptop in WSL, using its existing SSH authentication.
# Copy and verify only. This script NEVER deletes remote files.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_ID="${1:?Supply the completed suite run ID}"
[[ "$RUN_ID" =~ ^suite_seed42_[A-Za-z0-9_-]+$ ]] || { echo 'Invalid suite ID' >&2; exit 1; }
REMOTE_ROOT='/datastore/quyennh/VanQuy/FedSA_LightweightBERT_seed42'
PEER='quyennh@hpc.uit.edu.vn'
BACKUP_ROOT='/mnt/c/Users/vanqu/Hoc_tap/DACN/HPC_Backups/FedSA_LightweightBERT_seed42'
python3 -c 'import sys; assert sys.version_info >= (3,9), "WSL Python 3.9 or later required"'
mkdir -p "$BACKUP_ROOT/receipts"
# Seal only after sacct confirms that this allocation has ended.
SEALED="$(ssh "$PEER" "python3 '$REMOTE_ROOT/tools/manage.py' seal --root '$REMOTE_ROOT' --run-id '$RUN_ID'")"
EXPECTED="$(printf '%s' "$SEALED" | python3 -c 'import json,sys; print(json.load(sys.stdin)["manifest_sha256"])')"
DEST="$BACKUP_ROOT/$RUN_ID"
if [[ ! -e "$DEST" ]]; then
    STAGE="$(mktemp -d "$BACKUP_ROOT/.incoming_${RUN_ID}_XXXXXX")"
    scp -r "$PEER:$REMOTE_ROOT/runs/$RUN_ID" "$STAGE/"
    python3 "$ROOT/tools/manage.py" verify --directory "$STAGE/$RUN_ID"
    ACTUAL="$(sha256sum "$STAGE/$RUN_ID/BACKUP_MANIFEST.json" | cut -d ' ' -f1)"
    [[ "$ACTUAL" == "$EXPECTED" ]] || { echo 'Manifest mismatch; files retained' >&2; exit 1; }
    [[ ! -e "$DEST" ]] || { echo 'Backup destination already exists; files retained' >&2; exit 1; }
    mv -- "$STAGE/$RUN_ID" "$DEST"
    rmdir -- "$STAGE"
fi
python3 "$ROOT/tools/manage.py" verify --directory "$DEST" --receipt "$BACKUP_ROOT/receipts/$RUN_ID.json"
ACTUAL="$(sha256sum "$DEST/BACKUP_MANIFEST.json" | cut -d ' ' -f1)"
[[ "$ACTUAL" == "$EXPECTED" ]] || { echo 'Manifest mismatch; files retained' >&2; exit 1; }
scp "$BACKUP_ROOT/receipts/$RUN_ID.json" "$PEER:$REMOTE_ROOT/receipts/$RUN_ID.json"
printf 'Verified laptop backup: %s\nRemote files retained.\n' "$DEST"
