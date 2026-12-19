#!/bin/bash
# Run in local WSL after checking the final Slurm state in the workstation shell.
set -euo pipefail

suite="${1:?Supply the completed suite ID}"
if [[ ! "$suite" =~ ^suite_seed{{SEED}}_[a-zA-Z0-9_-]+$ ]]; then
    printf '%s\n' 'Invalid suite ID' >&2
    exit 1
fi

host=quyennh@hpc.uit.edu.vn
remote="/datastore/quyennh/VanQuy/HCFedIoV_V2_seed{{SEED}}_all/runs/$suite"
backup=/mnt/c/Users/vanqu/Hoc_tap/DACN/HPC_Backups/HCFedIoV_V2_seed{{SEED}}_all
mkdir -p -- "$backup"
scp -r "$host:$remote" "$backup/"

workstation_files=$(ssh "$host" "cd '$remote' && find . -type f -printf '%P\t%s\n'")
laptop_files=$(cd "$backup/$suite" && find . -type f -printf '%P\t%s\n')
if [[ -z "$workstation_files" ]]; then
    printf '%s\n' 'Workstation run inventory is empty' >&2
    exit 1
fi
diff -u --label workstation --label laptop \
    <(printf '%s\n' "$workstation_files" | LC_ALL=C sort) \
    <(printf '%s\n' "$laptop_files" | LC_ALL=C sort)
printf 'MATCH: file paths and byte sizes agree for %s\n' "$backup/$suite"
