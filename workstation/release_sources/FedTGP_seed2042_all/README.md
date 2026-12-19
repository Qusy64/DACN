# FedTGP workstation suite, seed 2042

## 1. Choose resources

The combined job runs StandardMLP, Standard1DCNN, StandardGRU,
LightweightBERT, EXLSTM, and DAGSNet sequentially. There are 72 cases
across CIC-IoV2024 and Trust-IoV, K=10 and K=100, and Dirichlet alphas
0.5, 0.1, and 0.01. CIC runs 10 rounds and Trust runs 30 rounds.

The allocation requests one `small` H200 MIG slice (`1g.18gb`), four CPUs,
16 GiB of host RAM, and a 72-hour limit. GPU memory and total wall time are
estimates for this suite. The server evaluates every client's private model
on the shared test set each round. LightweightBERT with K=100 is expected to
take the longest. The host stores the private client models between rounds.
Allow about 10 GiB for the new suite's checkpoints and reports under the
60 GB project storage allowance. Check current project usage before submitting.

FedTGP uses one local epoch, a 16-frame window, prototype weight 10, and
100 server epochs with batch size 10, SGD 0.01 and adaptive margin cap 100.
The client batch size is 64 for DAGSNet and 512 for the other five models.
The CIC-specific local SGD rates already used by this project are
`1e-10` for EXLSTM and `1e-6` for DAGSNet. Other cases use `0.01`.
The algorithm follows the existing benchmark implementation with sample-level
MSE from the author code and the maximum pairwise margin from the paper.

## 2. Prepare the script and inputs

Upload the archive and its SHA-256 sidecar from local WSL.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp FedTGP_seed2042_all.zip FedTGP_seed2042_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify and extract into a new directory.
The ZIP includes four canonical CSV files and 12 partition maps. The runner
passes their paths explicitly and the provided configuration uses the existing
`/datastore/quyennh/VanQuy/venv/bin/python` with Slurm account `uit`.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c FedTGP_seed2042_all.zip.sha256 &&
test ! -e FedTGP_seed2042_all &&
unzip FedTGP_seed2042_all.zip &&
cd FedTGP_seed2042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` and `squeue -u "$USER"`.
Observe the one-hour interval and account limits across projects.

**REAL SUBMISSION** queues one 72-case FedTGP job on `small` with the above
resource request. Run this once from the extracted package directory.
CUDA preflight runs inside the intended allocation.

```bash
bash submit.sh all
```

## 4. Monitor

Record the returned job ID, suite ID, and output directory. Use
`squeue -u "$USER"` or `scontrol show job JOB_ID`. The suite writes
`slurm.out`, `slurm.err`, `status.json`, and a log for each case.

## 5. Verify and back up the results

Check the final Slurm state with `sacct -X -j JOB_ID --format=JobID,State,ExitCode`
and inspect both logs. A successful full suite records 72 completed cases
in `coverage_seed2042.json` and has two consolidated Excel workbooks under
`reports/`. Each case has full JSON history and a workbook. Every round
retains the server generator and prototypes. The matching latest private
client fleet is retained per case. The workbook contains final-round
classification metrics, round trajectories, and labeled confusion matrices.

In local WSL, run `bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/FedTGP_seed2042_all/backup_to_laptop.sh SUITE_ID`.
It uses SCP and compares file paths and sizes against the workstation. Check
the laptop artifacts before removing the verified suite folder.
