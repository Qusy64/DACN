# FedSA workstation suite, seed 1042

## 1. Choose resources

The full suite runs StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT,
EXLSTM, and DAGSNet across CIC-IoV2024 and Trust-IoV, K=10 and K=100, and
Dirichlet alphas 0.5, 0.1, and 0.01. The 72 cases run sequentially in one
job. CIC-IoV2024 runs 10 rounds and Trust-IoV runs 30 rounds. Seed 1042
controls training. The original client partition maps are included.

The job requests one `small` H200 MIG slice (`1g.18gb`), four CPUs,
16 GiB host RAM, and a 72-hour limit. The prior seed-42 FedSA runs for
LightweightBERT and DAGSNet peaked at about 5.74 and 0.53 GiB of reserved
GPU memory on `normal`. These measurements inform the GPU slice choice.
Runtime for this full suite on `small` has yet to be measured. Allow
about 5 GiB of project storage for the run.

The package uses the benchmark notebook's FedSA implementation, including
Adam at 0.001, one local epoch, lambda values 0.1/0.01/1.0, and anchor EMA
0.9. DAGSNet uses batch 64. The other five models use batch 512.

## 2. Prepare the script and inputs

Upload the ZIP and its SHA-256 sidecar from local WSL.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp FedSA_seed1042_all.zip FedSA_seed1042_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify and extract the archive. It includes
four canonical CSVs, 12 partition maps, and the account and interpreter
configuration for the existing `/datastore/quyennh/VanQuy/venv/bin/python`.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c FedSA_seed1042_all.zip.sha256 &&
test ! -e FedSA_seed1042_all &&
unzip FedSA_seed1042_all.zip &&
cd FedSA_seed1042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` and `squeue -u "$USER"`.
Observe the one-hour interval and the account's queue limits across projects.
Package preparation can be completed during the wait.

**REAL SUBMISSION** queues one 72-case FedSA job on `small` with the
allocation above. After reviewing the request and confirming the account
can submit, run this once from the extracted package directory. The
intended allocation performs the CUDA preflight.

```bash
bash submit.sh all
```

## 4. Monitor

Record the returned job ID, suite ID, and output path. Check
`squeue -u "$USER"` or `scontrol show job JOB_ID`. The run directory
contains `slurm.out`, `slurm.err`, `status.json`, and per-case logs.

## 5. Verify and back up the results

Check `sacct -X -j JOB_ID --format=JobID,State,ExitCode` and both logs.
A complete job writes 72 cases to `coverage_seed1042.json` and two
consolidated Excel reports under `reports/`. The workbooks contain
final-round metrics, trajectories, and labeled confusion matrices.
FedSA derives metrics from the mean client confusion matrix, whose
entries can be fractional.

Each round checkpoint contains the anchors and the representative
client-0 model. DAGSNet also includes the final packed INT8 client fleet.
The ordinary round checkpoints are for audits. A full training resume
would additionally need the full fleet and optimizer states.

In local WSL, run `bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/FedSA_seed1042_all/backup_to_laptop.sh SUITE_ID`.
It copies the entire suite and compares paths and byte sizes. Verify
the laptop artifacts before workstation cleanup.
