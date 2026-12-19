# FedMRL workstation suite, seed 2042

## 1. Choose resources

One Slurm job runs all 72 cases in sequence. The private backbones are
StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT, EXLSTM, and
DAGSNet. Both CIC-IoV2024 and Trust-IoV run at K=10 and K=100 with Dirichlet
alphas 0.5, 0.1, and 0.01. CIC-IoV2024 runs 10 rounds and Trust-IoV runs 30.
Seed 2042 controls training, with the original client partitions.

The prepared allocation is one `small` H200 MIG slice (`1g.18gb`),
four CPUs, 16 GiB host RAM, and a 72-hour limit. The prior 12-case DAGSNet
suite finished on `small` in 9.64 hours and peaked at 0.32 GiB of reserved
GPU memory. The full six-model suite's peak GPU memory and runtime are
estimates before execution. Allow about 15 GiB of project storage for the
checkpoints and reports. Check current usage against the 60 GB allowance
before submitting.

The package retains the notebook's shared auxiliary width 100, private
width 128, per-client projector, dual classification losses, and
mix-large evaluation. The runner uses one local epoch and SGD with
learning rate 0.01, momentum 0.9, weight decay 0.001, and gradient clipping
at 50. DAGSNet uses batch 64. The other five models use batch 512.

## 2. Prepare the script and inputs

Upload the ZIP and its SHA-256 sidecar from local WSL.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp FedMRL_seed2042_all.zip FedMRL_seed2042_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify and extract into a new directory.
The archive includes four canonical CSVs, 12 partition maps, and the
configuration for the existing `/datastore/quyennh/VanQuy/venv/bin/python`.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c FedMRL_seed2042_all.zip.sha256 &&
test ! -e FedMRL_seed2042_all &&
unzip FedMRL_seed2042_all.zip &&
cd FedMRL_seed2042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` and `squeue -u "$USER"`. Observe
the one-hour submission interval and the account limits across projects.
Preparation can be completed during the wait.

**REAL SUBMISSION** queues one 72-case FedMRL job on `small` with the
resource request above. After reviewing the request and confirming
the account can submit, run this once from the extracted package directory.
The intended job performs the CUDA preflight.

```bash
bash submit.sh all
```

## 4. Monitor

Record the reported job ID, suite ID, and output directory. Check
`squeue -u "$USER"` or `scontrol show job JOB_ID`. The suite writes
`slurm.out`, `slurm.err`, `status.json`, and per-case logs.

## 5. Verify and back up the results

Check `sacct -X -j JOB_ID --format=JobID,State,ExitCode` and both logs.
A complete suite records all 72 cases in `coverage_seed2042.json` and
produces two consolidated Excel workbooks under `reports/`. The workbooks
include final-round metrics, trajectories, and labeled confusion matrices.

Each case retains every shared auxiliary round checkpoint and the matching
latest private, local auxiliary, and projector states for all clients.
DAGSNet also includes the final packed INT8 fleet. Pair the latest client
bundle with the server checkpoint from the same round. FedMRL averages
client metrics and separately averages the confusion matrices.

In local WSL, run `bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/FedMRL_seed2042_all/backup_to_laptop.sh SUITE_ID`.
It copies the entire run and compares file paths and byte sizes. Check the
laptop artifacts before removing the verified run from the workstation.
