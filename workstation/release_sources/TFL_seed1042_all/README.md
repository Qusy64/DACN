# TFL workstation suite, seed 1042

## 1. Choose resources

The combined job runs 72 cases sequentially. It covers StandardMLP,
Standard1DCNN, StandardGRU, LightweightBERT, EXLSTM, and DAGSNet on
CIC-IoV2024 and Trust-IoV, at K=10 and K=100 and with Dirichlet alphas
0.5, 0.1, and 0.01. CIC-IoV2024 runs 10 rounds. Trust-IoV runs 30.

The combined job requests one `small` H200 MIG slice (`1g.18gb`),
four CPUs, 16 GiB host RAM, and a 48-hour limit. This is a planning
allocation. TFL trains clients sequentially with a reused model, streams
the RSU accumulators on the CPU, and evaluates one global model each round.
Actual full-suite GPU memory and runtime are unmeasured. Budget about
5 GiB for results and checkpoints, within the 60 GB project allowance.

Training uses seed 1042, fresh SGD at 0.005, one local epoch, and the
original client partitions. DAGSNet uses batch 64. Other models use batch
512. The five-RSU topology and exact archived contexts retain their
independent seed 4242. The simulator uses the notebook's signed two-tier
aggregation and its documented reconstruction of the cloud rule.

Local validation reproduced a nonfinite first-round evaluation in both
the package and the original notebook on one synthetic EXLSTM/CIC-IoV2024
K=10 stress case. The package retains the benchmark learning rate and
the existing numerical checks. All six CIC-IoV2024 EXLSTM cases passed
the full 10 rounds on sampled real rows. A failed case stops the serial
job and keeps the outputs from completed cases.

## 2. Prepare the script and inputs

Upload the ZIP and its SHA-256 sidecar from local WSL.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp TFL_seed1042_all.zip TFL_seed1042_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify and extract into a new directory.
The archive includes four canonical CSVs and 12 partition maps. The
environment check uses the existing `/datastore/quyennh/VanQuy/venv/bin/python`.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c TFL_seed1042_all.zip.sha256 &&
test ! -e TFL_seed1042_all &&
unzip TFL_seed1042_all.zip &&
cd TFL_seed1042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` and `squeue -u "$USER"`. Check the
one-hour submission interval and the running and pending job limits across
projects on the account.

**REAL SUBMISSION** queues one 72-case TFL job on `small` with the allocation
above. After reviewing the request and confirming the account can submit,
run this once from the extracted directory. CUDA preflight runs in the
allocation for the intended job.

```bash
bash submit.sh all
```

## 4. Monitor

Record the job ID, suite ID, and output directory. Use `squeue -u "$USER"`
or `scontrol show job JOB_ID`. The suite keeps `slurm.out`, `slurm.err`,
`status.json`, and a log for each case in the reported run directory.

## 5. Verify and back up results

Check the scheduler status and resource usage with
`sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS` and inspect
both logs. A complete suite records 72 cases in `coverage_seed1042.json`
and has two consolidated Excel workbooks with final-round results, round
trajectories, and labeled confusion matrices.

Each case retains every global-model round checkpoint, the exact context
manifest, effective settings, and round-wise aggregation diagnostics.
DAGSNet also retains one packed INT8 global model from the final round.

In local WSL, run `bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/TFL_seed1042_all/backup_to_laptop.sh SUITE_ID`
to copy the suite and compare file paths and sizes. Verify complete file
coverage, sizes, and SHA-256 against the workstation copy before cleanup.
