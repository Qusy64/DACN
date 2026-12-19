# MP-FedCL workstation suite, seed 2042

## 1. Choose resources

One serial Slurm job covers 72 cases. The six backbones are StandardMLP,
Standard1DCNN, StandardGRU, LightweightBERT, EXLSTM, and DAGSNet. Each runs on
CIC-IoV2024 and Trust-IoV at K=10 and K=100 with Dirichlet alphas 0.5, 0.1,
and 0.01. The round counts are 10 for CIC-IoV2024 and 30 for Trust-IoV.

The job requests one `small` H200 MIG slice (`1g.18gb`), four CPUs, 16 GiB
host RAM, and up to 72 hours. Client models execute sequentially on the GPU.
The CPU retains client updates for aggregation and performs per-class K-means.
Four CPUs support that work. Budget about 5 GiB for results and checkpoints.
These are planning estimates. Full-data GPU peaks and runtime are unmeasured.

Training uses seed 2042 and the existing data and partition maps. The notebook's
fixed K-means `random_state=42` is retained. Other inherited settings include
Adam at 0.001, one local epoch, three centroids per client/class, temperature
0.07, batch 64 for DAGSNet, and batch 512 for the other backbones. Evaluation
uses the global feature extractor and the full global prototype pool. The
benchmark adaptations are documented in the packaged implementation reports.

## 2. Prepare code and data

From local WSL, upload the ZIP and SHA-256 sidecar.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp MPFedCL_seed2042_all.zip MPFedCL_seed2042_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify and extract into a new directory. The ZIP
includes the four canonical CSVs and all 12 partition maps. The environment
check uses the existing `/datastore/quyennh/VanQuy/venv/bin/python`.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c MPFedCL_seed2042_all.zip.sha256 &&
test ! -e MPFedCL_seed2042_all &&
unzip MPFedCL_seed2042_all.zip &&
cd MPFedCL_seed2042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` for usage against the 60 GB allowance.
Check `squeue -u "$USER"`, account limits across projects, and the one-hour
interval since the last submission.

**REAL SUBMISSION.** The command below queues one 72-case MP-FedCL seed-2042
job on `small` with one `1g.18gb` MIG slice, four CPUs, 16 GiB host RAM,
and a 72-hour limit. Run it once from the extracted package after reviewing
the allocation. CUDA preflight runs inside the intended allocation.

```bash
bash submit.sh all
```

## 4. Monitor

Record the job ID and suite directory printed by the launcher. Use
`squeue -u "$USER"` or `scontrol show job JOB_ID`. The suite directory holds
`slurm.out`, `slurm.err`, `status.json`, and a log per case. A failed case
stops the serial suite and preserves completed outputs.

## 5. Verify and back up results

Check both logs and `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS`.
A complete suite has 72 cases in `coverage_seed2042.json` and two Excel
workbooks with final-round summaries, round trajectories, and labeled
confusion matrices. Each case keeps every round checkpoint with the server
model and full prototype pool. For DAGSNet, the final INT8 classifier is
stored alongside its matching final checkpoint. Inference with the packed
classifier still needs that checkpoint's prototype pool.

In local WSL, run
`bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/MPFedCL_seed2042_all/backup_to_laptop.sh SUITE_ID`
to copy the suite to the laptop and compare relative file paths and sizes.
Verify complete coverage, sizes, and SHA-256 before cleaning up a run.
