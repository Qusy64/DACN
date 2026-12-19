# FedCD workstation suite, seed 2042

## 1. Choose resources

One Slurm job runs 72 cases sequentially. It covers StandardMLP, Standard1DCNN,
StandardGRU, LightweightBERT, EXLSTM, and DAGSNet on CIC-IoV2024 and Trust-IoV,
with K=10 and K=100 and Dirichlet alphas 0.5, 0.1, and 0.01. It runs 10 rounds
for CIC-IoV2024 and 30 for Trust-IoV. DAGSNet uses batch 64. Other backbones
use batch 512. The training seed is 2042 in every case.

The job requests one `small` H200 MIG slice (`1g.18gb`), four CPUs, 16 GiB
host RAM, and up to 72 hours. The working set includes up to 100 teacher
models, the student, and proxy-batch tensors. FedCD's existing implementation
stores DAGSNet teachers on the CPU between uses. A full GPU run is required
to measure time and peak memory. Allow about 6 GiB for checkpoints and reports.

The package uses FedCD's existing disjoint client and proxy maps. Local
cross-entropy, weighted parameter aggregation, proxy distillation, feature
fusion and GMM, the original Adam learning rate 0.001, and all six backbones
come from the notebook. The simulator validates the final report against the
saved history. Every round retains the classifier and fusion/GMM checkpoint.

## 2. Prepare code and data

From local WSL, upload the ZIP and SHA-256 sidecar.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases
scp FedCD_seed2042_all.zip FedCD_seed2042_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify and extract into a new directory. The
ZIP includes four CSVs and 12 pairs of matching client and proxy maps.
The environment check uses `/datastore/quyennh/VanQuy/venv/bin/python`.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c FedCD_seed2042_all.zip.sha256 &&
test ! -e FedCD_seed2042_all &&
unzip FedCD_seed2042_all.zip &&
cd FedCD_seed2042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` against the 60 GB allowance. Review
`squeue -u "$USER"`, the account limits across projects, and the one-hour
interval since the last submission.

**REAL SUBMISSION.** This queues one 72-case FedCD seed-2042 job on `small`
with one `1g.18gb` MIG slice, four CPUs, 16 GiB host RAM, and a 72-hour limit.
After reviewing the workload and resource request, run it once from the
extracted package. The CUDA preflight runs inside this job.

```bash
bash submit.sh all
```

## 4. Monitor

Record the job ID and suite directory printed by the launcher. Use
`squeue -u "$USER"` or `scontrol show job JOB_ID`. The suite directory holds
`slurm.out`, `slurm.err`, `status.json`, and a log per case. If a case fails,
the job stops and retains completed outputs.

## 5. Verify and back up results

Check both logs and `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS`.
A complete suite records 72 cases in `coverage_seed2042.json`. The two Excel
reports include final-round summaries, round trajectories, and labeled
confusion matrices. Each DAGSNet case also includes a final packed INT8
classifier. Seed 2042 is recorded in result JSON, workbooks, and checkpoints.

From local WSL, use `scp -r` to copy the entire completed suite directory to
`/mnt/c/Users/vanqu/Hoc_tap/DACN/HPC_Backups/FedCD_seed2042_all/`. Verify that
relative file paths, byte sizes, and SHA-256 checksums match before removing
the corresponding workstation copy.
