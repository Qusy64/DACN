# CAFedCL workstation suite, seed 2042

## 1. Choose resources

One Slurm job runs 72 cases sequentially. StandardMLP, Standard1DCNN,
StandardGRU, LightweightBERT, EXLSTM, and DAGSNet each run on CIC-IoV2024
and Trust-IoV at K=10 and K=100 with Dirichlet alphas 0.5, 0.1, and 0.01.
The round counts are 10 and 30 respectively. DAGSNet uses batch 64. The
other backbones use batch 512. The training seed is 2042 in every case.

The job requests one `small` H200 MIG slice (`1g.18gb`), four CPUs, 16 GiB
host RAM, and up to 72 hours. CAFedCL retains the client models until the
server aggregates them. At K=100, LightweightBERT weights, gradients and
buffers account for about 2.4 GiB before activations and other working memory.
Budget about 6 GiB for checkpoints and reports. Full-suite GPU time and
memory remain unmeasured.

The simulator uses the notebook's original contrastive training, class
prototypes, confidence-weighted aggregation, and test evaluation. It selects
the same client indices from `federated_partitions_proxy`. The accompanying
holdout arrays verify the split in the input audit. CAFedCL trains on the
client indices and evaluates on the designated test CSV.

## 2. Prepare code and data

From local WSL, upload the ZIP and SHA-256 sidecar.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases
scp CAFedCL_seed2042_all.zip CAFedCL_seed2042_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

From the workstation SSH shell, verify and extract the ZIP into a new
directory. The archive contains four CSVs and 12 client/holdout map pairs.
The environment check uses the existing `/datastore/quyennh/VanQuy/venv/bin/python`.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c CAFedCL_seed2042_all.zip.sha256 &&
test ! -e CAFedCL_seed2042_all &&
unzip CAFedCL_seed2042_all.zip &&
cd CAFedCL_seed2042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` against the 60 GB allowance. Review
`squeue -u "$USER"`, the shared-account limits, and the one-hour submission
interval.

**REAL SUBMISSION.** This queues one 72-case CAFedCL seed-2042 job on
`small` with one `1g.18gb` MIG slice, four CPUs, 16 GiB host RAM, and a
72-hour limit. After reviewing the request, run it once from the extracted
package. The CUDA preflight runs inside this job.

```bash
bash submit.sh all
```

## 4. Monitor

Record the job and suite IDs from the launcher. Use `squeue -u "$USER"` or
`scontrol show job JOB_ID`. The suite keeps `slurm.out`, `slurm.err`,
`status.json`, and a log per case. A failed case stops the suite and retains
completed outputs.

## 5. Verify and back up results

Check both logs and `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS`.
A complete job records 72 cases in `coverage_seed2042.json`. The two Excel
reports contain final-round metrics, round trajectories, and labeled confusion
matrices. Each round checkpoint retains the global model and global prototypes.
DAGSNet cases also retain a final packed INT8 classifier. Seed 2042 is recorded
in the result JSON, checkpoints, and workbook subtitles.

From local WSL, use `scp -r` to copy the entire completed suite to
`/mnt/c/Users/vanqu/Hoc_tap/DACN/HPC_Backups/CAFedCL_seed2042_all/`. Verify
relative paths, sizes, and SHA-256 checksums before cleaning up the workstation
copy.
