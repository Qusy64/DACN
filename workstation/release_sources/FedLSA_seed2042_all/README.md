# FedLSA workstation suite, seed 2042

## 1. Choose resources

One Slurm job runs 72 cases sequentially. StandardMLP, Standard1DCNN,
StandardGRU, LightweightBERT, EXLSTM, and DAGSNet each run on CIC-IoV2024
and Trust-IoV with K=10 and K=100 and Dirichlet splits 0.5, 0.1, and 0.01.
The round counts are 10 and 30, respectively. DAGSNet uses batch 64 and
the other backbones use batch 512. The training seed is 2042 in every case.

The job requests one `small` H200 MIG slice (`1g.18gb`), four CPUs, 16 GiB
host RAM, and up to 72 hours. At K=100, resident LightweightBERT client
weights, gradients, and persistent Adam moments account for about 4.8 GiB
before activations and other working memory. Allow about 5 GiB of storage for
checkpoints and reports. Full-data GPU memory and runtime remain unmeasured.

The simulator preserves the existing FedLSA benchmark. Clients use the
notebook's class-balanced focal loss and hyperspherical compactness term.
The server uses sample-weighted aggregation and the existing learnable
anchor optimization. Local Adam uses learning rate 0.001 and one local epoch.
Compactness weight is 0.5, separation weight is 0.1, temperature is 0.1,
and the anchor optimizer uses 100 epochs at learning rate 0.01. The original
FedLSA and DAGSNet adaptation qualifications are in the packaged audit notes.

## 2. Prepare code and data

From local WSL, upload the ZIP and SHA-256 sidecar.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases
scp FedLSA_seed2042_all.zip FedLSA_seed2042_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

From the workstation SSH shell, verify and extract into a new directory.
The archive contains four CSVs and all 12 canonical client maps. The
environment check uses `/datastore/quyennh/VanQuy/venv/bin/python`.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c FedLSA_seed2042_all.zip.sha256 &&
test ! -e FedLSA_seed2042_all &&
unzip FedLSA_seed2042_all.zip &&
cd FedLSA_seed2042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` against the 60 GB allowance. Review
`squeue -u "$USER"`, the shared-account limits, and the one-hour submission
interval.

**REAL SUBMISSION.** This queues one 72-case FedLSA seed-2042 job on
`small` with one `1g.18gb` MIG slice, four CPUs, 16 GiB host RAM, and a
72-hour limit. After reviewing the request, run it once from the extracted
package. The CUDA preflight runs inside this job.

```bash
bash submit.sh all
```

## 4. Monitor

Record the job and suite IDs. Use `squeue -u "$USER"` or
`scontrol show job JOB_ID`. The suite keeps `slurm.out`, `slurm.err`,
`status.json`, and a log per case. A failed case stops the suite and
preserves completed outputs.

## 5. Verify and back up results

Check both logs and `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS`.
A complete job records 72 cases in `coverage_seed2042.json`. Both Excel reports
contain final-round metrics, round trajectories, and labeled confusion matrices.
Each round checkpoint retains the global model and semantic anchors. DAGSNet
also saves the final INT8 classifier and the FedLSA adapter metadata.

From local WSL, use `scp -r` to copy the entire finished suite to
`/mnt/c/Users/vanqu/Hoc_tap/DACN/HPC_Backups/FedLSA_seed2042_all/`. Verify all
relative paths, sizes, and SHA-256 checksums before removing that run from
the workstation.
