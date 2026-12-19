# FedPLVM seed 1042 workstation campaign

## 1. Choose resources

One Slurm job runs 72 cases sequentially. The three baselines, LightweightBERT,
EXLSTM and DAGSNet each run on both datasets, K=10/100 and Dirichlet alpha
0.5/0.1/0.01. CIC-IoV2024 uses 10 rounds and Trust-IoV uses 30. All cases use
seed 1042, one local epoch, window 16 and the notebook's hyperparameters.
DAGSNet uses batch 64 and the other five backbones use batch 512.

The job requests small, one H200 1g.18gb MIG slice, four CPUs, 32 GiB host RAM
and a shared 72-hour cap. This is a planning estimate. FedPLVM retains client
models on the GPU and uses dense distance matrices during FINCH on the CPU.
An upper bound based on the partition maps and the existing per-class cap
puts a single server-side float32 distance matrix at about 8.5 GiB. The RAM
request leaves room for temporary arrays, other data and the Python process.
Actual peak RAM, peak VRAM and work time will come from the allocation.

## 2. Verify the package and inputs

Upload the ZIP and SHA-256 sidecar to /datastore/quyennh/VanQuy. In the SSH
session, run these preparation checks.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c FedPLVM_seed1042_all.zip.sha256 &&
unzip FedPLVM_seed1042_all.zip &&
cd FedPLVM_seed1042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

The four CSVs and 12 partition maps match the canonical project data. The
simulator follows the unchanged Kaggle notebook. The portability changes
are explicit file paths and seed metadata. See the packaged provenance
report for inherited paper and implementation qualifications.

## 3. Submit the intended workload

The submit.sh launcher with selector all is the **REAL SUBMISSION** entry
point for the combined campaign. Check the shared-account queue and one-hour
submission interval before submitting. Record the job ID and suite ID. CUDA
preflight runs inside the intended allocation.

## 4. Monitor

Use squeue -u "$USER" and read slurm.out and slurm.err under runs/SUITE_ID.
Each model-prefixed case has case.log, status.json and, on completion,
gpu_memory.json. A failure stops the suite and retains completed artifacts.
Both dataset workbooks update after each completed case.

## 5. Verify and back up

Check the Slurm state and exit code, both logs, coverage_seed1042.json and
the two consolidated Excel workbooks in reports/. All 72 cases must complete.
Each case saves its full global model and evaluation metrics every round.
The final DAGSNet INT8 classifier is also saved. These checkpoints support
evaluation and trajectory audits. Automatic training resume is unavailable.

Run the package's backup helper from the laptop's WSL copy with the suite ID.
It copies the suite, validates file coverage, sizes and SHA-256, and stores
the verified backup under C:/Users/vanqu/Hoc_tap/DACN/HPC_Backups/FedPLVM_seed1042_all.
Keep the workstation copy until verification succeeds.
