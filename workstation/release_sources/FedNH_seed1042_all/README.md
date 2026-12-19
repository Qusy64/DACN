# FedNH seed 1042 workstation campaign

## 1. Choose resources

The campaign covers all six backbones on both datasets, K=10/100 and Dirichlet
alpha 0.5/0.1/0.01. CIC-IoV2024 uses 10 rounds and Trust-IoV uses 30. All 72
cases use seed 1042 and their existing notebook settings. Batch size is 64 for
DAGSNet and 512 for the other five backbones.

The combined job runs 72 cases sequentially and requests the small
partition, one H200 1g.18gb MIG slice, 4 CPUs, 16 GiB of host RAM and
one shared 72-hour cap. This is a planning estimate. Measure memory and
elapsed time on the intended allocation.

## 2. Prepare the package

Upload the ZIP and SHA-256 sidecar into `/datastore/quyennh/VanQuy`. In the SSH
session, run these preparation checks:

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c FedNH_seed1042_all.zip.sha256 &&
unzip FedNH_seed1042_all.zip &&
cd FedNH_seed1042_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

The package includes four canonical CSVs, 12 fixed maps, and the existing
venv configuration. The Kaggle notebook remains the source of the FedNH
scientific code and Excel templates.

## 3. Submit the intended workload

Select `all` with the launcher `submit.sh` for the 72-case campaign. This entry point is a
**REAL SUBMISSION** through sbatch. Check the account queue and the one-hour
submission interval before using it. Save the printed job and suite IDs. The
allocation checks CUDA before training.

## 4. Monitor

Use `squeue -u "$USER"` and the suite's `slurm.out` and `slurm.err` under
`runs/SUITE_ID/`. Each case writes `case.log` and, on completion, records
allocated and reserved VRAM in `gpu_memory.json`. A failed case stops its job
and preserves already completed output.

## 5. Verify and back up

Check the Slurm exit code, suite logs and `coverage_seed1042.json`. The
combined suite has 72 cases and two dataset workbooks in `reports/`.
Every case has JSON and a full global checkpoint per round. DAGSNet also has
a packed final backbone with its FP32 FedNH prototype head and scale. These
artifacts support evaluation. Automatic training resume is unavailable.

From the laptop's WSL copy of the package, use the backup helper with the suite
ID. It verifies coverage, file sizes and SHA-256 before reporting success and
leaves the workstation copy in place. Backups are stored under
`C:/Users/vanqu/Hoc_tap/DACN/HPC_Backups/FedNH_seed1042_all`. Each model's results remain in separate case directories inside the suite.
