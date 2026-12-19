# FedMRL + DAGSNet, seed 42

## 1. Choose resources

One Slurm job runs 12 cases sequentially. CIC-IoV2024 uses 10 rounds and
Trust-IoV uses 30. Both use K=10/100, Dirichlet alpha 0.5/0.1/0.01, DAGSNet,
batch 64, one local epoch and seed 42. Both datasets keep the notebook's SGD
learning rate of 0.01 and other hyperparameters.

The job requests the small partition, one H200 MIG slice (1g.18gb), four
CPUs, 16 GB RAM and a 72-hour ceiling. The ceiling accommodates the expensive
K=100 evaluation, where each active client predicts on the full shared test set
every round. This is a planning limit. GPU memory use and runtime will be
measured on the actual job. The intended allocation checks CUDA and records
its peak allocated and reserved GPU memory for each case.

## 2. Prepare the script and inputs

Transfer the ZIP and its checksum sidecar into
`/datastore/quyennh/VanQuy`. From that directory, verify and extract:

```bash
sha256sum -c FedMRL_DAGSNet_seed42.zip.sha256
unzip FedMRL_DAGSNet_seed42.zip
cd FedMRL_DAGSNet_seed42
source private.env.sh
"$DACN_PYTHON" tools/manage.py verify-package --root .
"$DACN_PYTHON" check_environment.py
```

The configuration names the existing VanQuy venv interpreter and Slurm
account. The job uses that interpreter directly. Four canonical processed CSVs
and 12 partition maps are packaged. The runner uses explicit paths to those
files. The Kaggle notebook remains the source for the scientific code and the
Excel sheet builders.

## 3. Submit the intended workload

`submit.sh` is the real submission entry point. After verifying the package and
reviewing the resource request, check the account queue, the one-hour submission
interval and any shared-account restrictions. Keep the printed job ID and suite
ID. GPU preflight is part of the intended allocation.

## 4. Monitor

Check `squeue -u "$USER"` and follow `runs/SUITE_ID/slurm.out` and `slurm.err`.
Each case also writes a log under `runs/SUITE_ID/runs/CASE_ID/`. A failure stops
the suite and preserves already completed reports and checkpoints.

## 5. Verify and back up

Check the terminal scheduler state and exit code with `sacct`. A successful
suite has status COMPLETE, 12 completed entries in `coverage_seed42.json` and
two updated dataset workbooks in `reports/`. Excel includes final-round metrics,
the round trajectory and the labeled mean-client confusion matrices. The
matrix is averaged independently of the scalar metrics.

Each case saves the round checkpoints for the shared auxiliary, the latest
complete personalized FP32 fleet, and a final INT8 private fleet bundle that
also contains the corresponding auxiliary and projector states. Pair the
latest FP32 fleet with its equal-round server checkpoint. The artifacts support
inference and auditing. Automatic training resume is unavailable.

From the laptop's WSL copy of the package, invoke the backup helper with the
completed suite ID. It verifies file coverage, sizes and SHA-256 before
reporting success. The destination is
`C:/Users/vanqu/Hoc_tap/DACN/HPC_Backups/FedMRL_DAGSNet_seed42`. Remote files
are retained. Review both logs and the verified backup before any cleanup.

For the existing FedMRL and DAGSNet reconstruction details, see the report
in `provenance/`.
