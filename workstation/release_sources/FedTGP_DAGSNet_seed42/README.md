# FedTGP + DAGSNet, seed 42

## 1. Choose resources

The prepared Slurm allocation is one normal-partition H200 MIG slice
(`gpu:2g.35gb:1`), four CPUs, 16 GB host RAM, and a 36-hour maximum.
These are planning estimates. Actual GPU memory, host RAM and wall time are
measured on the workstation. Each of the 12 cases runs in sequence.

Both CIC-IoV2024 and Trust-IoV use K=10 and K=100, with Dirichlet alpha
0.5, 0.1 and 0.01. CIC runs 10 rounds and Trust runs 30 rounds. Training
uses the project DAGSNet batch size 64, window 16 and one local epoch, and
FedTGP's prototype weight 10, server SGD learning rate 0.01, 100 server
epochs, server batch size 10 and adaptive margin cap 100. The runner records
the actual local rate in each case and every server checkpoint.

The local SGD learning rate is `1e-6` for CIC-IoV2024 and `0.01` for Trust-IoV.
The CIC setting is a benchmark adaptation for DAGSNet. Rates `0.01`,
`0.001` and `0.0001` produced nonfinite server loss on a raw-byte CPU fixture.
The smaller setting was chosen based on numerical stability. Record it as
part of the benchmark configuration when comparing results.

## 2. Prepare the package

Upload the ZIP and its SHA-256 sidecar to the authorized VanQuy directory.
Verify the ZIP there with the sidecar before extracting into its own
`FedTGP_DAGSNet_seed42` directory. The four processed CSVs and 12 partition
maps are included. The runner resolves them relative to the package via
explicit paths. Keep the packaged source and data together for verification.

The existing `/datastore/quyennh/VanQuy/venv/bin/python` and Slurm account
`uit` are configured in `private.env.sh`. There is no dependency installer.
From the extracted package directory, these commands check the package and
the pinned environment without queuing a job:

```bash
source private.env.sh
"$DACN_PYTHON" tools/manage.py verify-package --root .
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended workload

**REAL SUBMISSION:** running the package's `bash submit.sh` queues one Slurm
job for all 12 cases, using the resource request above. The operator runs it
after reviewing the request and observing the university account's submission
interval and queue limits. The launcher checks known project submissions.
The intended job performs the CUDA preflight.

## 4. Monitor

The submission returns a job ID, suite ID and output directory. Use
`squeue -u "$USER"` or `scontrol show job JOB_ID`. The suite log is in
`runs/SUITE_ID/slurm.out`, with errors in `slurm.err` and a log in each case.

## 5. Review results and back up

Each case writes the complete round history in JSON, an Excel report, every
round's prototype generator and global prototypes, and the latest full
private client fleet. The latest client file is replaced each round and pairs
with the matching server round; earlier rounds retain server states and
metrics. The launcher updates the two consolidated dataset workbooks after
each completed case. Reported FedTGP scalar metrics are client averages,
and the separately averaged confusion matrix is diagnostic.

Check the final Slurm state, both logs, suite coverage and final artifacts.
After completion use `backup_to_laptop.sh SUITE_ID` from the local WSL copy
of this package. The helper copies the complete run, verifies it against
the remote manifest, and retains the workstation copy. There is no automatic
resume or cleanup.

FedTGP preserves the notebook's existing target: author-code sample MSE in
client training, printed Eq. (9) margin, and nearest learned prototype
evaluation. DAGSNet is the existing compact reconstruction. See the source
provenance and local validation included in the archive for scope and limits.
