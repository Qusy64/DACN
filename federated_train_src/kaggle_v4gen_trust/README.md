# Run HC-FedIoV V4Gen on Trust-IoV in Kaggle

This folder is the Trust-IoV counterpart of [../kaggle_v4gen](../kaggle_v4gen/README.md).
The controllers, handoff, claims and unattended wrapper work the same way; only the
dataset constants differ. The CIC-IoV2024 folder is left unchanged so its running
campaign is not affected.

- Notebook: [HCFedIoV_V4Gen_TrustIoV.ipynb](../Src/HCFedIoV_V4Gen_TrustIoV.ipynb), built by
  `build_notebook.py` from the frozen release `workstation/HCFedIoV_V4Gen_3seeds`.
- Scope ([CRITERIA.md](CRITERIA.md)): K = 100, the StandardMLP homogeneous fleet and the
  mixed fleet, alpha 0.01/0.1/0.5, seeds 42/1042/2042, control and generator arms:
  36 cases (18 per fleet), 30 rounds each, episode partition, five behaviour features,
  batch 64.
- Inputs: `kaggle_upload/v4gen-trustiov-inputs` (official train/test CSV files and the
  three episode window maps, checksums verified against the release manifest).
- Claims directory: `V4Gen_Trust_claims`, separate from the CIC-IoV2024 claims.

From the repository root, in a PowerShell window where the account holder entered
their own token:

```powershell
$Suite = "federated_train_src/kaggle_v4gen_trust/automate_suite.py"
& ./.venv-kaggle/Scripts/python.exe -B $Suite upload-inputs --submit
& ./.venv-kaggle/Scripts/python.exe -B $Suite prepare --directory HPC_Backups/V4Gen_Trust_Mixed --fleet mixed
powershell -ExecutionPolicy Bypass -File federated_train_src/kaggle_v4gen_trust/run_suite_unattended.ps1 -Directory HPC_Backups/V4Gen_Trust_Mixed
```

`--fleet` selects `mixed`, `homogeneous` or `both`. The homogeneous Trust-IoV fleet is
also queued on the workstation (Slurm job 468408).

Verification on 2026-12-19: all 36 case configurations equal the release's Trust-IoV
cases apart from the case label; CPU pilots (32 windows per client) of the mixed
generator arm and the homogeneous control arm trained, wrote the Trust-IoV workbook,
and a run resumed after round 1 matched the uninterrupted run in every round metric
and in the round-2 server weights. Kaggle GPU runtime is unmeasured.
