# DACN: federated intrusion and misbehaviour detection for the Internet of Vehicles

Research code, documents and results comparing published federated learning methods
with our method, HC-FedIoV, on CIC-IoV2024 (in-vehicle CAN bus) and Trust-IoV
(vehicle-to-vehicle trust reports), for homogeneous and mixed fleets.

**Start with [ONBOARDING.md](ONBOARDING.md).** It describes the problem, both datasets,
the Trust-IoV labelling issue, the data pipeline and partitions, the experimental
protocol, the methods, the current method (HC-FedIoV V4Gen), results and open problems.

## Data

Datasets and partition maps are not stored in this repository. Ask the group lead for
the data package `DACN_data_<date>.zip` and its `.sha256` file, check it, then extract
it at the repository root:

```powershell
(Get-FileHash DACN_data_<date>.zip -Algorithm SHA256).Hash
Expand-Archive DACN_data_<date>.zip -DestinationPath .
```

The archive keeps repository-relative paths and contains `DATA_MANIFEST.txt` with the
SHA-256 of every file. The group lead rebuilds it with `python -B make_data_package.py`.

## Not in this repository

Datasets and partition maps (data package above), model checkpoints, run logs,
credentials of any kind, and campaigns still in progress.
