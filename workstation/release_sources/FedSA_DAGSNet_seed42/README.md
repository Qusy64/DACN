# FedSA with DAGSNet, seed 42

This package runs only the currently selected experiment. The original Kaggle
notebook is preserved. Training, all six classifier definitions, preprocessing,
losses, aggregation and fleet evaluation are copied from that notebook. The
standalone script adds explicit path arguments to the CLI only. The inherited
scientific qualifications are in `provenance/inherited_method_qualifications.md`.

## What to upload

Upload `FedSA_DAGSNet_seed42.zip`, then extract its single top-level folder inside
your allocated datastore directory, for example:

```text
/datastore/YOUR_USER/VanQuy/FedSA_DAGSNet_seed42/
```

The actual allocated directory can differ. Keep all account information private.
The archive includes the four original processed CSVs, all 12 existing partition
maps, Python sources, launchers, source provenance and local validation evidence.
It excludes credentials, environments, caches, previous results and other methods.
Verify the ZIP against its `.sha256` sidecar before extraction. After extraction,
use `python3 tools/manage.py verify-package` to check its contents.

For example, upload from laptop PowerShell using your private SSH alias:

```powershell
scp C:\Users\vanqu\Hoc_tap\DACN\workstation\releases\FedSA_DAGSNet_seed42.zip YOUR_USER@HPC_ALIAS:/datastore/YOUR_USER/VanQuy/
scp C:\Users\vanqu\Hoc_tap\DACN\workstation\releases\FedSA_DAGSNet_seed42.zip.sha256 YOUR_USER@HPC_ALIAS:/datastore/YOUR_USER/VanQuy/
```

In your own SSH session, after ensuring the allocated directory exists:

```bash
cd /datastore/YOUR_USER/VanQuy
sha256sum -c FedSA_DAGSNet_seed42.zip.sha256
python3 -m zipfile -e FedSA_DAGSNet_seed42.zip .
cd FedSA_DAGSNet_seed42
python3 tools/manage.py verify-package
cp private.env.sh.example private.env.sh
```

Edit `private.env.sh` privately before submission. Do not overwrite an existing
package with active runs; use a new release directory for a revised package.

## Environment

Use Python 3.12 or later and the versions listed in the two requirements files.
Local validation used Python 3.14.6 and CPU PyTorch 2.12.1. The workstation needs
CUDA-enabled PyTorch of the same base version; a CPU wheel is insufficient.
We have not inspected your workstation's driver or tested its GPU environment.

Prefer an administrator-provided GPU environment. If creating one, select the
official PyTorch CUDA wheel index compatible with the installed driver:
https://pytorch.org/get-started/locally/ . Configure `TORCH_INDEX_URL` and run
`bash setup_env.sh` only where the university permits environment provisioning.
The environment/cache stay within this datastore folder. No training runs on the
login node. If a required wheel/version is unavailable, stop and review the
environment; do not silently change package versions for production experiments.

Copy `private.env.sh.example` to `private.env.sh` ON THE WORKSTATION and fill in
your allocated Slurm account and GPU Python path privately. These fields are not
requested by the assistant. The local package contains placeholders only.

## Run one pilot, then the 12 production scenarios

From the package directory on HPC, submit a labeled one-round CUDA pilot:

```bash
bash submit.sh --dataset ciciov --clients 10 --alpha 0.5 --pilot
```

This is an execution/memory/runtime probe on the actual data. It is NOT a completed
10-round benchmark and is excluded from consolidation. Review `slurm.out`,
`slurm.err`, `status.json`, `environment.json` and `gpu_memory.json` in its run
directory. `nvidia-smi.txt` captures GPU information; MIG utilization can be N/A.
Use measured time to judge the 72-hour limit before larger runs. A K100 pilot is
also available by passing `--clients 100`. Do not infer K100 capacity from K10.

Back up the pilot using the next section. Then submit one production case, e.g.:

```bash
bash jobs/ciciov_k10_alpha_0.5.sh
```

There are 12 named `.sh` launchers: CIC/Trust x K10/K100 x alpha0.5/0.1/0.01.
`scenarios.json` lists all cases. CIC uses 10 rounds; Trust uses 30 rounds.
All use seed42, batch64, E1, lr0.001, lambda_1=0.1, lambda_2=0.01,
lambda_3=1.0 and alpha_ema=0.9, exactly as the source runner/defaults.
No other seed, classifier, method, input scaling or learning-rate tuning is run.

The submitter prints BOTH a Slurm job ID and a unique run ID. Use:

```bash
squeue -u "$USER"
scontrol show job JOB_ID
sacct -j JOB_ID
```

Start with the `normal` partition, one `2g.35gb` MIG slice, 8 CPUs and 64 GB RAM.
The supplied script requests up to 72 hours. It uses Slurm's GPU visibility.
Jobs are deliberately serial until the previous execution is backed up and
verified. The wrapper enforces a one-hour submission gap and a 10-GiB free-space
floor. Also obey any stricter account-wide limits, including other users/jobs.
The university guide specifies at most three concurrent jobs/account and 50
submitted/pending jobs/user; this package does not use arrays or bypass limits.

Each job runs ONE alpha, bounding failure/retry scope. No automatic training
resume exists. Restart an interrupted configuration with a new attempt after
backing up its available logs/checkpoints. Do not shorten T or modify batch size
to hide a timeout/OOM. If one configuration cannot fit 72 hours, stop and design
a separately validated continuation mechanism.

## Back up after every execution, then clear only its verified directory

Run `backup_to_laptop.ps1` from PowerShell ON YOUR LAPTOP, with VPN/network access
and sufficient local space. Keep the laptop awake until the transfer completes.
Use placeholders privately; an SSH config alias can define custom ports/keys.

```powershell
.\backup_to_laptop.ps1 -Server HPC_ALIAS -UserName YOUR_USER `
  -RemoteRoot /datastore/YOUR_USER/VanQuy/FedSA_DAGSNet_seed42 `
  -RunId RUN_ID
```

Default laptop destination:

```text
C:\Users\vanqu\Hoc_tap\DACN\HPC_Backups\FedSA_DAGSNet_seed42\RUN_ID\
```

The helper first requires `sacct` to confirm the job is terminal, then seals all
files, including final Slurm logs, with a SHA-256/size manifest. It downloads to
a staging directory, checks every file, moves the verified copy to its final
local destination, and uploads a receipt. Transfers retry up to three times;
SCP retries recopy files rather than resume byte offsets. Failed checks retain
remote originals and local partial downloads. No archive of the large output
tree is created on HPC, avoiding an extra full-size copy.

After reviewing the verified backup, repeat the same command with `-ClearRemote`.
Cleanup requires the matching laptop receipt, matching current remote checksums,
and a terminal scheduler state. It can remove only that one run below `runs/`.
Code, input datasets, environments and receipts remain. No password/key is stored
in this package and the assistant never connects to your school account.

If the login Python is older than 3.9, pass `-RemotePython` with the full path to
your prepared environment's Python. Use `-LocalPython` if your laptop uses a
different Python command. If `sbatch` itself fails, its failure record can also be
backed up and safely cleared. A stale `control/submit.lock` after a machine crash
requires manual inspection before removing that EMPTY lock directory; never
remove a lock while another submission is active.

Your laptop must be reachable only as a client initiating the transfer. It needs
no inbound SSH server. Backup is an explicit command, not an unattended service.
If the laptop is offline, original files remain and the next submission is held.

## Results and final consolidation

Each run retains the source snapshot, configuration/input hashes, environment,
all `round_XX.pt` checkpoints, raw JSON, final packed fleet, and its Excel report.
Ordinary checkpoints represent client0 and anchors; they are not a full fleet
or optimizer/RNG resume snapshot. The final packed file retains all clients for
final inference reproduction. The original evaluation semantics remain:
FedSA derives metrics from the mean client confusion matrix, with labeled raw
fractional cells. Reported Support is integer; matrix entries remain unrounded
numeric values displayed to four decimal places. The report includes accuracy,
micro/macro/weighted precision/recall/F1, MCC, losses, timing and class diagnostics.

When all 12 production backups are verified, consolidate ON YOUR LAPTOP:

```powershell
python tools/consolidate.py `
  --backups-root C:\Users\vanqu\Hoc_tap\DACN\HPC_Backups\FedSA_DAGSNet_seed42 `
  --output C:\Users\vanqu\Hoc_tap\DACN\HPC_Backups\FedSA_Reports_seed42
```

This writes both dataset workbooks in the original format and a coverage JSON.
It refuses incomplete suites, duplicate completed attempts, mixed seeds and
existing reports unless `--overwrite` is supplied. Put only one selected completed
attempt per configuration in the input folder. Pilot/failed runs are excluded.
Individual job reports are available immediately; they need no consolidation.

No seed1042/2042 experiments are included. No full-data, GPU, SSH or actual Slurm
execution was performed during local package preparation. Refer to the supplied
validation report for the exact CPU/fixture checks and their limits.
