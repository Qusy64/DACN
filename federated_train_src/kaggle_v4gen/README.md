# Run HC-FedIoV V4Gen on CIC-IoV2024 in Kaggle

Import [HCFedIoV_V4Gen_CICIoV2024.ipynb](../Src/HCFedIoV_V4Gen_CICIoV2024.ipynb)
into a private notebook. Attach the project's approved CIC-IoV2024 dataset.
The notebook finds the two official CSV files by name below the Kaggle input
root and expects the canonical maps in
`federated_partitions/ciciov/k<clients>/client_indices_dirichlet_alpha_<alpha>.json`.
Cell 1 verifies the selected files against the notebook's SHA-256 manifest.
The corresponding local files are under
[Data_Clients](../../Data_Clients). The notebook contains its Python sources.

1. In the first cell, select fleet type, client count, backbone, alpha, seed and
   arm. For a mixed fleet set `BACKBONE = None`. Each session selects one case.
   See [CRITERIA.md](CRITERIA.md) for the fixed comparison protocol.
2. Run with `EXECUTE = False` to verify and show the inputs. For a real
   experiment, enable the GPU accelerator, set `EXECUTE = True`, then save and
   run the intended notebook version. The default segment ends after round 1
   to measure runtime, including checkpoint writes. The benchmark always ends
   at round 10.
3. After a segment with `state = PAUSED`, save its complete case directory
   under `hcfediov_v4gen_ciciov/runs/` and attach it as a read-only input to
   the next session. Set `RESUME_FROM` to the exact attached case directory
   containing `status.json`, then set `STOP_AFTER_ROUND` to a later round.
   Keep the case settings and library versions the same. Resume requires the
   committed round files, latest server state, and client error-feedback state.
   Budget for the final round's local-model diagnostics. Restore the last
   saved paused segment if a session is interrupted mid-round.
4. A completed case has `state = COMPLETE`, all ten round checkpoints and
   the latest server state, `case.log`, `results.json`, configuration and input
   provenance, and an arm-specific Excel workbook. The workbook contains
   the overview, the round-by-round scores and final labeled confusion
   matrices. Reserve space for intermediate client error-feedback checkpoints,
   especially at 500 clients.

## Combine downloaded results locally

Place the completed case directories inside a common backup folder. Preserve
their status, provenance, results and checkpoints. From the repository root:

```powershell
python -B federated_train_src/kaggle_v4gen/build_notebook.py --stage scratch/v4gen_cic_tools
python -B scratch/v4gen_cic_tools/hcfediov_v4gen_ciciov.py collect --source "HPC_Backups/V4Gen_CIC_Kaggle" --output "reports/V4Gen_CIC_Kaggle"
```

The collector groups workbooks by fleet, client count and backbone. It checks
that every included case reached the final round and that its result matches
the final checkpoint. `coverage.json` lists the finished and missing cases.
Paired comparisons appear in `paired_final.json`, with mean and sample
standard deviation once all three seed pairs are available for an alpha.

The notebook stage, its switches, and the continuation path are separate from the
original Kaggle notebooks and workstation release.

## Unattended continuation from PowerShell

The controller submits one approved case as a sequence of private notebook
versions. It uses the current account, measures the first round, chooses a
conservative segment length, and reserves the last round for a separate
session. Once Kaggle finishes a segment, the controller verifies the output
inventory. The next notebook verifies the predecessor manifest and checkpoint
hashes before loading state. Each segment has a fresh notebook slug and the
controller records its exact version. If a multi-round segment times out,
the controller retries a shorter segment from the last verified state.

In the PowerShell session where you entered your own Kaggle token, prepare the
case from the repository root. Replace the example dataset reference with the
Kaggle reference for the authorized canonical CIC-IoV2024 attachment.

```powershell
$KagglePython = "./.venv-kaggle/Scripts/python.exe"
$Controller = "federated_train_src/kaggle_v4gen/automate.py"
$Campaign = "HPC_Backups/V4Gen_CIC_Kaggle_mlp_k10_alpha001_seed42_gen"

& $KagglePython -B $Controller prepare --directory $Campaign --owner <kaggle-username> --dataset "owner/dataset-slug" --backbone StandardMLP
```

Review `plan.json`. The example is the generator arm, 10 homogeneous
clients, StandardMLP, alpha 0.01, seed 42, and one Kaggle T4 accelerator
allocation. Select a fresh campaign directory for another case or arm.

**Real submission:** run the next command only when ready to launch this plan.
Leave this process and the computer running for automatic continuation.
Stopping the local controller leaves the already submitted Kaggle version
running. Reopen the authenticated PowerShell session and use the same command
to reconnect to the recorded version.

```powershell
& $KagglePython -B $Controller run --directory $Campaign --submit
```

Routine progress is recorded in `state.json`. A confirmed quota exhaustion
pauses the chain, attempts a verified local backup of the last completed
segment and displays a Windows dialog. Other failures remain in the local
state for inspection. The plan owns a single account; subsequent collaboration
uses the last verified output through the project's normal handoff.

```powershell
& $KagglePython -B $Controller status --directory $Campaign
```

Local verification covered the receipt generated from a real CPU pilot
checkpoint, predecessor hash checks, and the generated notebook syntax.
Mocked Kaggle responses exercised recovery after an ambiguous push, a
multi-round timeout and shorter retry, verified backup of the final result,
and stopping on exhausted quota. Live Kaggle source mounting, scheduler
behavior, and the quota dialog have not been exercised remotely.

## Run the full CIC-IoV2024 suite

From the authenticated PowerShell session, prepare all 252 cases. The approved
dataset must have the official CSV files and all nine row maps for client
counts 10, 100 and 500. Use a fresh suite directory.

```powershell
$KagglePython = "./.venv-kaggle/Scripts/python.exe"
$Suite = "federated_train_src/kaggle_v4gen/automate_suite.py"
$Campaign = "HPC_Backups/V4Gen_CIC_All"
$Dataset = Read-Host "Enter the Kaggle dataset reference (owner/dataset-slug)"
& $KagglePython -B $Suite prepare --directory $Campaign --owner <kaggle-username> --dataset $Dataset
```

Review `suite_plan.json`. The plan covers all six homogeneous backbones at
10 and 100 clients and the two mixed-fleet sizes at 100 and 500 clients, with
three alphas, three seeds and both arms. It finishes and backs up each case
before submitting the next one.

**Real submission:** the following command uses the configured Kaggle
accelerator and starts the suite serially. Keep the computer, network and
PowerShell process available.

```powershell
& $KagglePython -B $Suite run --directory $Campaign --submit
```

Use the same directory when restarting the controller. For the same owner
after Kaggle replenishes the quota, add `--resume-after-quota` to the run
command.

For unattended operation, start `run_suite_unattended.ps1 -Directory <suite>`
instead of `run`. It restarts the controller after quota pauses, a full backup
disk, power loss or other exits, and logs to `unattended.log`.

### Command-line only operation and handoffs

Every step works from PowerShell with the token of the person at the computer;
no Kaggle username or browser is needed. `whoami` prints the username of the
token, `upload-inputs --submit` creates that account's private copy of
`kaggle_upload/v4gen-ciciov-inputs`, and `prepare` and `handoff` default to the
signed-in account and its input copy.

`rotation.json` lists the people in turn order, by any name the team uses,
starting with the current holder; it never holds credentials. When the current
account's GPU quota is exhausted, the status and an alert name the next
person. That person enters their own token in a new PowerShell window and runs:

```powershell
& $KagglePython -B $Suite upload-inputs --submit
& $KagglePython -B $Suite handoff --directory $Campaign --submit
```

The handoff verifies every file of the last completed segment held locally,
uploads it as a private dataset of the new owner, rewrites the unfinished case
and the remaining cases to the new owner, and records the transfer in
`suite_status.json`. The next segment attaches that dataset instead of the
previous owner's private notebook output. If no local backup exists, the
previous owner must sign in once more and run the controller so it can back
up the last segment. A mocked Kaggle test covered handoffs mid-case and at a
case boundary, a corrupted local checkpoint, refusal of the old owner, and the
input upload. Live extraction of uploaded folders on Kaggle has not been
exercised.

### Several accounts in parallel

Prepare one suite directory per account side by side, for example
`HPC_Backups/V4Gen_CIC_All` and `HPC_Backups/V4Gen_CIC_All_2`, and run each
from its own PowerShell window with its owner's token. Before a case starts,
its suite claims it atomically in `HPC_Backups/V4Gen_CIC_claims`; a case
already claimed, finished or running in a sibling suite of the same notebook
is skipped. Restart controllers started before claims existed before
starting a parallel suite, so that they claim their next cases too. A mocked
test covered two suites, including one in the earlier status format. The
`status` command shows how many cases each suite has claimed.

Routine progress and any blocked state appear in
`suite_status.json`. The local collector can combine the verified cases
from this suite directory after downloading.
