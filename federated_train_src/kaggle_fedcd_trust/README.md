# Run FedCD on Trust-IoV (episode partition) in Kaggle

Baseline rerun of FedCD under the current Trust-IoV protocol, so it can be compared
with HC-FedIoV V4Gen. The controllers, handoff, claims and unattended wrapper are the
same as in [../kaggle_v4gen_trust](../kaggle_v4gen_trust/README.md); only the case list,
the notebook and the inputs differ.

- Criteria, written before any result: [CRITERIA.md](CRITERIA.md).
- Scope: 6 homogeneous backbones x K = 10 and 100 x alpha 0.01/0.1/0.5 x seeds
  42/1042/2042 = 108 cases, 30 rounds each. Cases run backbone by backbone,
  StandardMLP first, and the three seeds of one cell run back to back.
- Notebook: [FedCD_TrustIoV_Episode.ipynb](../Src/FedCD_TrustIoV_Episode.ipynb), built by
  `build.py`. The runner `fedcd_trustiov.py` is the frozen FedCD script up to its
  simulation orchestrator, verbatim, followed by `episode_core.py` (data path,
  resumable case runner, command line).
- Inputs: `kaggle_upload/fedcd-trustiov-inputs` (official train/test CSV files,
  episode window maps for K = 10 and 100, and the FedCD proxy splits), checksums in
  `INPUTS.json`. Maps live in `data/`; `tools/build_episode_maps_k.py` and
  `tools/build_proxy_split.py` rebuild them.
- Claims directory: `FedCD_Trust_claims`.

## Run in the Kaggle browser

Import [FedCD_TrustIoV_Episode_Browser.ipynb](../Src/FedCD_TrustIoV_Episode_Browser.ipynb)
into a private notebook. Attach a private Kaggle dataset made from
[fedcd-trustiov-browser-inputs.zip](../../kaggle_upload/fedcd-trustiov-browser-inputs.zip).
The notebook accepts the ZIP or its contents with the internal directory
layout preserved. The first cell verifies all 14 input files.

The fourth cell contains the experiment list. Its default selection uses
StandardMLP, Standard1DCNN and StandardGRU at 10 and 100 clients, with all
three alphas and seeds 42, 1042 and 2042. That selects 54 cases. The full
homogeneous matrix, including the other three backbones, contains 108 cases.

The first cell verifies the inputs. Enable the GPU and save and run to train
each selected case for all 30 rounds. Notebook sessions run the selected
cases sequentially. If you need to plan a shorter segment, choose a lower
STOP_AFTER_ROUND. To continue that segment, attach its successful output
and map each case ID to its exact directory in RESUME_FROM.

Final results are under /kaggle/working/fedcd_trustiov. The browser notebook
exports the original three-sheet report per seed and a separate round-30
comparison. The comparison fills the mean and sample standard deviation only
when all three seeds have completed a configuration.

Local browser-port checks used IPython transformations and py_compile for all
five cells, verified SHA-256 in both ZIP and extracted input layouts, and
verified round-30 report coverage and confusion matrix labels using 108
fixture cases. The extracted runner completed a one-round CPU pilot for each
seed on sampled official inputs. No browser notebook was uploaded or run on
Kaggle during preparation.

## Commands

From the repository root, in a PowerShell window where the account holder entered
their own token:

```powershell
$Suite = "federated_train_src/kaggle_fedcd_trust/automate_suite.py"
& ./.venv-kaggle/Scripts/python.exe -B $Suite upload-inputs --submit
& ./.venv-kaggle/Scripts/python.exe -B $Suite prepare --directory HPC_Backups/FedCD_Trust_Episode
powershell -ExecutionPolicy Bypass -File federated_train_src/kaggle_fedcd_trust/run_suite_unattended.ps1 -Directory HPC_Backups/FedCD_Trust_Episode
```

`prepare` accepts `--models` and `--clients` to select part of the 108 cases.

## Verification (2026-12-19, laptop CPU)

- K = 100 episode maps rebuilt byte-identical to the V4Gen release; K = 10 maps built
  by the same builder with only the client count changed.
- Training features, labels and test windows equal the V4Gen Trust-IoV loader. Each
  FedCD client holds exactly its V4Gen windows minus its proxy block (149,034 of
  157,048 windows at K = 100, alpha 0.1).
- The training round differs from the frozen loop only in checkpoint bookkeeping.
- Two-round CPU pilots ran for all six backbones at K = 10 and K = 100.
- Paused-and-resumed runs equal uninterrupted runs in round-3 weights and every
  round metric (StandardMLP and LightweightBERT).
- Mocked Kaggle with real notebook execution: chained sessions, quota exhaustion and
  an account handoff gave the same 30-round results as uninterrupted local runs.
- Kaggle GPU runtime and formal scores are unmeasured.
