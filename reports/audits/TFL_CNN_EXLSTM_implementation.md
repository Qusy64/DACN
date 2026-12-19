# TFL EX-LSTM integration

Date: 2026-11-09 (Asia/Saigon).

## Implementation and scope

`federated_train_src/Src/TFL.ipynb` now embeds the established EXLSTM
backbone and registers it in the existing model builder and CLI. Its ordinary
trainable class head, `(logits, raw128)` output and `latent_dim=128` are retained.
No feature normalization, frozen-prototype head, auxiliary model or additional
local objective was introduced. The current method label is TFL; internal
script/result prefixes retain tfl_cnn for compatibility.

The three EXLSTM classes match the executable AST of the shared
`federated_train_src/models/ex_lstm.py`: two bidirectional layers with 64 then
32 units per direction; sigmoid gates and ReLU cell operations; raw recurrent
hidden states and interpolated layer outputs; directional dot attention;
temporal softmax and weighted concatenated context; dropout 0.3; linear64-to-128
adapter; and a trainable linear class head. All sixteen parameter tensors
receive gradients and both tiers of aggregation. There are no model buffers.
Parameter counts are 87,686 for CIC-IoV2024 and 86,916 for Trust-IoV.

EXLSTM remains the previously selected recurrent-attention reconstruction
documented in `EXLSTM_selected_configuration.json`. Its activation, missing
cell-update operator, directional widths and pooling interpretations remain
explicit choices; the VAE is excluded. Numeric 16-frame input and latent128
are benchmark controls. Exact recovery of an unavailable author implementation
or the complete source-paper detector is not claimed.

All four earlier classifier definitions and the executable data, training,
context, aggregation, evaluation, metric and checkpoint calculations retain
their previous source. Removing only the additive EXLSTM classes, factory/CLI
choice and conditional classifier metadata restores the complete original
simulator executable AST, ignoring documentation. Independent read-only review
confirmed this boundary and found no new defect.

## TFL method and reconstruction target

The source is Zhou et al., *Two-Layer Federated Learning With Heterogeneous
Model Aggregation for 6G Supported Internet of Vehicles*, IEEE TVT70(6),
5308-5317, 2021, DOI10.1109/TVT.2021.3077893. Relevant evidence is Sections
III-IV, Eqs. (1)-(9) and Figs.1-3, PDF pages 4-6. The prior
`TFL_CNN_paper_review.md`, `TFL_CNN_implementation_plan.md`, selected
configuration and original notebook report document the reconstruction.
The local paper and source hashes were refreshed in this task.

Here "two-layer" refers to vehicle-to-RSU and RSU-to-cloud aggregation.
Within a run, every client uses the same architecture/state layout. The
aggregation implementation groups trainable parameters and buffers
dynamically, without requiring convolution layers or CNN-specific key names.
EXLSTM's sixteen trainable tensors and empty buffer tuple fit that contract.

The retained parameter rules are:

    distance_ij = Euclidean latitude/longitude distance
    drive_i = (theta_i / 90) * ln(speed_i)
    delta_ij = distance_ij / sum_group(distance_uj) + drive_i
    RSU_j = sum_i(delta_ij * client_parameters_i) / J_j
    xi_j = (J_j / configured_K) * ln(P_RSU_j / P_cloud)
    global_next = sum_j(xi_j * RSU_j) / M_active

All EXLSTM parameters, including recurrent weights/biases, the latent adapter
and classifier, use the same signed rules. No absolute value, sign repair,
sample weighting or sum-of-weights normalization is applied to parameters.
Earlier models' nonparameter buffers retain their separate positive
training-window-count aggregation rule, including per-tier integer casts.

Local training remains ordinary CE and fresh plain SGD, default lr 0.005,
momentum 0, weight_decay 0, with no scheduler, gradient clipping or persistent
optimizer. Each eligible client loads the same round broadcast. One working
model is reused sequentially with independent RSU accumulators. The minimum
two-window eligibility and canonical batch-tail/singleton rules also remain
in force for EXLSTM, despite its lack of BatchNorm.

The paper does not uniquely specify the cloud computation. The specification
is silent on this detail; the already authorized D01 cloud mean is a declared
completion. D02 distance-index interpretation, D03/D04 synthetic acquisition
context and five-RSU topology, D05 optimizer and D06 buffer policy remain
documented gap resolutions. D07-D12 retain benchmark stopping, scope,
participation, CE, backbone adaptation and global-model evaluation choices.
This remains a paper-guided reconstruction rather than an author-code release,
original image experiment, deployed 6G system or cryptographic implementation.

The frozen METHOD_SPEC, D01-D12 decisions, selected-configuration hash and
embedded contexts are unchanged. METHOD_SPEC's original four-model list is
the historical reconstruction target. For EXLSTM only, `method_config.json`
adds a separate `classifier_extension` record, while `effective_run.model`
records the actual classifier. Previous-model configuration sidecars remain
identical. Context hashes remain:

| Fleet | Archived context SHA-256 |
| --- | --- |
| K10 | 291ba08c2ffcdfb091815a673003ed4e8c67ba8560d66b905d2b051ee018b2bf |
| K100 | 1f62bfc7e8b7fc6fb1b570cd4e5714928c28241b6957ed1a11c8c15c1a5c840c |

## Kaggle execution and reporting

Five code cells, ASCII source, exact writefile headers and the account-independent
recursive `/kaggle/input/` resolver are retained. Generated scripts/results use
`/kaggle/working/`; no additional context attachment or account name is needed.
Cell 0 and all cell metadata/outputs are unchanged. Window 16, canonical labels,
train strides 4/2 and test stride 1 retain their existing calculations.

Cell 4 groups all five classifiers together for each dataset/fleet. Only four
EXLSTM entries are active; the sixteen earlier entries are commented for manual
selection. Each active entry runs all three default Dirichlet modes. CIC uses
T10, Trust uses T30, and both use K10/K100. The original CLI invocation, lr 0.005,
batch 512, local_epochs 1, banners and progress lines are unchanged.

Cell 5 follows the inspected FedNH checkpoint-only template with TFL/EXLSTM
substitutions. Its presence/load/state/final-round/macro-F1 checks remain simple.
Every round saves complete CPU global-model state with canonical metadata,
method configuration and context checksum. Per-run sidecars retain exact
`context_manifest.json` bytes, `method_config.json` and
`aggregation_diagnostics.json`. Global-model inference reloads from the saved
state alone. Full optimizer/RNG automatic resume was not added.

Evaluation still uses one global model after cloud aggregation. The JSON's full
metric dictionary, explicit micro scores, MCC, raw confusion matrix and
per-class diagnostics are unchanged. Excel now includes all five classifiers
in Overall, TFL trajectory and Confusion Matrix sections. Existing columns
remain in order; micro precision/recall/F1 and MCC are appended to summary and
trajectory. Per-class aliases remain supported. Legacy missing micro scores
use single-label accuracy; absent MCC stays blank.

Both `CIC-IoV2024_Federated_Report.xlsx` and
`Trust-IoV_Federated_Report.xlsx` retain the canonical Segoe UI layout. Final
summary/diagnostic values use the final round. Cell 4 launches training and
exports; export-only recovery can write/run the exporter from cell 2 against
available result JSON without launching the training cell.

## Validation and review

The review covered three areas:

1. Source/interface: whole-original-simulator preservation, exact shared
   EXLSTM calculations, sixteen trainable tensors/zero buffers, frozen
   reconstruction/context identity and independent read-only diff review.
2. Method/execution: finite CE gradients and actual EXLSTM SGD updates;
   independent signed RSU/cloud oracle across every EXLSTM tensor; twelve
   standalone T2 CPU configurations over both datasets/fleets and all modes.
   All K100 clients were eligible under actual canonical windows, with all
   five RSUs active. All 24 checkpoints strictly reloaded and reproduced
   evaluation metrics. Context bytes/checksums, classifier metadata and
   aggregation sidecars were verified.
3. Regression/reporting: twenty-four paired prior-classifier K10/T2
   configurations yielded 48 identical checkpoint pairs, apart from elapsed
   time, and 72 byte-identical context/configuration/aggregation sidecars.
   Both Excel workbooks were reopened and checked against 60 configuration
   records; each had 30 final rows, 60 trajectory rows and 30 diagnostic sections.
   Metrics, matrices and per-class values matched JSON. All 17 summary columns,
   field order, typography, borders, fills, alignment and number formats
   matched the current canonical FedNH exporter on identical inputs. Of 60
   export records, 36 were actual synthetic CPU configurations and 24 old-model
   K100 records were explicitly constructed export fixtures.

Sixty-two local checks passed. Validation used Python 3.14/PyTorch 2.12.1+cpu.
Writefile headers alone were
stripped before compiling script cells; other cells were transformed with
IPython TransformerManager before `py_compile`. Notebook magics remain.
Runner dispatch, ASCII/peak-token constraints, wildcard/missing partition
paths and the simple checkpoint audit also passed. Path-only tests stop
before training; nested Kaggle paths are remapped only in test copies.

Evidence: `scratch/tfl_exlstm_integration/validation.json`, original snapshot,
integration/validation scripts, synthetic result JSON, source hashes,
independent review, compiled audit copies and CLI logs. Temporary synthetic
weights and workbooks are removed after verification. Real CSV paths are
checked separately and do not constitute real-data training.

Notebook SHA-256:
`4971fba07083fcc2a92ebc2cfd03ae9d3556778951240a49d68ab3bf6b817024`.
Only TFL.ipynb, this report, supporting evidence and AGENTS.md were changed.
No live Kaggle/GPU or full real-data T10/T30 benchmark was run. Next: the user
executes the selected EXLSTM suite and reviews the final-round artifacts.

Naming update, 2026-11-09: the user renamed the notebook to TFL.ipynb. All
TFL-CNN labels in its source now read TFL, including console, Excel and new
JSON/checkpoint method tags. The exporter also maps legacy result tags to
TFL, so existing results remain in the same report section. Internal technical
names and archived context/configuration references remain unchanged.
The 62 execution checks above apply to the pre-label-change hash72a576...
recorded in their validation evidence. The label-only simulation comparison,
five-cell compilation and 60 mixed-identity Excel fixture records passed
separately; no training was repeated. Rename evidence:
`scratch/tfl_label_rename/validation.json`.
