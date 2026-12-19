# FedSA EX-LSTM integration

Verified locally on 2026-11-08. The authorized method is FedSA.

## Implementation

`federated_train_src/Src/FedSA.ipynb` now embeds the previously selected
EX-LSTM recurrent-attention backbone. It exposes `(logits, latent)`,
`extract_features`, `latent_dim=128`, and a trainable linear `head`.
FedSA directly calibrates that same head on its semantic anchors.
Features remain raw128, following this notebook's existing classifiers.

The three added classes match the executable AST of
`federated_train_src/models/ex_lstm.py`: bidirectional layers with 64 then
32 units per direction; sigmoid gates and ReLU cell operations; raw hidden
recurrence with interpolated hidden outputs; directional dot attention;
temporal softmax and weighted context; dropout 0.3; linear64-to-128 adapter;
and a class head. Parameter counts are 87,686 for CIC-IoV2024 and 86,916
for Trust-IoV. The VAE is excluded, following the user's selected scope.

These are the established reconstruction choices in
`reports/audits/EXLSTM_selected_configuration.json`, informed by the
Laghari SIoV-IDS paper, Sections 3.1.2-3.1.3, Section 4.1 and Table 2.
The paper's conflicting activation descriptions, missing cell-update
operator, directional widths, and attention pooling remain explicitly
interpreted choices. This is a paper-guided backbone reconstruction;
exact original author-code or full VAE-detector reproduction is not claimed.

All four previous classifier definitions and the executable FedSA loss,
client training, server aggregation/evaluation, data preprocessing and
resolver retain their prior calculations. A whole-simulator AST comparison
matches the original after removing only the new classifier classes,
factory/CLI branch, extra recorded metrics and checkpoint fields.

## Paper correspondence and inherited qualifications

The supplied paper is *FedSA: A Unified Representation Learning via
Semantic Anchors for Prototype-based Federated Learning*, Zhou et al.,
AAAI-25. Its PDF page 3 defines separate feature extractors and classifiers;
PDF pages 4-5 describe anchor regularization, margin-enhanced contrastive
learning, classifier calibration and EMA updates, Eqs. (5)-(10).
Page 5 was also rendered and visually inspected. The inherited AAAI-2024
label was corrected to AAAI-2025 in comments/docstrings.

EX-LSTM supplies the common-dimensional features and classifier these
components require. FedSA retains private client models and exchanges
class prototypes/anchors. It adds no EX-LSTM-specific FL objective,
weight averaging, feature normalization or inference rule. The default
weights remain lambda_1=0.1, lambda_2=0.01, lambda_3=1.0, alpha_ema=0.9.

This task extends the existing IoV benchmark implementation; it does not
establish exact equivalence to an original author repository. Inherited
qualifications are preserved and exposed here:

- Printed Eq. (5) sums class distances; the notebook averages the distances
  of classes present in each minibatch. Its training prototypes and margins
  are minibatch estimates rather than full-client means from one model state.
- Prototype collection uses another feature pass after each optimizer step
  in the last local epoch while the model is in training mode. Uploaded
  prototypes therefore combine successive model states and dropout draws.
- The paper's Semantic Anchors description calls the embedding trainable.
  The notebook initializes it once under `no_grad`, normalizes its outputs,
  and subsequently updates anchors by EMA. An author-code training schedule
  for that embedding was not established in this review.
- Printed Eq. (3) contains an outer client-count factor; the notebook uses
  the conventional per-class sample-count weighted mean without that extra
  factor. The existing interpretation is retained.
- The classification term uses the existing class-balanced focal loss,
  Adam optimizer and IoV processing, rather than reproducing the paper's
  complete image-data experimental setup.

Thus the integration preserves the established FedSA benchmark recipe and
its core components. It should not be described as an unqualified exact
reproduction of every printed expression or the paper's entire pipeline.

## Notebook execution and artifacts

All five cells remain code cells. Cell 0 is unchanged. Cells 1 and 2 retain
their exact Kaggle writefile headers. The resolver recursively searches
`/kaggle/input/`, independent of account name, and writes below
`/kaggle/working/` in Kaggle. Existing local fallbacks are unchanged.

Cell 4 (index 3) lists all twenty model/dataset/fleet entries, grouped by
dataset and fleet. Only the four EXLSTM entries are active; sixteen prior
entries remain available as comments. The retained CLI defaults run all
three Dirichlet modes, giving twelve selected configurations. CIC uses
T=10 and Trust uses T=30. Window16, canonical strides and labels are retained.
Running cell 4 launches training and then exports Excel.

Cell 5 uses the inspected canonical FedNH checkpoint-audit template with
FedSA/EXLSTM substitutions: presence, successful loading, nonempty tensor
state dictionary, expected final round and final macro-F1. It contains no
prototype reconstruction, model regeneration or cross-artifact test suite.

The original FedSA checkpoints stored anchors and metrics without any model
weights. Each round now also stores `model_state_dict` as CPU clones of
client 0's model, `model_state_client_id=0`, and
`evaluation_scope="mean_client_confusion_matrix"`. Existing keys remain.
There is no aggregated FedSA server model to save. This named representative
state supports the canonical weight audit; anchors and one client model
cannot recover all client models, reproduce fleet evaluation, or resume
the whole training process. Full fleet/resume checkpointing was not added.
Each `round_{r:02d}.pt` is retained. Reporting selects the final round.

FedSA's native evaluation averages the clients' confusion matrices over the
common test set and derives metrics from that averaged matrix. It does not
average prediction probabilities or individual client macro-F1 values.
The evaluation rule and associated runtime cost are unchanged.

## Excel coverage

Both `CIC-IoV2024_Federated_Report.xlsx` and
`Trust-IoV_Federated_Report.xlsx` retain the canonical Segoe UI layout and
Overall, FedSA trajectory and Confusion Matrix worksheets. All five
classifiers are included wherever valid result JSON is found. Existing
column order is retained; micro precision, recall, F1 and MCC are appended
to the summary and trajectory. Accuracy and all macro/weighted metrics,
test/train losses, round and trajectory timing remain available.

New JSON/checkpoint metrics include explicit micro scores and the raw
confusion matrix. In single-label multiclass evaluation, the three micro
scores equal accuracy. Older JSON without explicit micro scores falls back
to its saved accuracy. Existing per-class aliases are retained.

Fleet-averaged confusion matrices can contain fractions. Excel now stores
those numeric values directly and displays up to four decimal places,
instead of rounding them to integer counts. Per-class tables retain
precision, recall, F1, FPR, FNR and support. Older records without a raw
matrix still export their available per-class diagnostics.

For export-only recovery, cell 2 writes the exporter; invoking that exporter
against available JSON does not require running the training cell. The
existing summary-file cache behavior is retained; it skips already present
mode summaries and is not training-state resume.

## Validation and evidence

Validation used Python 3.14 and PyTorch 2.12.1+cpu. Fifty-four recorded checks
passed, including final comment cleanup and compilation:

- Exactly five code cells, exact headers, preserved cell metadata/outputs,
  ASCII-only source, no peak-selection token, and final-round audit template.
  Script cells were compiled after stripping only their writefile header;
  other cells were transformed with IPython's TransformerManager before
  `py_compile`. Actual notebook magics remain unchanged.
- Shared-backbone AST identity and identical outputs after state transfer
  for both schemas; attention normalization; all-parameter finite gradients
  through the full FedSA objective; weighted-prototype/EMA oracle checks.
- Twelve actual standalone EXLSTM CPU configurations, two rounds each,
  both datasets/fleets and all three modes. K=100 fixtures contain 100
  active clients. All 24 round checkpoints strictly reload the saved model
  state and retain finite anchors and matching JSON metrics.
- Twenty-four paired prior-classifier CPU configurations, both schemas,
  K=10, all splits, two rounds. All 48 original/new checkpoint pairs retain
  identical anchors and original metrics apart from elapsed time. All 240
  final private-client model pairs are bitwise identical.
- Recursive account-independent input fixtures, partition wildcard fallback,
  four active/twenty available runner entries, and canonical audit behavior.
  The live local resolver also found both datasets' CSV paths; these real
  datasets were not used for benchmark training in this task.
- Both Excel workbooks were reopened. Each had 30 final rows, 60 trajectory
  rows and 30 diagnostic sections covering every model/fleet/split. All
  metric, fractional matrix and per-class values matched the input JSON.
  Coverage comprised 36 actual synthetic CPU configuration records and
  24 explicitly constructed old-model K=100 export fixtures. Older JSON
  and LightweightBERT export coverage also passed.

Evidence: `scratch/fedsa_exlstm_integration/validation.json`,
`synthetic_results.json`, `before.json`, reproducible integration/validation
scripts, compiled audit copies, rendered source page and CLI logs.
Temporary synthetic weights and workbooks were removed after verification.

Final notebook SHA-256:
`a96f9b01c116e7bd48c4ba36be99dc03779e01de95c64828fe54e5a3af596e7c`.
Only FedSA's notebook, this report, supporting evidence and AGENTS.md were
changed. No live Kaggle/GPU benchmark, T10/T30 real-data training or actual
benchmark-result review was performed. Next: the user runs the selected
Kaggle suite and reviews the final-round artifacts.
