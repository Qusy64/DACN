# FedPLVM EX-LSTM integration

Date: 2026-11-08 (Asia/Saigon).

## Result and implementation scope

`federated_train_src/Src/FedPLVM.ipynb` now embeds the established EX-LSTM
recurrent-attention backbone and registers EXLSTM in its model-selection
branch and CLI. It returns logits and raw 128-dimensional features, matching
the existing FedPLVM interface. No extra activation, normalization, projection
or method-specific classification head was introduced.

The original MLP, 1DCNN, GRU and LightweightBERT calculations, all FINCH
functions, both prototype losses, client training, server aggregation,
inference, preprocessing, resolver, metrics and checkpoint serialization
retain their prior executable source. A complete AST comparison restores
the original simulator after removing only the EXLSTM classes, model branch
and CLI choice, ignoring qualified docstrings. Independent read-only review
also confirmed this boundary. Cell metadata/outputs and cell 0 are unchanged.

The three embedded EXLSTM classes match the shared
`federated_train_src/models/ex_lstm.py` executable AST. The architecture uses
two bidirectional layers, 64 then 32 units per direction; sigmoid gates;
ReLU cell operations; raw hidden recurrence and interpolated hidden outputs;
directional dot attention and temporal softmax; weighted concatenated context;
dropout 0.3; linear64-to-128 adapter; and a trainable linear class head.
Parameter counts are 87,686 for CIC-IoV2024 and 86,916 for Trust-IoV.

This reuses the previously selected backbone-only reconstruction from the
Laghari SIoV-IDS paper, without the VAE. Its activation, missing-operator,
directional-width and pooling interpretations remain those documented in
`reports/audits/EXLSTM_selected_configuration.json`. It is a paper-guided
reconstruction, not verified exact recovery of an unavailable author
implementation or the complete source-paper detector.

## Method correspondence and retained qualifications

Sources reviewed were the supplied NeurIPS 2024 paper *Taming Cross-Domain
Representation Variance in Federated Prototype Learning with Heterogeneous
Data Domains*, the existing notebook, the earlier
`FedPLVM_method_classifier_review.md`, and local author files
`federated_train_src/FedPLVM/utils/update.py` and `models/resnet.py`.
Source hashes are in the supporting evidence. The local repository snapshot
is the source reference; no claim about the current remote branch is made.

Paper Sections 3-4, Figure 2 and Appendix B Algorithm 1 support a feature
extractor plus classifier, local and server FINCH clustering, and full-model
aggregation. PDF page 6 explicitly uses CE to train the classifier and derive
predictions in Eq. (9), with total loss in Eq. (10). The notebook retains
CE + lambda * (alpha-sparsity contrastive loss + correction), with alpha=0.25,
tau=0.07, lambda=100.0. It aggregates whole models using local sample counts
and clusters the uploaded local centroids on the server. Inference uses the
aggregated global model's classifier logits and argmax.

The earlier audit's material qualifications remain:

- PDF page 6 assumes positive feature vectors for fractional-power cosine
  similarity. The author ResNet returns post-ReLU features. The notebook
  clamps cosine to [1e-7,1] before taking the fractional power; the author's
  `utils/update.py` directly applies the power. EXLSTM's raw linear128 adapter
  allows signed features. Reusing it preserves the existing benchmark
  extension and does not resolve the original positive-feature assumption.
  Signed coordinates alone do not establish an observed negative cosine.
  Adding a new ReLU would change the frozen backbone and was not done.
- The correction follows released author code, 2*MSE(cosine(z, mean(G_y)),1),
  rather than literal printed Eq. (8). The prior audit documents a numerical
  counterexample distinguishing the two objectives.
- Local prototype extraction retains at most 1,500 examples per class.
- `local_epochs` is passed and printed but the inherited loop performs one
  local epoch. The selected E=1 configuration is unaffected.
- Trust-IoV IDs retain division by100 and interaction missing values retain
  zero filling, differing from the project's maximum-ID/median convention.
  The existing resolver also omits Data_Clients local fallbacks. These are
  inherited benchmark differences; recursive Kaggle input discovery remains.

Accordingly, this is an additive integration into the existing FedPLVM
benchmark recipe. An unqualified claim of exact publication/author-pipeline
reproduction is not justified. This conclusion concerns methodology and is
independent of the eventual detection scores. No loss, backbone or shared
processing redesign was applied to change previous experiments.

## Kaggle workflow, checkpoints and Excel

The notebook retains five code cells, the required writefile headers,
recursive account-independent `/kaggle/input/` discovery and generated
scripts/results under `/kaggle/working/`. All three Dirichlet modes remain
the CLI default. Window16, train strides4/2, test stride1, labels, T10/T30 and
K10/K100 retain the existing benchmark configuration.

Cell 4 groups all five classifiers together for each dataset/fleet. Only
four EXLSTM entries are active; the sixteen earlier entries are available
as comments for manual selection. This runs twelve configurations across
the three splits. Its existing invocation, hyperparameters, banners and
progress output are retained. Cell 4 launches training and then the exporter.

Cell 5 is the inspected canonical FedNH checkpoint-only template with
FedPLVM/EXLSTM substitutions. It checks presence, loading, nonempty tensor
state, final round and final macro-F1, without deeper method assertions.
Every round checkpoint still stores the aggregated global model's CPU
state clones and the original metadata/metrics. Checkpoint semantics were
not changed. They support global-model inference; prototype pools and
optimizer/RNG history needed for full training continuation remain absent.

The JSON already records explicit micro metrics, MCC, raw confusion matrices
and per-class diagnostics. Their schema and calculations are unchanged.
The exporter now includes EXLSTM in Overall, FedPLVM trajectory and Confusion
Matrix sections, alongside the four prior classifiers. It preserves the
existing columns and appends micro precision/recall/F1 and MCC. Accuracy,
macro/weighted triads, losses and trajectory timing remain available.
The canonical Segoe UI formatting and workbook names are retained:

- `CIC-IoV2024_Federated_Report.xlsx`
- `Trust-IoV_Federated_Report.xlsx`

All summary/diagnostic values use the final communication round. Native
`f1-score`, `FPR` and `FNR` per-class aliases remain supported. Single-label
older JSON lacking explicit micro fields uses its saved accuracy; absent
MCC is left blank. Cell 2 writes the exporter, so export-only recovery can
invoke it against available JSON without running the training cell.

## Validation and review

The local checks cover three distinct review areas:

1. Source/interface review: exact original-calculation preservation, frozen
   backbone AST identity, qualified paper/author-code correspondence, and an
   independent read-only inspection of the complete notebook diff.
2. Execution and regression: finite gradients through the joint FedPLVM
   objective, attention normalization, positive-domain contrastive value and
   gradient oracles, author-code correction and weighted aggregation checks.
   Twelve actual EXLSTM standalone CPU configurations ran T=2 across both
   datasets/fleets and every split, with 100 active clients at K=100. All 24
   checkpoints strictly reloaded and reproduced their evaluation metrics.
   Twenty-four paired old-classifier configurations at K=10/T=2 yielded 48
   identical checkpoint pairs and 48 identical global-weight/prototype-pool
   aggregation snapshots, apart from elapsed-time metrics.
3. Workflow/reporting: five-cell IPython-aware `py_compile`, exact headers,
   ASCII-only source, no peak-selection token, unchanged runner loop, four
   active/twenty selectable groups, recursive Kaggle fixtures, wildcard and
   missing-partition paths, simple final-checkpoint audit and Excel readback.
   Each workbook contains 30 final rows, 60 trajectory rows and 30 diagnostic
   sections for all five classifiers. Values match the corresponding JSON;
   shared summary values, field order, typography and number formats match
   the inspected canonical FedNH exporter. Of the sixty export records,
   thirty-six come from actual synthetic CPU configurations and twenty-four
   old-model K=100 records are explicitly constructed export fixtures.

Sixty-seven local checks passed. Validation used Python 3.14 and PyTorch
2.12.1+cpu. Script cell bodies were
compiled after stripping only their writefile header; other cells were
transformed with IPython TransformerManager before compilation. Actual
notebook magics and shell commands are retained. Kaggle paths were remapped
only in isolated test copies. Path-selection tests stub the simulation to
avoid training; standalone CLI tests use the actual simulator unchanged.

Evidence is under `scratch/fedplvm_exlstm_integration/`: original notebook
snapshot, integration and validation scripts, `validation.json`,
`synthetic_results.json`, source hashes, compiled audit copies and CLI logs.
`independent_review.json` records the separate read-only review. Live local
CSV resolution fails through the inherited resolver because its fallbacks
omit the actual Data_Clients roots. The nested Kaggle input fixtures pass;
this local observation is not evidence of a Kaggle discovery failure.
Temporary synthetic weights and workbooks are removed after validation.

Notebook SHA-256:
`b4a13132241e2e97da03b7c9573d90f9b5632b99f1e44a307ed6da52b5c1c27b`.
Only this method's notebook, implementation report, supporting evidence and
AGENTS.md were changed. No real Kaggle/GPU or T10/T30 real-data benchmark was
run. Next: the user executes the selected Kaggle configurations and reviews
their final-round artifacts.
