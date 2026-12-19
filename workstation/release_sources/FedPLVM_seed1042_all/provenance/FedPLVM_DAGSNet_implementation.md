# FedPLVM DAGSNet integration

Date: 2026-11-15 (Asia/Saigon).

The user selected FedPLVM after MP-FedCL. This is an additive DAGSNet Track A
extension: both datasets, K=10/100 and all three Dirichlet splits. All five
previous classifier definitions and FedPLVM executable calculations are retained.
No other FL notebook or reusable classifier was modified.

## Classifier and method interface

`federated_train_src/Src/FedPLVM.ipynb` embeds the current
`federated_train_src/models/dagsnet.py` source exactly, excluding redundant
Torch imports. Configuration `dagsnet_compact_native16_v2`, native numeric
16-frame input, four compact branches, attention, BN/dropout, pruning, INT8-grid
training, derived-weight cache and packed export remain unchanged. Counts are
187,286 parameters for CIC and 187,028 for Trust. Forward returns logits and
raw128 features. No additional normalization, projection, activation or head
was introduced.

The existing DAGSNet projection already applies ReLU followed by dropout, so
its features are nonnegative in both training and evaluation. This aligns with
the feature-domain assumption on FedPLVM PDF page6 without altering the frozen
backbone. Zero coordinates remain possible. The existing cosine clamp is still
present and is not claimed identical to an unguarded power at every boundary.

This is the established paper-guided DAGSNet reconstruction, not recovered author
code or the full EDL-CMSO detector. Its approved assumptions remain in
`DAGSNet_selected_configuration.json` and
`FedCD_DAGSNet_compact_implementation.md`. Dense FP32 computation is retained;
packed INT8 weights do not imply hardware quantization acceleration. The frozen
configuration's historical FedCD training label is provenance; executable
training here is FedPLVM's original CE/prototype objective.

## Paper and author-code grounding

Sources: *Taming Cross-Domain Representation Variance in Federated Prototype
Learning with Heterogeneous Data Domains*, NeurIPS2024, local PDF under
`Paper/Cac_Pp_lienquan/`; and the downloaded author snapshot
`federated_train_src/FedPLVM/utils/update.py`. PDF pages5-6 and Appendix B page14
were extracted, rendered and reviewed. Relevant author loss methods were read
directly and executed in isolation for value/gradient comparisons.

- Section4.1, Eqs. (3)-(4): local FINCH clusters per-class features; server FINCH
  clusters the collected client centroids. Both original clustering stages are
  retained.
- Section4.2, Eqs. (5)-(7): cosine similarities receive the existing fractional
  alpha power and temperature scaling in the contrastive objective.
- The correction follows the downloaded author implementation:
  `2*MSE(cosine(z, mean(G_y)),1)`. It retains the already documented difference
  from literal printed Eq. (8).
- Eqs. (9)-(10): logits train ordinary CE combined with the weighted prototype
  objectives. Defaults remain alpha0.25, tau0.07, lambda100, local Adam lr0.001,
  weight_decay0.0001 and clipping1.0.
- Appendix B Algorithm1: whole models are sample-count averaged; global
  prototype clusters and class means guide the following local round. Initial
  empty prototype pools retain the original CE-only first-round behavior.
- Evaluation uses the aggregated model's classifier logits and argmax, as in
  the existing FedPLVM benchmark. Strict classifier reload reproduces inference
  without requiring prototype pools.

Material inherited qualifications remain explicit:

1. The notebook clamps cosine to[1e-7,1] before the fractional power; the author
   loss directly applies the power. DAGSNet supplies nonnegative features, but
   that does not remove differences at zero/numerical boundaries.
2. The correction reproduces the selected author-code expression, not literal
   printed Eq. (8).
3. Local extraction retains at most1,500 examples per class. The inherited
   `local_epochs` argument is not looped; the selected E=1 configuration is
   unchanged.
4. The benchmark's Adam/clipping settings differ from the author's SGD recipe.
5. Trust IDs retain division by100 and interaction missing values retain zero
   filling. The existing local resolver omits Data_Clients fallbacks; recursive
   account-independent Kaggle discovery is preserved.

These existing behaviors were not silently changed because that would alter
earlier classifier experiments. This delivery verifies compatibility with the
documented benchmark/selected author-code loss target. It does not claim exact
reproduction of every printed equation or the author's full experimental setup.
The specification is silent on the benchmark-specific DAGSNet dimensions and
compression settings; the existing declared reconstruction choices are reused.

## Notebook, checkpoints and Excel

Five code cells, exact writefile headers/newlines, ASCII source, original banners,
metric dictionaries, preprocessing and simple checkpoint audit remain. Four
DAGSNet groups are active with batch64, CIC10/Trust30 rounds, K10/K100 and every
split. The twenty previous experiment entries remain grouped comments and
retain batch512.

DAGSNet artifacts use
`/kaggle/working/federated_results/{dataset}/k{K}/dagsnet_compact_v2/`.
Earlier classifier paths are unchanged. Every round saves the original complete
global model state, metrics and labels. DAGSNet alone adds classifier metadata,
`classifier_config.json` and final `classifier_int8_round_{T:02d}.pt`.
The existing checkpoints are inference/audit artifacts, not complete training
resume bundles: optimizer/RNG history and global prototype pools are not saved.
No result cache or resume mechanism was added.

Exporter changes are limited to registering DAGSNet in its three model lists.
All six classifiers retain final-round summary, trajectory, labeled confusion
matrix and per-class diagnostics. Accuracy, micro/macro/weighted precision,
recall/F1, MCC, losses and duration remain. Raw confusion matrices are retained
in JSON and checkpoints; existing Excel number formats are unchanged.

## Verification and evidence

Evidence: `scratch/fedplvm_dagsnet_integration/validation.json`,
`classifier_checks.json`, `synthetic_results.json` and CLI logs.

- 41 main checks passed. Exactly five code cells compile after stripping only
  script writefile headers and using IPython TransformerManager for notebook
  syntax. Source is ASCII with zero prohibited model-selection tokens.
  Metadata/outputs and the environment audit are unchanged. Removing additive
  DAGSNet blocks restores the complete original executable simulator AST;
  original exporter source differs only by model-order lists.
- Twelve standalone T2 CPU DAGSNet configurations cover both schemas/fleets and
  all splits, with100active clients at K100. Observational-only assertions in
  isolated CLI copies verify finite128-dimensional global cluster/mean
  prototypes after every aggregation. Model states and scalar metrics remain
  finite. Strict FP32 model reload and packed-weight evaluation match the saved
  final metrics exactly.
- Thirty paired T2 runs cover all five previous classifiers, both schemas and
  three splits at K10. All60checkpoint pairs and60prototype-aggregation
  snapshots match exactly, along with original metrics except elapsed time.
- Two full-batch64 schema cases match shared-backbone initialization, logits,
  raw nonnegative features, gradients and two Adam updates exactly. All four
  branches receive gradients. Packed logits and global evaluation match.
  Local FINCH inputs/centroids and sample-weighted full-model/server prototype
  aggregation pass direct oracles.
- Positive-domain alpha-loss and correction values/gradients match the actual
  loss methods extracted from the author snapshot. This test excludes unrelated
  author dataset/model imports and does not modify any author source file.
- Both reopened fixture workbooks match72representative records: each has
  36final rows,72two-round trajectory rows and36labeled matrix/per-class blocks.
  Values match final-round JSON; earlier-classifier values/styles match the
  original exporter. Thirty legacy K100records are reporting fixtures only.

Environment: Python3.14.6, PyTorch2.12.1+cpu, CUDA unavailable. Tests use synthetic
raw-CAN/normalized-Trust frames and deterministic partition fixtures, not real
Dirichlet draws. Worker limits in validation copies avoid Windows joblib dispatch
overhead and do not modify the production notebook. Actual local resolver
failures caused by omitted Data_Clients fallbacks are recorded in live_paths.json;
they are not evidence that the real CSV files are absent. Nested Kaggle fixtures
resolve successfully for both datasets/fleets.

No real-data or Kaggle/GPU benchmark ran here. Full-run runtime, memory capacity
and convergence remain unmeasured. Temporary training weights were removed
automatically; small evidence files and fixture workbooks remain. No master
report or user benchmark artifact changed.

Next: upload the revised FedPLVM notebook to Kaggle, run the selected DAGSNet
groups, and inspect final-round JSON/checkpoints and both Excel reports before
drawing benchmark conclusions.
