# MP-FedCL DAGSNet integration

Date: 2026-11-14 (Asia/Saigon).

The user explicitly selected MP-FedCL after FedLSA. This task adds the existing
DAGSNet classifier while preserving all five previous classifier paths and the
existing MP-FedCL benchmark calculations. The Track A extension covers both
datasets, both fleet sizes and all three splits. No other FL notebook or reusable
classifier was changed.

## Classifier and method contract

`federated_train_src/Src/MP-FedCL.ipynb` embeds the exact current
`federated_train_src/models/dagsnet.py` source, excluding redundant imports.
Configuration `dagsnet_compact_native16_v2` and its four compact branches,
native16-frame input, attention, BN/dropout, pruning, INT8-grid training, weight
cache and packed export remain unchanged. Parameter counts are187,286 for CIC
and187,028 for Trust. No projector, normalization or classifier wrapper was added.
Forward returns the original logits/raw128 representation; `extract_features`
returns the same raw128 vector for clustering and prototype inference.

This retains the previously approved paper-guided DAGSNet reconstruction, its
explicit assumptions and its exclusion of the full EDL-CMSO pipeline. See
`DAGSNet_selected_configuration.json` and
`FedCD_DAGSNet_compact_implementation.md`. No author code recovery or hardware
INT8 acceleration is asserted. Computation remains dense FP32. The frozen
configuration's historical FedCD training string is provenance; executable
training here is MP-FedCL's unchanged objective and optimizer.

## Scientific correspondence and retained qualifications

Reference: Qiao et al., *MP-FedCL: Multiprototype Federated Contrastive Learning
for Edge Intelligence*, IEEE Internet of Things Journal,2024. Source:
`Paper/Cac_Pp_lienquan/MP-FedCL_Multiprototype_Federated_Contrastive_Learning_for_Edge_Intelligence.pdf`.
Complete PDF pages7-9, printed8610-8612, were rendered and reviewed.

- Section IV-A, Eqs. (6)-(7): DAGSNet's raw embeddings feed the existing
  client-side per-class KMeans. Every available local window is used for
  prototype extraction, including training-batch tails.
- Section IV-B, Eqs. (8)-(10): complete client centroid sets are retained in
  the class pool. Underfull client/class sets use repeated global-class means;
  globally unobserved classes are omitted under the existing explicit policy.
- Section IV-C, Eqs. (11)-(12) and Algorithm1: the existing supervised loss plus
  slot-wise class contrastive objective trains the backbone and head. Model
  parameters retain sample-count-weighted aggregation. Defaults remain Adam
  lr0.001, weight_decay0.0001, clipping1.0, clusters3 and tau0.07.
- Section IV-D, Algorithm2 and Eq. (13): evaluation uses nearest Euclidean
  distance over the complete class-grouped prototype pool. It does not use
  classifier logits for predictions. A direct test replaces the head with one
  that raises on every call; prototype evaluation remains identical.

Inherited qualifications remain explicit. The benchmark uses class-balanced
focal supervised loss instead of Algorithm1's ordinary cross-entropy. The
same-class-positive interpretation resolves the source's contradictory P(y)
wording; it is not author-confirmed code. Evaluation uses the aggregated server
extractor on the canonical common test set rather than reproducing the paper's
client-specific test protocol or original datasets. The source and decisions
are detailed in `MP-FedCL_LightweightBERT_review.md` and the EXLSTM audit.
This addition verifies compatibility with that documented benchmark recipe;
it does not erase those qualifications or claim exact original-pipeline recovery.

The specification is silent on the benchmark's exact DAGSNet branch dimensions
and compression settings. Existing documented reconstruction choices are reused;
no new performance-driven method assumption was introduced.

## Notebook, artifacts and reporting

The notebook retains five code cells, exact writefile headers, account-independent
recursive input discovery, preprocessing, banners and metric schemas. Four
DAGSNet groups are active: CIC10 rounds and Trust30 rounds, K10/K100, three
splits each. The twenty earlier entries remain grouped comments. DAGSNet uses
the previously approved batch64; earlier classifiers retain512. The fifth cell
adds DAGSNet paths while retaining the original simple checkpoint inspection.

DAGSNet writes below
`/kaggle/working/federated_results/{dataset}/k{K}/dagsnet_compact_v2/`.
Every round retains the canonical global model state, full `global_pool`, labels
and metrics. DAGSNet alone adds classifier configuration metadata and
`classifier_config.json`; the final packed classifier is saved as
`classifier_int8_round_{T:02d}.pt`. Native inference with packed weights also
requires the matching final checkpoint's prototype pool. Packed weights alone
do not replace that pool. No resume mechanism or result cache was added; the
existing MP-FedCL dispatcher still runs every selected configuration.

The embedded exporter changes only its three model-order lists. All six
classifiers appear in final summaries, trajectories and labeled matrices with
per-class diagnostics. Accuracy, micro/macro/weighted precision, recall/F1,
MCC, losses and durations retain their original schema/formatting. Raw matrices
are retained in JSON and every round checkpoint; the existing integer display
format is unchanged.

## Validation evidence

Evidence directory: `scratch/mpfedcl_dagsnet_integration/`.

- `validation.json`:41 checks cover source preservation, compilation, native
  simulation, regression and full Excel coverage. All five notebook cells
  compile after stripping only script writefile headers and applying IPython's
  TransformerManager to notebook syntax. Source is ASCII with zero prohibited
  model-selection tokens. Metadata, outputs and the environment audit cell are
  unchanged. Removing additive DAGSNet blocks yields the exact original
  simulator executable AST. The original exporter matches except model lists.
- Twelve standalone T2 CPU DAGSNet cases cover both schemas, fleets and every
  split name, with100active clients at K100. Fixtures provide at least three
  CIC or five Trust windows per client, exercising three-centroid clustering.
  Every observed class pool has K_clients*3 rows of128features. Model/pool states
  and scalar metrics remain finite. Strict model-plus-pool reload and packed
  feature inference reproduce final evaluation exactly.
- Thirty paired T2 runs cover all five earlier classifiers, both schemas and
  three splits at K10. All60checkpoint pairs, including model weights, prototype
  pools and metrics, match exactly except elapsed time.
- `classifier_checks.json`: two full-batch64 schema cases match the shared
  classifier's initialization, raw features, outputs, gradients and two Adam
  updates exactly. All four branches train. An independent per-slot CE oracle
  matches the contrastive objective; direct KMeans centroids match extraction.
  Native client updates and weighted parameter/buffer aggregation pass.
  An independent padding oracle checks preserved complete centroid sets,
  global-mean replacement of underfull sets and omitted globally absent classes.
- Both reopened Excel workbooks match72representative records. Each contains
  36final rows,72two-round trajectory rows and36labeled matrix/per-class blocks.
  Values match JSON and original-classifier values/styles match the original
  exporter. Thirty legacy K100records are reporting fixtures, not training runs.
  A reporting-test field-name mismatch was corrected to MP-FedCL's existing
  `f1-score`/`FPR`/`FNR` schema. Only export checks were repeated using saved CPU
  result JSON; no notebook change or duplicate training was needed.

Environment: Python3.14.6/PyTorch2.12.1+cpu; CUDA unavailable. Both actual local
CSV/partition paths resolve, but no real-data or Kaggle/GPU benchmark ran here.
Synthetic partitions exercise filenames/execution, not statistical Dirichlet
sampling. Full-run runtime and performance remain unmeasured. Windows joblib
reported an unavailable physical-core discovery command and used logical-core
fallback; checks completed successfully. Temporary training weights were removed
automatically. Small logs, fixture JSON/workbooks and rendered source pages remain.

Next: upload the revised notebook to Kaggle, run the selected DAGSNet groups,
and inspect final-round JSON, matching model/prototype checkpoints and both Excel
reports before drawing benchmark conclusions.
