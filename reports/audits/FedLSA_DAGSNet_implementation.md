# FedLSA DAGSNet integration

Date: 2026-11-14 (Asia/Saigon).

The user selected FedLSA with the established DAGSNet classifier, while requiring
the other classifier source to remain unaffected. This is a four-group Track A
classifier extension: CIC-IoV2024 and Trust-IoV, K=10 and K=100, all three
Dirichlet splits. No other FL notebook or reusable classifier was modified.

## Classifier and FedLSA interface

`federated_train_src/Src/FedLSA.ipynb` embeds the current reusable
`federated_train_src/models/dagsnet.py` source verbatim, excluding its redundant
Torch imports. The compact four-branch architecture, native numeric input,
attention, BN/dropout, pruning, INT8-grid straight-through training, weight cache
and packed export are unchanged. The frozen configuration is
`dagsnet_compact_native16_v2`: 187,286 CIC parameters and 187,028 Trust parameters.

The new `FedLSADAGSNet` subclass supplies the same FedLSA interface as the
existing classifiers. `extract_features` retains the original raw128 features;
`project_features` applies a parameter-free identity projector and L2
normalization; `classify` uses the original DAGSNet head. Forward returns logits
and normalized128 features. This adds no trainable parameters. Server anchors
are classified through that same head, including its unchanged effective-weight
compression. Full-batch tests compare this wrapper with an independent manual
normalization/head composition over the shared backbone.

The DAGSNet paper remains Khan et al., Scientific Reports 15:12236,
DOI10.1038/s41598-025-94445-9. Previously approved resource-conscious assumptions
are retained, as recorded in `DAGSNet_selected_configuration.json` and
`FedCD_DAGSNet_compact_implementation.md`. This is the existing paper-guided
classifier reconstruction, not recovered author code or the full EDL-CMSO
pipeline. Dense FP32 computation is retained; packed INT8 output does not imply
hardware INT8 acceleration. The configuration's historical FedCD training label
is provenance, not executable loss selection; separate adapter metadata states
the actual FedLSA context.

## Method correspondence and claim boundary

Reference: Fu et al., *Beyond Federated Prototype Learning: Learnable Semantic
Anchors with Hyperspherical Contrast for Domain-Skewed Data*, AAAI-25,
[official paper](https://ojs.aaai.org/index.php/AAAI/article/view/33829),
DOI10.1609/aaai.v39i16.33829; local source `Paper/Cac_Pp_lienquan/2. FedLSA.pdf`.
Complete PDF pages 3-5 were extracted, rendered and inspected.

- Page 3, Methodology/Preliminaries: normalized projected features and a
  classifier operating on them establish the wrapper's input/output contract.
- Page 4, Eqs. (3)-(5): server-side learnable anchors use the global classifier
  and an inter-class separation objective.
- Page 5, Eqs. (7)-(10) and Algorithm 1: normalized features receive anchor
  compactness guidance combined with the local classification objective;
  client models are aggregated before server anchors are optimized.

The integration preserves the existing executable FedLSA benchmark recipe:
sample-weighted model aggregation, local compactness objective, persistent client
Adam optimizers, server anchor generator/optimizer, global-model inference,
preprocessing and all hyperparameters. Default local lr0.001, lambda0.5,
alpha0.1, tau0.1 and server100epochs/lr0.01 are unchanged. DAGSNet uses batch64;
all five earlier classifiers retain512. No new server objective or private
inference mechanism was added.

Existing fidelity qualifications from the EXLSTM audit remain material:

1. Local classification uses the canonical class-balanced focal loss rather
   than the ordinary cross-entropy printed in Eq. (9).
2. The notebook uses `exp(similarity/tau)` for server separation, whereas the
   printed Eq. (4) places division by tau outside the exponential. The paper's
   description of temperature concentration does not resolve this discrepancy.
3. Existing Trust-IoV ID preprocessing divides IDs by100 instead of max-ID.

These were confirmed against the current source and supplied paper. They were
not silently changed because doing so would change the earlier benchmark
classifiers' execution. Consequently, this delivery establishes correct
integration with the existing documented benchmark recipe, not an unqualified
claim of exact reproduction of every printed expression. The specification is
silent on the benchmark-specific DAGSNet adapter and compression settings; their
existing project choices are explicit rather than asserted as author settings.

## Notebook, checkpoints and Excel

Five code cells, exact writefile headers, recursive account-independent Kaggle
paths, banners, metric schemas and the simple final-checkpoint audit remain.
The twenty previous experiment entries remain grouped comments. Four DAGSNet
entries are active, with CIC10/Trust30 rounds and all three splits.

DAGSNet artifacts use
`/kaggle/working/federated_results/{dataset}/k{K}/dagsnet_compact_v2/`.
Earlier classifier paths are unchanged. Each round saves its usual complete
global model state, anchors, metrics and class labels. DAGSNet alone adds
backbone/adapter metadata, a configuration sidecar and final
`classifier_int8_round_{T:02d}.pt`. Packed inference must restore
`FedLSADAGSNet` so the method's feature normalization is retained.

Only DAGSNet cache validation was extended. A hit requires matching backbone
configuration, adapter, final round and a saved final confusion matrix for every
requested split. Earlier classifier cache behavior is unchanged.

The Excel exporter change is limited to adding DAGSNet to its three model lists.
All six classifiers retain final summary, round trajectory, labeled actual/predicted
confusion matrices and per-class tables. Accuracy, micro/macro/weighted precision,
recall/F1, MCC, losses and durations are preserved. Raw matrices remain in both
JSON and checkpoints; the existing integer display format is retained.

## Verification

Evidence directory: `scratch/fedlsa_dagsnet_integration/`.

- `validation.json`: 42 main checks pass, including exactly five code cells,
  ASCII source, zero prohibited model-selection tokens, full original executable
  AST preservation after additive DAGSNet blocks are removed, unchanged original
  exporter except its model lists, and unchanged notebook metadata/outputs.
- Compilation strips only writefile headers from script cells; other cells use
  IPython's TransformerManager before `py_compile`. Required notebook magics
  remain in the actual notebook.
- Twelve standalone two-round CPU DAGSNet configurations cover both schemas,
  K10/K100 and all split names. All100clients are eligible at K100. Global
  parameters/anchors and metrics remain finite. Strict model reload reproduces
  evaluation exactly, including packed-weight inference with the FedLSA wrapper.
- Thirty paired two-round runs cover all five previous classifiers, both
  schemas and all splits at K10. All60checkpoint pairs, including model weights,
  anchors and metrics, match exactly except elapsed time.
- `classifier_checks.json`: two full-batch64 schema cases match shared-backbone
  initialization/raw features and an independent normalization/head oracle.
  Outputs, every gradient and two Adam updates match exactly; all four branches
  receive gradients. Native100epoch server optimization changes the anchor
  generator while retaining model weights. Client training and weighted model/
  buffer aggregation pass independent checks.
- Both reopened fixture workbooks cover72representative result records: each
  has36final rows,72two-round trajectory rows and36labeled matrix/per-class
  blocks. Numeric values match JSON, and earlier-classifier report values/styles
  match the original exporter. Thirty legacy K100records are reporting-only
  fixtures, not native training runs.
- `cache_checks.json`: valid results skip correctly; missing matrices, wrong
  rounds, wrong backbone configuration or missing adapter metadata are rejected.
  These guard checks stop before data loading and run no training.

Environment: Python3.14.6, PyTorch2.12.1+cpu, CUDA unavailable. Real local CSV and
partition paths resolve for both datasets, but no real-data or Kaggle/GPU
benchmark ran. Fixture partitions exercise split filenames and paths rather than
being statistical Dirichlet draws. Full-run GPU capacity, runtime and convergence
remain unmeasured. Temporary training checkpoints were removed automatically;
small fixture JSON/workbooks and logs remain as evidence. No user report changed.

Next: upload the revised FedLSA notebook, run the selected DAGSNet groups on
Kaggle, and review final-round JSON, matching checkpoints and both Excel reports.
