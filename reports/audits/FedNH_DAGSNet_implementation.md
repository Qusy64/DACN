# FedNH with compact DAGSNet v2

Date: 2026-11-15 (Asia/Saigon). Scope: the user-selected FedNH integration,
standalone Kaggle notebook, supporting local validation and workflow handoff.
No other FL notebook or shared classifier was edited.

## Classifier and FedNH interface

`federated_train_src/Src/FedNH.ipynb` embeds the exact configuration, classes
and helpers from `federated_train_src/models/dagsnet.py`. The shared source
SHA256 is `dfd2ff0a272dfaa57715413a94869969e00b2a2ba6242d97bf92e8ff81a5e091`.
It is the same compact native16 v2 reconstruction already selected for this
benchmark, with Dense/Inception/Alex/Fire branches, per-branch attention,
BN/dropout, concatenation864 and the raw128 projection. No input resize,
additional preprocessing, feature wrapper or backbone redesign was introduced.

The existing `FedNHModel` removes the ordinary trainable DAGSNet class head,
exactly as it does for all five previous backbones. It normalizes raw128 and
uses the existing frozen prototype classifier:

```text
embedding = raw128 / max(norm(raw128), 1e-12)
logits = 30 * embedding @ prototype.T
```

The local optimizer updates only the extractor. Prototype rows are fixed
during local training and updated on the server. This method-required head
replacement is recorded separately in `DAGSNET_FEDNH_ADAPTER`; the original
shared DAGSNet feature calculations are copied verbatim.

| Input schema | Trainable extractor | Frozen prototypes | Total parameters |
| --- | ---: | ---: | ---: |
| CIC-IoV2024, 8 features / 6 classes | 186512 | 768 | 187280 |
| Trust-IoV, 7 features / 4 classes | 186512 | 512 | 187024 |

Scale30 is a buffer. These counts differ slightly from ordinary DAGSNet because
the trainable head, including its bias, is replaced by FedNH prototypes.

## Scientific target and qualifications

The selected reference remains the author's standard, non-advanced prototype
branch with orthogonal head initialization and fixed scale30. The local
`federated_train_src/FedNH` checkout is at
`60c3161412d576cddc8187af318cdc8a91a8709f` with clean Git status when reviewed.
Sources inspected: `src/flbase/strategies/FedNH.py`, `FedUH.py`, and the local
paper `Paper/Cac_Pp_lienquan/3. FedNH.pdf`, PDF pages4-5, Eqs.(1)-(4) and
Algorithm1. The two paper pages were rendered and visually checked.

The original wrapper, client and server source remains byte-identical:

- Fresh client/round SGD, lr0.01, momentum0.9, weight decay1e-5, round decay0.99,
  clip10, CE, and the configured local epoch loop.
- Full post-training prototype collection: normalized sample embeddings,
  unit-normalized local class means and their actual class counts.
- Uniform active-client body averaging, separately from count-weighted class
  means, normalized aggregate, rho0.9 EMA and another normalization.
- One global-model evaluation using the cosine prototype head. Rows of the
  raw confusion matrix are actual labels; columns are predictions.

Existing qualifications remain: orthogonal initialization follows author code
and does not solve the printed maximum-separation optimization; local mean
normalization and normalization before EMA follow the selected author branch;
fixed30 is a supported option, not every repository configuration. Complete
participation, W16/latent128, E1, K10/K100 and T10/T30 remain benchmark choices.
The integration does not claim literal reproduction of every paper equation
or its complete image benchmark.

DAGSNet remains a documented classifier reconstruction, not recovered author
code or the complete EDL-CMSO detector. Its source paper is Khan et al.,
Scientific Reports15:12236, DOI10.1038/s41598-025-94445-9, Eqs.(38)-(50) and
Figure3. The specification is silent on this detail: exact branch widths,
depths, input mapping, attention definition, dropout rate and compression
schedule. Existing compact widths, native numeric input, dropout0.2, 10percent
magnitude pruning and per-output INT8-grid/STE assumptions are retained.
Kernels still compute dense FP32; no hardware INT8 speedup is claimed.

The shared configuration's `training` text records the first FedCD integration's
provenance. It does not set this experiment's optimizer. The actual FedNH SGD
settings and DAGS-only batch64 are saved in each checkpoint's `method_config`.

## Kaggle workflow, preservation and artifacts

The notebook retains five code cells. The input audit, preprocessing, label
encoding, windows, resolver and original logging templates are unchanged.
Recursive `/kaggle/input/` discovery is account-independent. Scripts and
outputs use `/kaggle/working/`. Both real local CSV pairs and local partition
directories resolve; these datasets were not used for training in this task.

Cell4 has four active DAGSNet entries: both datasets and both fleets, each
running all three canonical splits. CIC uses T10 and Trust uses T30. The
twenty previous classifier entries remain commented for manual selection;
their definitions, batch512 and other settings are retained. DAGSNet uses64.
Cell5 only changes its sample paths and retains the simple final checkpoint
presence/load/state/round/macro-F1 audit.

DAGS-only outputs are isolated below
`federated_results/{dataset}/k{K}/dagsnet_compact_v2/`. Ordinary every-round
checkpoints retain the complete global `model_state_dict`, `prototypes_W`,
metrics, classes and canonical metadata, plus DAGS configuration/adapter fields
inside `method_config`. JSON retains the established metrics/history schema
and adds DAGS-only configuration/adapter metadata. No result cache or full
training-resume mechanism was added.

Each split also exports `final_dagsnet_int8.pt`: packed backbone weights,
FP32 prototype/scaling tensors, class names, final metrics and configuration.
For loading, build the wrapped DAGSNet model, call
`model.backbone.load_compressed_state_dict(packed['backbone'])`, copy
`packed['prototype']` and `packed['scaling']` into the wrapper, then evaluate.
The ordinary round checkpoint remains the standard evaluation artifact.

Both Excel workbooks include all six classifiers in Overall, FedNH trajectory
and Confusion Matrix sections whenever their JSON is available. Micro/macro/
weighted precision, recall and F1, accuracy, MCC, losses and timing are retained.
Matrices have the class names on both axes and raw integer counts, with
per-class precision/recall/F1/FPR/FNR/support underneath. Both established
per-class field spellings are supported. Final summaries use the final round.
Workbook names and Segoe UI formatting are unchanged. For export-only recovery,
run cell2 and the generated exporter; cell4 launches training.

## Three review passes and verified evidence

1. Source/interface preservation: the entire earlier simulator executable AST
   matches after removing the additive DAGS definitions, factory/CLI entry and
   DAGS-only artifact guards. The five old classifier definitions, method core,
   metrics and shared pipeline also match as exact source text. Shared DAGSNet
   source/configuration is embedded verbatim. Notebook structure, ASCII-only
   source, zero forbidden selection-token occurrences and `python -m py_compile`
   pass. Only writefile headers are stripped from script copies; other cells
   are transformed with IPython before compilation.
2. Method behavior: full batch64 identity on both schemas matches initialization,
   outputs, gradients and two SGD updates against the shared classifier. Actual
   local training exercises frozen heads and complete prototype extraction.
   An independent oracle distinguishes uniform body averaging from class-count
   weighting and checks normalized EMA and a missing class. Twelve native T2
   CPU cases cover both fleets and all split names, with100 nonempty clients at
   K100, finite states and exact ordinary/packed checkpoint evaluation reload.
   Thirty native previous-classifier cases produce60 checkpoint pairs identical
   before/after, including prototypes/configuration/metrics except elapsed time.
3. Reporting/workflow: two reopened fixture workbooks cover72 records,36 final
   rows/72 trajectory rows/36 labeled matrices per dataset. Every exported metric,
   class label and matrix value matches saved JSON; row sums match support and
   diagonals reproduce accuracy. Number formats/fonts and alternate diagnostic
   aliases pass. Thirty old-model K100 records are reporting fixtures only;
   they are not new training results. Fixture split names exercise control flow,
   not a claim to reproduce real Dirichlet distributions.

Evidence: `scratch/fednh_dagsnet_integration/validation.json`
(36 passing main checks), `classifier_checks.json`, source hashes,
before snapshot, native CLI logs and `synthetic_results.json`. Two small fixture
workbooks remain for audit. Temporary training weights were removed.

No real-data or Kaggle/GPU benchmark ran. CPU fixtures establish the checked
interfaces and invariants, not full-data accuracy, GPU memory capacity or runtime.
Next: upload this revised notebook, run the selected Kaggle suite, and review
the actual final-round JSON/checkpoints/Excel artifacts. No next FL method is
selected by this integration.
