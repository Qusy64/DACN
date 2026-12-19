# FedNH EX-LSTM integration

Validated on 2026-11-09 (Asia/Saigon); integration authorized and started
2026-11-08. Active scope is FedNH. TFL is the next user priority; EXLSTM work
on FedSA, FedTGP and FedMRL is deferred. Their notebooks were not changed.

## Implementation and scientific target

`federated_train_src/Src/FedNH.ipynb` now embeds the established EXLSTM
recurrent-attention feature extractor and registers it in the existing
model builder and CLI. The existing FedNHModel wrapper removes the ordinary
linear class head, normalizes the raw128 features, and computes:

    embedding = raw_features / norm(raw_features)
    logits = 30 * embedding @ prototype.T

Prototype rows are orthogonally initialized and frozen during local training;
scale 30 is a fixed buffer. Only the server's semantic prototype update changes
that classifier. There is no additional trainable class head or new local
prototype regularizer. EXLSTM.extract_features does not use its ordinary head,
so the wrapper's existing deletion is safe. Signed raw features are valid for
this cosine-head formulation.

The three embedded classes match the executable AST of
`federated_train_src/models/ex_lstm.py`: two bidirectional layers with 64 then
32 units per direction; sigmoid gates; ReLU cell operations; raw recurrent
hidden states with interpolated hidden outputs; directional dot attention;
temporal softmax and weighted context; dropout 0.3; and linear64-to-128 adapter.
The recurrent, attention and adapter calculations are unchanged. FedNH's
normalization and classifier replacement occur in the same external wrapper
used by the four previous backbones.

Wrapped model sizes are:

| Dataset | Trainable extractor parameters | Frozen prototypes | Total parameters |
| --- | ---: | ---: | ---: |
| CIC-IoV2024 | 86,912 | 768 | 87,680 |
| Trust-IoV | 86,400 | 512 | 86,912 |

The scaling buffer is not a parameter. The standalone shared EXLSTM's ordinary
class head is excluded from these counts.

The classifier remains the previously declared backbone-only reconstruction
of the Laghari SIoV-IDS paper, without the VAE. Activation, missing-operator,
per-direction width and attention-pooling choices remain those documented in
`reports/audits/EXLSTM_selected_configuration.json`. Numeric window16 and the
latent128 adapter are benchmark choices. This does not claim exact recovery
of unavailable author code or reproduction of the complete VAE detector.

## Preserved FedNH methodology

The selected reference is the author's standard, non-advanced FedNH prototype
branch with fixed scale 30. The downloaded repository is verified at commit
`60c3161412d576cddc8187af318cdc8a91a8709f`, with clean Git status. Sources are
`src/flbase/strategies/FedUH.py`, `strategies/FedNH.py`, `models/CNN.py` and
`flbase/utils.py`. The paper is `Paper/Cac_Pp_lienquan/3. FedNH.pdf`, PDF pages
4-5, Eqs. (1)-(4) and Algorithm 1. Relevant text was refreshed in this review;
the earlier `FedNH_LightweightBERT_integration_review.md` contains the detailed
paper/author-function assessment. Source hashes are retained in the evidence.

The entire original simulator executable AST matches after removing only
the EXLSTM classes, factory branch and CLI choice, ignoring documentation.
This preserves:

- Fresh SGD per client/round, lr 0.01 with per-round decay 0.99, momentum 0.9,
  weight decay 1e-5, gradient clipping 10, CE and configured local epoch loops.
- Full post-training prototype collection in eval mode, using normalized
  sample features and normalized class means with class counts.
- Equal eligible-client body averaging, separately from count-weighted
  semantic prototype aggregation. The semantic aggregate is normalized,
  updated by rho 0.9 EMA, then normalized again. Missing classes retain their
  previous direction under the selected positive rho.
- Single-global-model cosine-head evaluation, with its existing metric schema.
  The method does not evaluate every client model over the full test set.
- Existing preprocessing, labels, windows, strides, recursive resolver, round
  logging, JSON summaries, method configuration and checkpoint serialization.

The prior report's reference distinctions remain explicit: orthogonal
initialization follows author code and is not claimed to solve the paper's
maximum-separation optimization exactly; unit-normalized local class means
follow the standard author branch; fixed30 is a selected supported option,
not every repository YAML default. E=1/B=512/K=10,K=100/T=10,T=30/full participation
and numeric IoV features are controlled benchmark settings rather than the
paper's complete image experiment.

## Notebook execution and reporting

All five cells remain code cells. Cell 0 and all cell metadata/outputs are
unchanged. The exact exporter/simulator writefile headers and standalone
Kaggle paths are retained. Inputs are discovered recursively below
`/kaggle/input/`; scripts and artifacts use `/kaggle/working/`. Canonical
local resolver fallbacks are preserved and both real CSV paths resolve
locally; those real datasets were not used for training in this task.

Cell 4 groups all twenty classifier/dataset/fleet entries together. Only
four EXLSTM entries are active, each running all three canonical Dirichlet
splits. The sixteen earlier-classifier entries are commented for manual
selection. CIC runs T10 and Trust runs T30. Its original CLI invocation,
FedNH hyperparameters and console templates are unchanged.

Cell 5 differs only in EXLSTM sample paths. It retains the standard presence,
loading, nonempty tensor state, expected final round and final macro-F1
checks. Deeper scientific validation remains outside the notebook.

Every round checkpoint retains the complete global model state, including
extractor, frozen prototype matrix and scale, plus `prototypes_W`, method
configuration, metrics and canonical metadata. Checkpoint semantics are
unchanged. Full optimizer/RNG resume support was not added.

The existing JSON already includes micro/macro/weighted metrics, accuracy,
MCC, per-class diagnostics and raw confusion matrices; none of those
calculations or keys changed. Excel now includes EXLSTM alongside the four
previous classifiers in Overall, FedNH trajectory and Confusion Matrix
sections. Summary/trajectory append micro precision, recall, F1 and MCC,
retaining existing column order, losses, timing and Segoe UI formatting.
Per-class F1/FPR/FNR aliases support both established key spellings.
Missing explicit micro scores fall back to saved single-label accuracy;
missing MCC is blank. Summaries and diagnostics use the final round.

The output names remain `CIC-IoV2024_Federated_Report.xlsx` and
`Trust-IoV_Federated_Report.xlsx`. Cell 4 launches training and exports.
For export-only recovery, cell 2 writes the exporter, which can be invoked
against available JSON without running the training cell.

## Validation and three review passes

Sixty local checks passed on Python 3.14 / PyTorch 2.12.1+cpu.

1. Source/interface review: entire-original-simulator preservation, exact
   shared EXLSTM executable AST, unchanged method wrapper and core, pinned
   author reference, source hashes, and independent read-only notebook-diff
   review. No new defect was found.
2. Method behavior: identical shared raw features after state transfer,
   normalized embeddings and explicit scaled-cosine logits, orthogonal frozen
   head, finite extractor gradients, actual two-epoch local SGD, frozen local
   prototypes and full normalized class-mean collection. An unequal-count
   oracle confirmed equal-client body averaging, count-weighted semantic
   updates, normalized EMA and absent-class retention.
3. Execution/reporting: twelve actual standalone EXLSTM T2 CPU configurations
   across both datasets/fleets and all three splits. K=100 eligibility was
   checked from actual per-client windows: all 100 clients were nonempty and
   contributed, rather than relying on the configured-client console count.
   All 24 checkpoints strictly reloaded and reproduced their full evaluation
   metrics. Twenty-four paired prior-classifier K10/T2 configurations yielded
   48 identical checkpoint pairs, including model/prototype tensors, method
   configuration and original metrics apart from elapsed time. Both Excel
   workbooks were reopened and checked against 60 configuration records;
   each contained 30 final rows, 60 trajectory rows and 30 diagnostic sections.
   Values, per-class aliases and matrices matched JSON. Existing summary
   values, field order, fonts, borders, alignment and number formats matched
   the saved canonical FedNH exporter. Of those 60 export records, 36 were
   actual synthetic CPU configurations and 24 old-model K=100 records were
   explicitly constructed export fixtures.

Five-cell compilation strips only the writefile header from script cells;
other cells are transformed with IPython TransformerManager before
`py_compile`. Actual notebook magics remain. ASCII-only source, no peak
selection token, runner dispatch, exact checkpoint-cell substitutions,
account-independent input fixtures, wildcard fallback and missing-partition
errors also passed. Path-only cases perform no training.

Evidence is under `scratch/fednh_exlstm_integration/`: original snapshot,
integration/validation scripts, `validation.json`, `synthetic_results.json`,
source hashes, independent review, compiled audit copies and CLI logs.
Temporary synthetic weights and workbooks were removed after verification.

Final notebook SHA-256:
`487f50791361b10912f8a5190d08938c59d32120a8c716d1c67d440c18281e43`.

Only FedNH's notebook, this report, supporting evidence and AGENTS.md were
changed. No live Kaggle/GPU or full real-data T10/T30 benchmark was run.
Next: the user runs the selected FedNH EXLSTM suite and reviews final-round
artifacts. TFL remains the next method priority.
