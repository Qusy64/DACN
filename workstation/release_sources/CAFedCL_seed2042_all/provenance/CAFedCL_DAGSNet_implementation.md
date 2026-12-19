# DAGSNet integration with CAFedCL

Date: 2026-11-11. Scope: add the current FedCD DAGSNet to CAFedCL without
changing the previous five classifiers or CAFedCL's existing calculations.
FedCD completion is user-reported; its final benchmark artifacts were not reviewed.

## Classifier identity and integration

The complete classifier is embedded in `federated_train_src/Src/CAFedCL.ipynb`
for standalone Kaggle execution. Its source and frozen configuration match
`federated_train_src/models/dagsnet.py` and the current FedCD inline definition
exactly. No classifier source, compression policy, initialization, or cache was
redesigned. FedCD and the reusable classifier were left unchanged.

This is the same compact reconstruction, configuration
`dagsnet_compact_native16_v2`: four Dense/Inception/Alex/Fire branches,
per-branch attention, BN/dropout, native single-channel 16-frame input,
864-dimensional concatenation, 128-dimensional representation and trainable
class head. Parameter counts remain 187,286 for CIC-IoV2024 and 187,028 for
Trust-IoV. Pruning, INT8 weight grids, straight-through gradients, cache
invalidation and packed INT8 export are identical. Training still uses dense
FP32 operations; packed export does not imply INT8 GPU acceleration.

The reference remains Khan et al., Scientific Reports 15:12236,
DOI 10.1038/s41598-025-94445-9, Eqs. 38-50 and Figure 3. Missing widths,
depths, input mapping, attention form and compression settings retain the
previously approved assumptions. The specification is silent on these details.
This integration does not recover author code or reproduce the full EDL-CMSO
pipeline. The paper-operation mapping and assumptions are documented in
`reports/audits/FedCD_DAGSNet_compact_implementation.md` and
`reports/audits/DAGSNet_selected_configuration.json`.

CAFedCL uses DAGSNet's ordinary `(logits, raw_latent128)` interface. Its local
loss, normalization inside prototype calculations, confidence calculation,
aggregation, optimizer, gradient clipping, global softmax-head evaluation,
preprocessing, label encoding and window construction are unchanged. The
classifier configuration's historical `training` string names its FedCD origin;
it is preserved for identity and does not dispatch losses. Executable training
is CAFedCL's original Adam at lr 0.001 and weight decay 0.0001, clipping at 1.0.

## Notebook and artifacts

The notebook retains five code cells. The runner defaults to four DAGSNet
groups: both datasets and K=10/100, each covering all three Dirichlet splits.
The previous twenty experiment entries remain grouped comments for manual
selection. DAGSNet uses the approved batch size 64; all previous commands retain
512. Dataset round counts remain CIC 10 and Trust 30.

DAGSNet writes below
`/kaggle/working/federated_results/{dataset}/k{K}/dagsnet_compact_v2/`.
Existing classifier paths are unchanged. Every round retains the ordinary CPU
model state and global prototypes. DAGSNet alone adds configuration metadata,
`classifier_config.json` and final `classifier_int8_round_{T:02d}.pt`.
The fifth cell performs only the canonical presence, valid state dictionary,
final round and macro-F1 checks, with additional DAGSNet sample paths.

Excel exporter changes are limited to registering DAGSNet in its three model
lists. Both dataset workbooks include all six classifiers in the final-round
summary, round trajectory and confusion-matrix/per-class sections. Existing
columns and formatting are retained: accuracy, micro/macro/weighted precision,
recall and F1, MCC, losses and duration. Missing explicit single-label micro
scores retain the existing accuracy fallback.

## Validation and review

Evidence: `scratch/cafedcl_dagsnet_integration/validation.json`,
`classifier_identity.json`, `integration.json` and `synthetic_results.json`.

1. Source review: all five cells compile, using IPython transformation for
   notebook syntax and stripping only writefile headers for the script cells.
   Source is ASCII with zero forbidden selection tokens. The complete original
   simulator's executable AST matches after removing additive DAGSNet guards
   and definitions. Existing notebook metadata/outputs and the environment audit
   cell are preserved.
   Runner command expansion, banners, simple canonical audit and recursive
   account-independent Kaggle input discovery were checked.
2. Training/reload review: twelve standalone two-round DAGSNet CPU fixture
   configurations cover both datasets, fleets and all split names, with all
   100 clients eligible at K=100. States and metrics are finite; strict reload
   reproduces evaluation exactly, including packed-weight predictions. On both
   schemas, direct full-batch64 comparisons with FedCD match initialization,
   outputs, every parameter gradient and two Adam updates exactly. All four
   branches receive nonzero gradients. Thirty old/new two-round runs cover all
   five earlier classifiers on both datasets and three splits at K=10: all 60
   checkpoint pairs, including global prototypes, and metrics match exactly
   except elapsed time.
3. Reporting review: 72 representative records cover six classifiers, both
   datasets, both fleets and all splits. Each reopened workbook contains 36
   final rows, 72 trajectory rows and 36 diagnostic sections; values match
   final-round JSON, per-class data and confusion matrices. Earlier-classifier
   report values and styles match the original exporter. Thirty legacy K=100
   records are reporting fixtures copied from K=10, not native training runs.

All 42 main checks and both full-batch classifier identity cases passed on
Python 3.14.6 / PyTorch 2.12.1+cpu. Local CSV and partition paths resolve, but no
real-data or Kaggle/GPU benchmark ran here. Fixture partitions exercise the
three filenames and execution paths; they are not statistical Dirichlet draws.
These checks establish local integration and regression evidence, not a GPU
runtime estimate or guaranteed identical results across hardware/library changes.
The existing method reconstruction and non-default local-epoch behavior were
not re-audited or changed by this classifier task.

Temporary training checkpoints were removed automatically after validation.
Only small scripts, logs, fixture JSON and fixture workbooks remain under the
scratch evidence directory. No master report or user benchmark artifact changed.

Next: upload this revised CAFedCL notebook, run the selected DAGSNet groups on
Kaggle, and review final-round JSON, matching checkpoints and both Excel files.
