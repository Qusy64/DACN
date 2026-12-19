# FedSA with compact DAGSNet v2

Date: 2026-11-15 (Asia/Saigon). Authorized scope: FedSA notebook, its supporting
validation/report and AGENTS handoff. This explicit selection supersedes the
earlier deferral for this new FedSA classifier suite. No other FL notebook or
shared classifier was edited.

## Classifier and method interface

`federated_train_src/Src/FedSA.ipynb` embeds the exact compact native16 v2
classifier and configuration from `federated_train_src/models/dagsnet.py`, SHA256
`dfd2ff0a272dfaa57715413a94869969e00b2a2ba6242d97bf92e8ff81a5e091`. Dense/Inception/Alex/Fire branches, per-branch
attention, BN/dropout, flatten/concatenate864, raw128 projection and trainable
DAGSLinear head remain identical. Inputs remain native (B,16,8)/(B,16,7) numeric
windows. No resizing, extra preprocessing, feature normalization, frozen head
or new FL objective was introduced.

The head has the ordinary linear out_features contract required by FedSAClient.
FedSALoss calls that same head directly on semantic anchors for calibration.
Pruning/weight-grid training apply through its established DAGSLinear forward,
including the existing STE gradients. All model parameters remain trainable.
Parameter counts remain187286 for CIC-IoV2024 and187028 for Trust-IoV.

DAGSNet remains a declared classifier reconstruction, not recovered author code
or the full EDL-CMSO detector. Reference: Khan et al., Scientific Reports15:12236,
DOI10.1038/s41598-025-94445-9, classifier Eqs.(38)-(50) and Figure3. The
specification is silent on this detail: full branch widths/depths, input mapping,
attention form, dropout rate and compression schedule. Existing compact widths,
native input, dropout0.2, 10percent magnitude pruning and per-output INT8-grid/STE
assumptions are retained. Kernels still compute dense FP32. Packed INT8 export
does not imply hardware INT8 acceleration. The shared configuration's training
text describes its initial FedCD provenance; the actual experiment follows the
unchanged FedSA optimizer/loss settings below.

## Scientific target and inherited qualifications

Primary FL source: Zhou et al., FedSA: A Unified Representation Learning via
Semantic Anchors for Prototype-based Federated Learning, AAAI-2025.
`Paper/Cac_Pp_lienquan/FedSA.pdf` pages3-5 were rendered and reviewed, including
the separate extractor/classifier interface, semantic anchors and Eqs.(5)-(10).
The existing `FedSA_EXLSTM_implementation.md` contains the earlier assessment.
No new author implementation or training schedule was recovered in this task.

The original FedSALoss, FedSAClient and FedSAServer source is byte-identical.
This retains classification, anchor regularization, margin-enhanced contrastive
learning and head calibration, with lambda1=0.1/lambda2=0.01/lambda3=1.0. Clients
keep private models and persistent Adam optimizers at lr0.001, weight_decay1e-4,
clip1.0 and E1. Post-step prototype extraction remains in training mode during
the last local epoch. Server sample-count weighted class prototypes update
anchors through alpha0.9 EMA. Model weights are not averaged or broadcast.

The existing benchmark's fidelity qualifications remain explicit:

- Printed Eq.(5) sums class distances; code averages classes present in each
  minibatch. Margins/prototypes use minibatch estimates.
- Uploaded prototypes mix successive optimizer states and dropout draws,
  rather than a complete frozen end-of-training feature pass.
- The paper describes a trainable anchor embedding; the notebook initializes
  it under no_grad and thereafter uses EMA. Its author training schedule is
  not established by this task.
- The notebook's conventional per-class count-weighted average omits the
  additional outer client-count factor printed in Eq.(3).
- Class-balanced focal classification, Adam and the controlled IoV data pipeline
  retain the existing benchmark recipe rather than the entire image experiment.

This integration preserves that recipe and its core components. It is not an
unqualified exact reproduction of every printed equation or recovered author
code. No score-improvement mechanism, optimizer change or loss retuning was added.

## Evaluation and support-count correction

FedSA evaluates every active private model on the same global test loader,
averages their confusion matrices equally, and derives metrics from the mean.
It does not average prediction probabilities or individual client F1 scores.
The mean matrix can contain fractions. Rows are actual labels; columns are
predictions. The evaluation scope and its K-dependent runtime cost are unchanged.

Validation found a pre-existing count-reporting defect: the original
`int(support[i])` could turn a floating row total such as2.99999996 into2.
Because every active client sees the same test set, each row's mathematical
support is an integer. The serializer now uses `int(round(support[i]))`.
This changes only per-class support metadata. Model states, anchors, matrix
cells, accuracy, micro/macro/weighted metrics, FPR/FNR and loss remain unchanged.

The exporter likewise derives the Support column from the rounded matrix row
for FedSA records when a matrix is available. This repairs the Excel count even
for previously saved JSON, without retraining or modifying that JSON. Records
without a matrix retain their available diagnostics; this fix cannot recreate
missing matrices. Before-fix fixture evidence records53 affected per-class
entries, including explicitly constructed legacy K100 reporting fixtures.
The successful rerun records zero remaining support discrepancies.
Export-only recovery is tested on reporting fixtures reconstructed from those
recorded support values and unchanged matrices, not on actual Kaggle artifacts.

## Notebook execution, cache and artifacts

Five code cells, notebook/cell metadata, preprocessing, labels, windows, resolver
and output templates remain. Exact writefile headers use export_reports.py and
fedsa.py below `/kaggle/working/`. Inputs are discovered recursively below
`/kaggle/input/`, independent of account names. Real local CSV paths and partition
directories are inspected separately; no real data was used for training here.

Cell4 enables four DAGSNet groups: both datasets/fleets, each with all three
Dirichlet modes. CIC passes T10; Trust passes T30. DAGS batch64 is the previously
approved classifier-specific setting; twenty prior entries remain commented
with batch512. The existing loss hyperparameters and CLI defaults are retained.
Use the provided explicit round settings; the inherited standalone CLI default
is10. Cell5 only substitutes DAGS/version sample paths in the simple canonical
presence/load/state/final-round/macro-F1 audit.

DAGS outputs are isolated in
`federated_results/{dataset}/k{K}/dagsnet_compact_v2/`. DAGS JSON records
configuration/version and actual CLI settings. Its cache accepts only matching
complete final-round histories with raw matrices and consistent support counts;
missing matrix, configuration, T or settings rejects the skip. The old
classifiers' cache behavior is unchanged. Older incomplete results are not
automatically repaired or resumed by this extension.

Every ordinary round checkpoint keeps the original anchors, metrics and CPU
client0 model_state_dict, explicitly identified by model_state_client_id0 and
evaluation_scope mean_client_confusion_matrix. There is no FedSA global model.
These representative checkpoints alone cannot reproduce the fleet's score.
DAGS adds method_config metadata and a final `final_dagsnet_int8.pt` containing
every client's compressed model, sample counts, anchors and final metadata.
Load each client model with `load_compressed_state_dict`, restore active sample
counts and evaluate through the unchanged fleet evaluator. Exact reproduction
was checked using the same class-balanced criterion. This is a supplementary
final inference artifact; optimizer/RNG training-resume state is not added.
Writing local checkpoints does not change FedSA's prototype/anchor protocol.

Both dataset Excel workbooks include all six available classifiers in Overall,
FedSA trajectory and Confusion Matrix sections. Accuracy, micro/macro/weighted
precision/recall/F1, MCC, losses and timing remain complete and use final T.
Matrix values remain numeric fractions, displayed up to four decimals; the
Support correction does not round or alter matrix cells. Labels, diagnostic
aliases, Segoe UI and column order remain. Cell4 trains; cell2 plus the exporter
can regenerate reports from available JSON without launching training.

## Three review passes and evidence

1. Source/interface: removing the additive DAGS definitions, factory/CLI/cache
   helpers and guarded metadata restores the previous executable AST, allowing
   only the explicitly declared support-count conversion. All five older model
   definitions, the complete loss/client/server and shared processing retain
   exact source. Exporter differences are restricted to DAGS model-list entries
   and the declared Support correction. Five cells, ASCII, zero forbidden
   selection-token occurrences and py_compile pass. Script headers alone are
   stripped; other audit copies use IPython transformation.
2. Classifier/method: full batch64 on both schemas matches shared DAGS loss
   components, gradients, calibrated-head gradients and two Adam updates.
   Independent oracles check sample-count prototype aggregation, EMA/missing
   classes and a deliberately fractional mean confusion matrix. Twelve native
   T2 CPU cases cover both fleets/schemas/all mode names, with100 nonempty clients
   at K100, finite anchors/models, strict representative reload and exact full
   packed-fleet evaluation reproduction.
3. Preservation/reporting: thirty native legacy T2 configurations give60
   checkpoint pairs and600 private-client/round state-digest pairs. All model
   states, anchors, matrices, scores and losses match before/after; only timing
   and corrected Support metadata differ. Both reopened workbooks cover72
   records,36 final rows/72 trajectory rows/36 labeled matrices per dataset.
   Every metric and matrix cell matches JSON. Fractions remain unrounded;
   matrix totals, accuracy and support reconciliation pass. DAGS cache guards
   are checked without extra training.

Thirty legacy K100 records are reporting fixtures only. Fixture split names
exercise partition/loading control flow, not original Dirichlet statistics.
The validation helper was corrected to compare complete current schemas rather
than exclusions from the historical EXLSTM migration. The count bug was then
fixed and the affected full suite rerun. No training behavior was changed.

Evidence: `scratch/fedsa_dagsnet_integration/validation.json`
(38 passing main checks), `classifier_checks.json`, source hashes,
source snapshots, native logs, saved fixture records, support-fix evidence and
two small fixture workbooks. Temporary training weights were removed, including
the interrupted test fixture. CPU thread limits affect isolated test copies only.

No full-data or Kaggle/GPU experiment ran. Local checks do not establish GPU
capacity, full-data accuracy, numerical stability or runtime. Next: upload this
revision, run the selected Kaggle suite and review actual final-round artifacts.
No next FL method is selected.
