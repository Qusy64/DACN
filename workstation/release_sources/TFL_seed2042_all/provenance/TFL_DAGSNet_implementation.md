# TFL with compact DAGSNet v2

Date: 2026-11-15 (Asia/Saigon). Authorized scope: TFL plus its supporting
validation/report and AGENTS handoff. No other FL notebook or shared classifier
was edited. The user-selected Track A classifier extension covers four groups
and all three canonical split names.

## Classifier integration

`federated_train_src/Src/TFL.ipynb` embeds the exact source and configuration
from `federated_train_src/models/dagsnet.py`, SHA256
`dfd2ff0a272dfaa57715413a94869969e00b2a2ba6242d97bf92e8ff81a5e091`. This is the existing compact native16 v2
reconstruction: Dense/Inception/Alex/Fire branches, per-branch attention,
BN/dropout, flatten/concatenate864, raw128 projection and trainable class head.
It consumes the canonical (B,16,8) or (B,16,7) numeric windows without resizing,
additional scaling or normalization. Its ordinary (logits,raw128) interface is
used directly. TFL does not need the frozen-prototype head used by FedNH.

| Dataset | Parameters | Trainable parameter tensors | Nonparameter buffers |
| --- | ---: | ---: | ---: |
| CIC-IoV2024 | 187286 | 189 | 108 |
| Trust-IoV | 187028 | 189 | 108 |

All189 parameter tensors, including BN gamma/beta and the class head, enter
the original signed TFL aggregation. The108 BN buffers use the existing
separate positive training-window weighting, with integer casts at both tiers.
The compression cache contains derived tensors, not additional model state.

DAGSNet remains the previously selected paper-guided classifier reconstruction,
not recovered author code or the full EDL-CMSO detector. Reference: Khan et al.,
Scientific Reports15:12236, DOI10.1038/s41598-025-94445-9, classifier Eqs.(38)-(50)
and Figure3. The specification is silent on this detail: complete branch widths,
depths, input mapping, attention form and compression settings. Existing compact
widths, native numeric inputs, dropout0.2, 10percent magnitude pruning and
per-output INT8-grid/STE assumptions are retained verbatim. FP32 dense kernels
remain in use; packed INT8 export does not imply hardware INT8 acceleration.
No architecture redesign or performance retuning was introduced.

## Preserved TFL reconstruction

Primary FL source: Zhou et al., Two-Layer Federated Learning With Heterogeneous
Model Aggregation for 6G Supported Internet of Vehicles, IEEE TVT70(6),
5308-5317, DOI10.1109/TVT.2021.3077893. The local PDF pages4-6, SectionsIII-IV,
Eqs.(1)-(9) and Figures2-3 were rendered and reviewed. There is no recovered
author implementation. Prior gap resolutions remain documented in
`TFL_CNN_implementation_plan.md` and `TFL_CNN_selected_configuration.json`.

Every original TFL calculation is preserved:

```text
distance_ij = Euclidean latitude/longitude distance
drive_i = (theta_i / 90) * ln(speed_i)
delta_ij = distance_ij / sum_group(distance_uj) + drive_i
RSU_j = sum_i(delta_ij * client_parameters_i) / J_j
xi_j = (J_j / configured_K) * ln(P_RSU_j / P_cloud)
global_next = sum_j(xi_j * RSU_j) / M_active
```

The signed coefficients are neither made positive nor normalized by their sum.
No clipping, residual update, loss term or averaging rule was added to improve
scores. Local training remains ordinary CE and fresh plain SGD, lr0.005,
momentum0, weight_decay0, E1, without a scheduler or gradient clipping. The
canonical drop-last/singleton handling and at-least-two-window eligibility
remain. Evaluation uses one shared global model after cloud aggregation.

The cloud computation is not uniquely defined by the paper's Eq.(9).
The specification is silent on this detail; D01's mean(xi*RSU) completion is
the existing authorized reconstruction, not newly recovered paper evidence.
D02 notation, D03/D04 fixed synthetic acquisition context/five RSUs, D05 local
optimizer and D06 buffer policy remain explicit assumptions. D07-D12 retain
the controlled benchmark stopping, participation, CE, backbones and evaluation.
Within a run all clients use the same model/state layout. No deployed 6G or
cryptographic protocol or exact original image experiment is claimed.

The frozen METHOD_SPEC, selected-configuration hash and embedded context bytes
are unchanged. K10 context SHA256 remains
`291ba08c2ffcdfb091815a673003ed4e8c67ba8560d66b905d2b051ee018b2bf`;
K100 remains
`1f62bfc7e8b7fc6fb1b570cd4e5714928c28241b6957ed1a11c8c15c1a5c840c`.
The original specification's four-model list is historical. DAGS-only metadata
records the current classifier separately under `classifier_extension`.
The shared classifier configuration's training text describes its initial
FedCD integration provenance; actual TFL SGD/lr/batch settings are recorded
in `method_config.effective_run` and are not overridden by that text.

## Kaggle workflow and artifacts

Five code cells, canonical templates, metric dictionaries, preprocessing,
labels, windows and resolver are preserved. Scripts/results use
`/kaggle/working/`; account-independent recursive discovery uses
`/kaggle/input/`. Exact exporter and `tfl_cnn.py` writefile headers remain.
Visible method labels stay TFL; legacy script/result prefixes and frozen
context/configuration references remain unchanged. No input image/plot code
was changed.

Cell4 enables only four DAGSNet groups: both datasets with K10/K100, each
running alpha0.5/0.1/0.01. CIC uses10 rounds and Trust uses30. DAGS batch64 is
the previously approved classifier-specific setting. The twenty previous
classifier entries remain commented, with batch512 and their original
settings when manually enabled. Cell5 remains the simple presence/load/state/
final-round/macro-F1 audit, with only the sample classifier/version paths changed.

DAGS outputs use `federated_results/{dataset}/k{K}/dagsnet_compact_v2/`.
Every round retains its complete CPU `model_state_dict`, final-round metrics,
canonical identity fields, method_config and context hash. Per-split sidecars
retain exact context bytes, effective configuration and aggregation diagnostics.
New configuration/version fields are limited to DAGS records. A final
`final_dagsnet_int8.pt` stores metadata and `packed_model_state`; load that entry
with a matching DAGSNet's `load_compressed_state_dict` for inference. Ordinary
round checkpoints remain available. No result cache or automatic training
resume mechanism was introduced.

Excel output retains `CIC-IoV2024_Federated_Report.xlsx` and
`Trust-IoV_Federated_Report.xlsx`. All six classifiers with available JSON are
included in Overall, TFL trajectory and Confusion Matrix sections. Accuracy,
micro/macro/weighted precision/recall/F1, MCC, losses and timing remain. Matrix
rows are actual classes and columns are predicted classes; counts are raw
integers, with class labels on both axes and per-class diagnostics underneath.
Export uses final T, preserves Segoe UI and the original field order, and
supports both per-class F1/FPR/FNR spellings. Cell4 trains; export-only recovery
can write/run the exporter from cell2 without retraining.

## Three review passes and validation

1. Source/interface: removing only DAGS definitions, factory/CLI registration
   and guarded DAGS artifact metadata restores the entire previous executable
   simulator AST. Each previous classifier and every unchanged method/shared
   function also match as exact source text. Shared DAGS source/configuration
   is embedded verbatim. Five-cell metadata, source ASCII and zero forbidden
   selection-token checks pass. `python -m py_compile` is applied to extracted
   script bodies and IPython-transformed audit/runner copies; notebook magics
   are preserved. Actual runner interpolation is checked without training.
2. Method/runtime: full batch64 tests on both schemas match the shared
   classifier's initialization, logits, raw128, gradients and two SGD updates.
   All parameters remain trainable, including the head. An independent oracle
   derives signed RSU/cloud weights from context and checks all189 parameter
   tensors and108 buffers, including two-tier integer casts. Twelve standalone
   T2 CPU configurations cover both fleets/schemas/all split names, with100
   eligible clients and five active RSUs at K100. States remain finite;
   ordinary and packed reloads exactly reproduce recorded evaluation.
3. Preservation/reporting: thirty native legacy T2 configurations yield60
   before/after checkpoint pairs identical except elapsed time, plus90
   byte-identical context/configuration/aggregation sidecars. Both reopened
   Excel workbooks match72 fixture records,36 final rows/72 trajectory rows/
   36 labeled matrices per dataset. All metrics and class values match JSON;
   matrix row sums agree with support and the diagonal reproduces accuracy.
   Aliases, integer display and Segoe UI pass. Versioned DAGS output discovery
   is exercised by the actual recursive exporter.

Thirty old-model K100 reporting records are fixtures only, not new training
results. Fixture split names exercise dispatch and partition loading rather
than reproduce real Dirichlet statistics. Real CSV paths are inspected
separately without training on them. A validation-helper return type was
corrected before the successful suite; the notebook source did not change.

Evidence: `scratch/tfl_dagsnet_integration/validation.json`
(37 passing main checks), `classifier_checks.json`, source hashes,
before snapshot, standalone CLI logs and `synthetic_results.json`. Two small
fixture workbooks remain. Temporary training weights were removed. CPU worker
limits occur only in isolated validation copies, not the production notebook.

No full-data or Kaggle/GPU benchmark ran. These checks do not establish Kaggle
runtime, GPU capacity or full-data scores. Next: upload the revised notebook,
run the selected DAGS suite and review actual final-round JSON/checkpoints/Excel
artifacts. No other FL method is selected by this integration.
