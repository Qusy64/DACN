# DACN experiment protocol

Read the current user instruction, the relevant parts of `AGENTS.md` and
`CLAUDE.md`, and the selected experiment's dated handoff, criteria, configuration,
and source. Use paths relative to the DACN workspace root. The latest authorized
protocol and the frozen run configuration determine which settings apply.
Historical notebook defaults and data maps are evidence about historical runs.
Surface conflicting specifications before preparing an affected experiment.

## Common evaluation

- Work on the authorized method and experiment only. Reuse the applicable
  canonical model, preprocessing, resolver, evaluation, and reporting code.
  Preserve data chronology and fit preprocessing and generator statistics on
  training data only. Use the held-out test set for evaluation and a
  training-derived validation split for method development.
- Use 16-row windows with the target at the last row. Each client trains on
  its own assigned windows. Preserve the full local epoch in the approved
  final experiment. Local smoke tests may use a clearly labeled reduced
  workload. Run local harness tests on the CPU, with at most two in parallel.
- Use the K values, seeds, model assignments, and enabled cells of the selected
  experiment. The four-stage design below defines target coverage. The frozen
  V4Gen workstation release has its own K = 100 scope.
- Report final communication round metrics as the primary results. Preserve
  trajectory and per-round checkpoints for audits. Preserve the selected
  method's Excel, JSON, and checkpoint schemas. For paired arms use the same
  data, windows, seeds, client assignment, and metric definition.

| Dataset | Official files | Target column | Windows and final round |
| --- | --- | --- | --- |
| CIC-IoV2024 | `ciciov2024_train.csv`, `ciciov2024_test.csv` | `specific_class` | Train stride 4, test stride 1, round 10 |
| Trust-IoV | `trust_iov_train.csv`, `trust_iov_test.csv` | `multiclass_attack_type` | Test stride 1, round 30. Read the approved train stride from the run configuration. |

## Four-stage benchmark plan

| Stage | Dataset | Fleet | Client counts | Partition |
| --- | --- | --- | --- | --- |
| 1 | CIC-IoV2024 | Homogeneous | 10, 100 | Canonical row maps |
| 2 | Trust-IoV | Homogeneous | 10, 100 | Context-preserving episode maps |
| 3 | CIC-IoV2024 | Mixed | 100, 500 | Canonical row maps |
| 4 | Trust-IoV | Mixed | 100, 500 | Context-preserving episode maps |

- A homogeneous case uses one of StandardMLP, Standard1DCNN, StandardGRU,
  LightweightBERT, EXLSTM, and DAGSNet across all clients. The full homogeneous
  stage evaluates all six architectures separately. A mixed case uses all six
  with the approved client assignment for its fleet size. At K = 100, the
  first five architectures each have 16 clients and DAGSNet has 20. At
  K = 500, those counts are 80 each and 100.
- Use Dirichlet alpha 0.01, 0.1, and 0.5 and training seeds 42, 1042, and 2042.
  Preserve checkpoints for each completed communication round and the
  corresponding configuration, logs, and reports. The fixed final round is
  10 for CIC-IoV2024 and 30 for Trust-IoV.
- Current priority: use the frozen HC-FedIoV V4Gen profile as the starting
  candidate for the new Trust-IoV work. Its local validation is evidence for
  prioritization. A matched final benchmark will establish the comparative ranking.
- Retain existing CIC-IoV2024 results and assets. V4Gen has no verified formal
  CIC-IoV2024 benchmark result. Its local validation pilot and smoke checks
  remain development evidence and must stay out of the benchmark results.
  Earlier methods will be rerun on Trust-IoV with the new episode partition
  in a later phase. Use matching
  episode maps, features, and evaluation when comparing methods directly.
  This plan identifies target coverage. Select the exact job scope separately
  before preparing or submitting a run.

## CIC-IoV2024

Use the processed byte features `DATA_0` through `DATA_7` and the canonical
row-level client assignments under
`federated_partitions/ciciov/k<clients>/client_indices_dirichlet_alpha_<alpha>.json`.
Keep the six `specific_class` labels and the benchmark's feature order.

## Current Trust-IoV

Read `TRUST_IOV_HANDOFF_2026-12-18.md` and the selected run criteria. New Trust-IoV
experiments use the authorized episode partition. Build or attach the approved
episode maps using Dirichlet partitioning over episodes of length 3 and
partition seed 42. Training windows are assigned once. Adjacent windows can
share source rows when their observation context overlaps. Keep train and test
streams separate. If a Kaggle attachment contains only the old row maps, report
the missing episode input and prepare the approved episode maps for attachment.

Use four labels in the selected encoder order: BENIGN, ON_OFF, OPPORTUNISTIC,
SELF_PROMOTING. The five behavior features for current work, in order, are
Experience of Interaction, Frequency of Interaction, Timeliness of Interaction,
Quality of Received Message, and Total Trust. Trustor and Trustee remain
metadata for grouping, ground truth, and attribution. Exclude them and identity
encodings from model inputs, generator statistics, and prediction-time scores.
Use a training reference for normalization. Keep historical binary, row-based,
and seven-feature scores associated with their own protocols.

## Frozen HC-FedIoV V4Gen workstation profile

The executable reference is `workstation/HCFedIoV_V4Gen_3seeds/suite.json` and its
campaign builder. Read its `CRITERIA.md` before execution or interpretation.
This is a standalone workstation release. Treat a Kaggle port as a separate
deliverable that requires local validation of the delivered notebook and
evidence from its actual Kaggle runtime.

- K = 100, seeds 42, 1042, 2042, each alpha 0.01, 0.1, 0.5. Pair the control
  and generator cases within each dataset, fleet, alpha, and seed.
- Homogeneous means 100 StandardMLP clients. Mixed means 16 each of StandardMLP,
  Standard1DCNN, StandardGRU, LightweightBERT, and EXLSTM, plus 20 DAGSNet
  clients. Preserve the registered architecture order and model configurations.
- Trust-IoV uses train stride 1, batch 64, and the five behavior features.
  `Consensus_Discrepancy` is off. The approved maps under
  `data/federated_partitions/trustiov/k100/client_windows_dirichlet_alpha_<alpha>.json`
  in the release bind the full training stream, stride, and label order.
- CIC-IoV2024 uses batch 512, except DAGSNet uses 64. Both datasets retain a full
  local epoch each round. Only the generator setting changes within a pair.
- Report calibrated fleet Macro-F1 at the fixed final round, per-seed pairs,
  the mean and sample standard deviation across seeds, final confusion
  matrices, and round trajectories. Separate the one-time logical generator
  payload from normal per-round traffic and distinguish payload from measured
  network use. Use the criteria file for the predeclared thresholds.
