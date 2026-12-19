# TFL-CNN implementation plan and selected reconstruction rules

Date: 2026-10-29 (Asia/Saigon). Revision: 1.

## 1. Decision and authorized scope

The user requested an implementation plan, selection of appropriate alternatives
for gaps in the article, and a report documenting the process. This document
selects a complete main configuration. The selections are made under that user
request; they are not statements of author intent or instructor endorsement.

The target is a paper-based reconstruction of TFL-CNN for the existing IoV IDS
benchmark. Implement printed equations literally where executable, interpret
inconsistent notation explicitly, and complete missing rules using the choices
below. Performance is not a criterion for changing the formulas.

This task creates planning documents, configuration/context manifests and small
arithmetic fixtures. It does not create a notebook or run FL training. The planned
notebook is `federated_train_src/Src/TFL-CNN.ipynb`; implementation is a subsequent
task. Other method notebooks and original sources remain unchanged.

## 2. Evidence and claim boundary

Primary source: the supplied paper, "Two-Layer Federated Learning With
Heterogeneous Model Aggregation for 6G Supported Internet of Vehicles," IEEE
Transactions on Vehicular Technology 70(6), 5308-5317, 2021.

- Sections III-A/B, printed pp5310-5311: common model, horizontal FL, vehicle,
  RSU and cloud tiers; supervision/coverage determines vehicle-to-RSU association.
- Section IV-A, p5311, Eqs. (1)-(3): CNN, softmax and supervised local objective.
- Section IV-B, p5312, Eqs. (4)-(8): context-weighted RSU aggregation and RSU
  coefficients derived from participation and computing power.
- Section IV-C, p5313, Eq. (9) and Fig. 3: cloud update, broadcast and round loop.
- Section V, pp5313-5314: image experiment, 25 RSUs, learning rate 0.005 and
  maximum 1000 iterations. These are not the current IDS benchmark settings.

The Aalto [accepted author manuscript](https://acris.aalto.fi/ws/portalfiles/portal/66511678/ELEC_Zhou_etal_Two_layer_Federated_Learning_IEEE_Transactions_on_Vehicular_Technology_2021_acceptedauthormanuscript.pdf)
contains the same incomplete cloud-update connection. No author source has been
verified. The earlier review is
[TFL_CNN_paper_review.md](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_paper_review.md).

Permitted claim: literal printed trainable-parameter rules where specified,
with documented cloud, notation, context, optimizer and buffer completions.
Do not claim the uniquely recovered author implementation, original image/CNN
results, cryptographic security or deployed 6G performance.

## 3. Algorithm selected for implementation

Let K be the configured fleet capacity, fixed at 10 or 100. Five RSUs are
configured for both fleets. S_j contains clients assigned to RSU j that can
provide a valid update under the canonical minibatch policy. J_j = |S_j|.
A client does not become inactive because of a bad loss or nonfinite update;
those are failures. Let A be RSUs with J_j > 0 and M_active = |A|.

Interpret omega as the trainable parameter vector, including every classifier
head parameter and BatchNorm scale/bias. Nonparameter state is handled separately
in Section 6 because the article does not define those buffers.

For every round t = 1,...,T:

1. Freeze one copy of the current global model state for broadcast to every
   eligible client. All clients use the same architecture and initialization.
2. Each client trains a fresh working copy of that broadcast state using local
   labels and the selected cross-entropy/SGD settings. There is no persistent
   private backbone or auxiliary model. Only model state is returned.
3. Compute, in float64 for scalar coefficients:

       d_ij = sqrt((lat_i-lat_j)^2 + (lon_i-lon_j)^2)       [Eq. 5]
       drive_i = (theta_i/90) * ln(speed_i)                 [Eq. 6]
       delta_ij = d_ij / sum_{u in S_j}(d_uj) + drive_i     [Eq. 7 interpretation]

4. Aggregate each RSU's trainable parameters:

       omega_RSU_j = (1/J_j) * sum_{i in S_j}(delta_ij * omega_i)  [Eq. 4]

5. Compute the RSU coefficient using nominal capacity K, not active-client count:

       xi_j = (J_j/K) * ln(P_RSU_j/P_cloud)                 [Eq. 8]

6. Apply the selected cloud completion:

       aggregate = (1/M_active) * sum_{j in A}(xi_j * omega_RSU_j)
       update = aggregate - omega_global
       omega_global_next = omega_global + update = aggregate

   The cloud mean and the definition of update are added rules. They mirror the
   count-based mean in Eq. (4), use Eq. (8)'s coefficients, and make Eq. (9)
   executable without adding a cloud dataset, gradient loss or server optimizer.
   The update is not asserted to be the gradient of a paper-defined cloud loss.
   Load aggregate directly as the next parameter state. The subtract/add
   identity is algebraic; actually recomputing it in float32 can introduce
   cancellation. The difference may be recorded as an update diagnostic.
7. Aggregate buffers by the separate canonical rule, load the complete global
   state, evaluate that one global model, and write the canonical round record
   and checkpoint. Broadcast this new state at the next round.

All available RSUs and their eligible supervised vehicles participate. Maintain
canonical client-ID processing order while routing snapshots to the relevant
RSU accumulator. This is equivalent to independent grouped aggregation because
each local update starts from the same frozen broadcast. Preserve uploaded
states by cloning or immediate independent accumulation, preventing aliasing.

## 4. Paper-to-code decisions and rationale

| ID | Source/gap | Selected rule | Status and rationale |
| --- | --- | --- | --- |
| D01 | Eqs. (8)-(9), Fig. 3 line13 omit the cloud calculation | Mean of signed xi-weighted RSU parameter vectors over M_active; update = aggregate-current | Core missing-rule completion. Symmetric with Eq. (4), requires no extra optimizer/data; not uniquely specified by the article |
| D02 | Eq. (7) sums an RSU index over a vehicle count | Sum distances over uploading vehicles of one fixed RSU | Minimal notation interpretation supported by J's definition |
| D03 | Physical/context conventions and measurements absent for IDS | Natural logarithms; materialized synthetic acquisition snapshots described below | Declared simulation input; no inference from CAN bytes, trust IDs, labels or test results |
| D04 | RSU topology for K10/K100 absent | Five RSUs for both K values, balanced seeded assignment | Keeps RSU count fixed while changing fleet size; two/twenty assigned clients per RSU |
| D05 | Local optimizer unspecified; only rate 0.005 reported | Fresh plain SGD, lr0.005, momentum0, weight_decay0, no scheduler or gradient clipping; one local epoch, batch512 | SGD is a simple gradient-descent completion. Applying the published rate locally is an interpretation. Zero decay preserves the displayed CE objective without extra regularization |
| D06 | Nonparameter model state unspecified | Signed formulas for every trainable parameter; canonical positive training-count weighting for buffers | Explicit state-policy extension required for canonical BatchNorm backbones; no parameter sign repair |
| D07 | Convergence threshold unspecified; original maximum1000 | Exactly CIC10/Trust30 rounds, final-round reporting | Required benchmark adaptation, with early stopping disabled |
| D08 | Encryption/secure aggregation named without protocol | Single-process numerical simulator; no cryptographic protocol/network emulation | Scope limitation, not a claim of security or 6G reproduction |
| D09 | J refers to both supervision and received uploads; empty groups unspecified | J counts eligible uploading clients; K stays nominal; exclude empty RSUs; reject zero total participation | Explicit participation/edge-case completion; eligibility determined before training |
| D10 | Eq. (3) sample/class notation inconsistent | Ordinary unweighted multiclass cross-entropy on logits | Consistent with Eq. (2)'s softmax and labeled supervised task; no focal/class-balanced/auxiliary loss |
| D11 | Original CNN dimensions and IDS models differ | Preserve all four canonical backbones, windows, preprocessing and batch-tail policy | Previously authorized benchmark adaptation; no original CNN architecture claim |
| D12 | Prediction/global model specified; benchmark test protocol supplied by user | Evaluate one shared global model once per round on the canonical test set | Native common-model inference; no per-client prediction ensemble or personalized-model average |

The specification is silent on these missing implementation details. D01-D12
record the chosen resolution rather than attributing undocumented choices to
the authors. These selections are fixed before benchmark outcomes are known.

### Explicit printed rules retained

- Keep Eq. (4)'s /J_j. Do not divide trainable parameters by sum(delta).
- Keep Eq. (5)'s Euclidean latitude/longitude distance, without substituting
  inverse distance, a geodesic distance or another proximity score.
- Keep Eq. (7)'s distance-proportional contribution despite the prose's nearby-
  data preference. Only its summation index is interpreted.
- Keep Eq. (8)'s signed log(P_RSU/P_cloud). Do not invert, take an absolute value,
  add softmax or clip valid negative values.
- Do not introduce training-sample-count weights into the trainable-parameter
  rules. Those counts are used only for the explicit nonparameter-buffer policy.
- Keep one common model within a run; use separate runs for the four backbones.

## 5. Selected context and topology, with materialized inputs

Use context seed4242 independently of canonical training seed42. Five RSUs have
centers (latitude,longitude) = (35.0,139.0+0.002*j), j=0,...,4. Their normalized
computing powers are [0.1,0.2,0.3,0.4,0.5], while cloud power is1.0. Values are
synthetic capacity indices, not measured CPU/GPU specifications.

Rank canonical integer client IDs by full SHA256 of this ASCII string, with ID
as a numeric tie-breaker; divide the ranked IDs into five equal consecutive groups:

    tfl_cnn/context_v1|seed=4242|assignment|K=<K>|client=<id>

Generate four K-independent per-client scalar uniforms from:

    tfl_cnn/context_v1|seed=4242|field=<field>|client=<id>

Fields are radius, bearing, speed, theta. Convert the first53 digest bits to
u = integer/2^53, in [0,1). This does not consume training RNG state.

    radius = 0.00005 + 0.00025*u_radius           (coordinate degrees)
    bearing = 2*pi*u_bearing                     (radians)
    latitude = RSU_latitude + radius*sin(bearing)
    longitude = RSU_longitude + radius*cos(bearing)
    speed = 5 + 20*u_speed                       (m/s)
    theta = 90*u_theta                          (degrees)

Round radius/bearing first and resulting coordinates/speed/theta to12 decimal
places. Theta is a supplied synthetic acquisition-direction attribute; the
article does not define its physical reference, so it is not derived from the
position bearing. All logs are natural logs.

The two materialized manifests are authoritative. SHA256 covers exact archived
JSON bytes, including line endings and the final newline, not semantic JSON.
Future standalone code should embed those bytes as base64 payloads, decode and
verify the hashes, parse them, and archive copies with write_bytes. Do not
reserialize those copies. This avoids cross-platform trig/rounding or newline
drift and any extra Kaggle input requirement. The generator remains
evidence of provenance rather than an instruction to resample until scores look
favorable. Clients shared between fleet sizes have the same radius, bearing,
speed and theta; balanced assignments can differ with K.

| Fleet | RSUs | Assigned clients/RSU | Context manifest SHA-256 |
| --- | --- | --- | --- |
| K10 | 5 | 2 | 291ba08c2ffcdfb091815a673003ed4e8c67ba8560d66b905d2b051ee018b2bf |
| K100 | 5 | 20 | 1f62bfc7e8b7fc6fb1b570cd4e5714928c28241b6957ed1a11c8c15c1a5c840c |

For a given K, use the same manifest for both datasets, all backbones, all
Dirichlet splits and every round. These represent repeated acquisition snapshots,
not a moving-vehicle trajectory. They are generated without reading data/labels;
chance realized correlation with class partitions is still possible. Never
resample or reorder context after seeing losses or test metrics.

Eligibility and coefficient denominators are recomputed from each canonical
partition's available local windows. Context is not redistributed to fill an
empty group. All nonempty assigned groups remain independent of test outcomes.

## 6. Model parameters, buffers and numerical behavior

All four actual canonical backbones contain BatchNorm, including the GRU and
LightweightBERT 128-D projections. A negative cloud coefficient applied to an
entire state_dict can produce negative running_var and undefined inference.
This was demonstrated with an isolated BatchNorm fixture, not an FL experiment.

Selected policy:

1. Partition state keys using actual named_parameters and named_buffers. They
   must be disjoint and together account for every serialized state key.
2. Apply Eq. (4) and the signed cloud completion to all trainable parameter
   keys, including BatchNorm gamma/beta. No parameter is exempted by layer type.
3. Apply the inspected canonical positive training-window-count aggregation to
   nonparameter buffers at each tier: client counts n_i inside RSUs, then
   N_j=sum(n_i) for RSUs at the cloud. Reuse canonical float32 accumulation and
   load_state_dict's integer-counter casting at EACH tier before the next tier.
   Do not multiply buffers by delta
   or xi. This policy is a documented addition, not an author-defined rule.
4. Keep checkpoint model_state_dict as actual CPU clones of the complete global
   model state. Buffer handling does not change backbone architecture or keys.

This avoids the specific negative-variance failure; it does not guarantee stable
training, correctly calibrated statistics or good scores for signed parameters.
Do not modify weights/formulas to improve performance. Record numerical failures
as failures under the selected reconstruction.

Preserve the inspected canonical minibatch convention: drop_last when the local
window count exceeds the batch size, and skip batches of size<=1. With the
selected defaults, a client must have at least two windows to provide a valid
training update. This is disclosed as classifier/batching eligibility, not a
paper-specified minimum dataset size. Buffer weights use canonical local window
counts, not held-out counts. Do not alter the existing partitions/window slicing.

Reject invalid power/speed, zero distance denominators, invalid membership,
nonfinite loss/updates/state or negative/nonfinite buffer variances. Do not hide
those failures by dropping a client, clipping model parameters, adding epsilon,
uniform-weight fallback, resampling context or reducing the learning rate.
If no RSU can upload, fail the configuration instead of reporting an untrained
global state as a completed benchmark. Standard final-cell inspection remains
simple; deep domain/state diagnostics belong in external validation scripts.

## 7. Fixed benchmark and Kaggle integration

Track B: StandardMLP, Standard1DCNN, StandardGRU and LightweightBERT; two datasets;
K10/K100; all three Dirichlet modes. Total16 groups x3 splits =48 configurations.
All backbone feature interfaces remain128-D. There is no private model in this
method. Preserve CIC DATA_0..7 and Trust's seven canonical features,
label encoding, train-only Trust preprocessing and temporal order.

| Dataset | Window | Train/test stride | Final round |
| --- | --- | --- | --- |
| ciciov | 16 | 4/1 | 10 |
| trustiov | 16 | 2/1 | 30 |

The future notebook keeps exactly five code cells:

| Cell index | Planned content |
| --- | --- |
| 0 | Canonical environment and recursive /kaggle/input/ CSV/partition audit |
| 1 | Exact writefile header for /kaggle/working/export_reports.py; canonical exporter with method substitution |
| 2 | Exact writefile header for /kaggle/working/tfl_cnn.py; full standalone method, embedded context inputs and canonical shared infrastructure |
| 3 | Canonical numbered runner and unbuffered Python calls; all16 groups/all3 modes; suite-end export/listing |
| 4 | Canonical basic final-checkpoint inspection: presence/load, final round, tensor state and final macro-F1 |

Use the exact user-supplied universal resolver, recursive Kaggle discovery,
canonical local fallback order and partition wildcard fallback. Scripts and
generated artifacts remain under /kaggle/working/ through canonical paths.
Do not hardcode usernames or require extra dataset attachments for context.

At implementation, reread needed verified canonical sections before copying.
Reuse backbones, preprocessing, windows, resolver, metrics, output templates,
round-history tracking and report formats. Native global-model evaluation should
follow the common-model reference. Replacing a reference's focal loss with CE
and its optimizer with selected SGD are explicit local-method changes.

Keep round_{r:02d}.pt for every r and the required standard checkpoint keys.
Only the current shared global model is required for inference; no latest-only
private-model bundle is necessary. Automatic resume is outside the initial scope.
Run sequential clients using one working model and CPU RSU accumulators rather
than retaining K GPU models. This is an implementation strategy, not a measured
memory/runtime claim. Use the canonical evaluation batch size and GPU selection.

Preserve canonical JSON/Excel metric schemas, final-only values, 80-character
banners, field order and progress formatting. Store method_config.json,
context_manifest.json and aggregation_diagnostics.json beside outputs, and
include method_config/context hash in checkpoint metadata. Additional method
diagnostics must not become extra fifth-cell checks or alter shared metric rows.

## 8. Implementation phases and acceptance criteria

1. Freeze the selected configuration and context hashes. Record source/canonical
   provenance and a mapping from every algorithm block to its equation or D-ID.
2. Create only the authorized TFL-CNN notebook when implementation is requested.
   Start from the verified five-cell shared structure; keep all four backbones.
3. Implement global broadcast, local CE/SGD, RSU accumulation, cloud completion,
   separate buffer state, native global inference and standard artifacts.
4. Validate structure and shared reuse: five code cells, exact writefile
   headers/newlines, ASCII source, forbidden-tracking-token absence, captured48
   runner configurations, exact template comparison, and actual IPython-aware
   extraction/py_compile. Syntax checks alone do not prove method correctness.
5. Validate equations independently: distance/drive/delta/xi, literal /J, signed
   cloud mean and update identity, no hidden sample weights for parameters,
   positive buffer policy, upload isolation, frozen global broadcast and empty/
   invalid-input rules. Compare tiny fixtures with manually calculated values.
6. Run two-round synthetic CPU fixtures for all four backbones on both schemas;
   verify genuine local updates, actual global inference, every-round saves,
   strict full global-state reload and unchanged final metrics. Check real local
   path presence separately from fixture-based nested-Kaggle discovery.
7. Test fresh standalone BERT subprocesses across all three modes, embedded
   context export, canonical fifth-cell inspection and final-only Excel export.
   Deep checks stay outside the notebook's fifth cell.
8. Deliver the notebook with validation evidence and remaining limits. A real
   Kaggle/GPU smoke run precedes full benchmark execution; no local fixture is
   described as a Kaggle benchmark. Keep one selected reconstruction for the
   main48 configurations; do not pick a cloud policy from test performance.

Alternatives considered but not selected: normalization by sum(delta) at the
edge; normalization by sum(xi) at the cloud; a separate server SGD/Adam step;
inverse-distance or absolute-value weights; M changing with K; cross-client
private models; and a guessed encryption scheme. They change explicit formulas
or add more rules. Any future sensitivity study must be separately declared and
must not replace the main reconstruction after inspecting test scores.

## 9. Verification completed for this plan

33 planning records passed. These cover deterministic/materialized contexts,
five balanced groups, coefficient domains/signs, identical hardware coefficients
in all-eligible K10/K100 fixtures, two-stage versus expanded scalar arithmetic,
Eq. (9) replacement identity and a float32 cancellation counterexample,
two-tier positive-buffer means/counter casting, empty-RSU/zero-participation
handling, parameter/
buffer partitions of all four exact canonical backbones, and an isolated BN
negative-variance fixture plus the selected positive-buffer handling. Inspected
FedAvg/FedProto/centralized-BERT source hashes remained unchanged.

No FL training, real-data learning, notebook implementation, Kaggle filesystem,
GPU run, full benchmark, convergence/stability result or runtime estimate was
performed. Synthetic scalar outputs are arithmetic examples, not model scores.

Artifacts:

- [Selected configuration](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_selected_configuration.json).
- [K10 context](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_context_k10.json).
- [K100 context](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_context_k100.json).
- [Planning checks](C:/Users/vanqu/Hoc_tap/DACN/scratch/tfl_cnn_plan/planning_checks.json).
- [Reproducible artifact generator](C:/Users/vanqu/Hoc_tap/DACN/scratch/tfl_cnn_plan/prepare_plan_artifacts.py).
- [Independent context review](C:/Users/vanqu/Hoc_tap/DACN/scratch/tfl_cnn_plan/context_review.md).

The independent final context review reconstructed all110 client records and
confirmed both hashes. Its repetitive per-client assertions are not counted as
additional distinct scientific methodology checks. Evidence:
[context_final_review.json](C:/Users/vanqu/Hoc_tap/DACN/scratch/tfl_cnn_plan/context_final_review.json).

The main configuration is now selected and documented. Its cloud/buffer/context
completions are reproducible choices, not recovered author specifications.

## 10. Notebook implementation follow-up

The user subsequently authorized implementation. TFL-CNN.ipynb is created and
locally validated under these selected rules. Current outcome, notebook hash,
actual CPU evidence and limits are in
[TFL_CNN_notebook_implementation.md](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_notebook_implementation.md).
The selected configuration remains an immutable planning-stage snapshot; its
status string describes that stage rather than current completion. No selected
scientific rule or frozen context was changed during implementation.
