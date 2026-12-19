# TFL-CNN Kaggle notebook implementation and verification

Date: 2026-10-29 (Asia/Saigon).

## Outcome and scope

The user authorized notebook implementation after reviewing the selected plan.
Created [TFL-CNN.ipynb](C:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/TFL-CNN.ipynb)
with StandardMLP, Standard1DCNN, StandardGRU and LightweightBERT. The default
runner covers Track B: 16 model/dataset/fleet groups, each with all three
Dirichlet modes, giving 48 configurations.

Only this new notebook and its supporting evidence/documentation were written.
Existing method notebooks, canonical backbone source and the source paper were
not changed. This is an implementation of the selected paper-based
reconstruction, not an author-code release or uniquely recovered author method.

Notebook SHA-256:
`3083c861bc9a02d424b88f69799d8ed99465df78d72cb7fe4ac022be7323f1f4`.

## Evidence and selected target

Paper: Zhou et al., "Two-Layer Federated Learning With Heterogeneous Model
Aggregation for 6G Supported Internet of Vehicles," IEEE TVT70(6), 5308-5317,
2021, DOI10.1109/TVT.2021.3077893. Method evidence is Sections III-IV,
Eqs. (1)-(9) and Figs.1-3. Original image experiments and their performance
claims are not reproduced by the IDS substitutions.

The [implementation plan](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_implementation_plan.md)
and [selected configuration](C:/Users/vanqu/Hoc_tap/DACN/reports/audits/TFL_CNN_selected_configuration.json)
remain the scientific target. Configuration SHA-256 is
`c598f4e62c438a0e1dfebf24490be46105aa4d37dc515b40a9b1277e076b1528`.
Its planning-stage status is a historical frozen snapshot; current implementation
status is recorded here and in AGENTS.md. All D01-D12 choices are embedded as
runtime method metadata, with actual run parameters recorded separately.

## Implemented learning and communication

Each round starts with one frozen copy of the current global model. Every
eligible client receives that same state and trains locally with ordinary
unweighted cross-entropy and a fresh plain SGD optimizer. Defaults: lr0.005,
momentum0, weight_decay0, E1 and B512. There is no additional regularization,
scheduler or gradient clipping. The optimizer choice and assignment of the
reported rate to local updates are documented gap resolutions.

Clients run sequentially using one working model; independent CPU accumulators
route updates to their assigned RSUs. The method retains no private client
models or auxiliary model. The original canonical batch-tail/singleton behavior
is retained: drop_last when local windows exceed batch size; skip batches of
size<=1. Default eligibility therefore requires at least two local windows.

The core parameter update is:

    distance_ij = Euclidean distance of latitude/longitude             [Eq5]
    drive_i = (theta_i/90)*ln(speed_i)                                 [Eq6]
    delta_ij = distance_ij/sum_{u in S_j}(distance_uj) + drive_i        [Eq7 interpretation]
    RSU_j = sum_i(delta_ij*client_parameters_i)/J_j                    [Eq4]
    xi_j = (J_j/K)*ln(P_RSU_j/P_cloud)                                [Eq8]
    next_global = sum_j(xi_j*RSU_j)/M_active                           [D01 completion]

S_j contains eligible uploading clients assigned to RSUj, J_j counts those
clients, K remains configured network capacity, and M_active counts uploading
RSUs. Empty RSUs are omitted; zero total participation fails clearly. Invalid
context or nonfinite model updates fail the configuration rather than become
dropouts or alternate weighting rules.

All trainable parameters, including BatchNorm scale/bias, receive the signed
rules. Division by J_j, distance-proportional weights and the signed power log
are retained. No hidden sample-count weights, absolute values, clipping or
sum-of-context-weight normalization is applied to parameters.

The cloud mean and its interpretation of Eq9 are selected additions: the paper
does not provide their explicit computation. The aggregate is loaded directly;
aggregate-minus-current is only an update diagnostic, avoiding an unnecessary
float32 subtract/add cancellation.

## Canonical backbones and nonparameter state

All four canonical classes are copied unchanged. MLP/CNN/GRU come from inspected
canonical references; LightweightBERT comes from the centralized canonical
module. All project to128-D. BERT retains the four-layer,256-hidden,four-head,
FF1024 continuous16-frame benchmark architecture. This does not add the original
CAN-tokenization/MLM pipeline.

All four classes contain BatchNorm. Signed aggregation of running variances
would produce invalid state, so D06 treats the paper's parameter vector as
trainable parameters and defines nonparameter state separately. Buffers use
canonical positive training-window-count weighting at both tiers. Integer
counters are cast to their reference dtype after EACH tier, matching canonical
load behavior. Parameter and buffer keys are verified disjoint and exhaustive.
This is an explicit reconstruction extension; it is not a printed author rule
or a guarantee of overall numerical stability.

## Context, data and native inference

Five RSUs are fixed for both K10/K100, with2/20 assigned clients per RSU. The
authoritative synthetic context uses seed4242, fixed power indices, positive
speeds and finite coordinates. It is static acquisition context, independent
of IDS features/labels/test outcomes, rather than measured traffic trajectories.

Both archived JSON byte payloads are embedded in the standalone script. Runtime
decodes and checks SHA256, then writes the original bytes without reserialization.
No extra Kaggle attachment or host-specific source path is needed.

| Fleet | Context SHA-256 |
| --- | --- |
| K10 | 291ba08c2ffcdfb091815a673003ed4e8c67ba8560d66b905d2b051ee018b2bf |
| K100 | 1f62bfc7e8b7fc6fb1b570cd4e5714928c28241b6957ed1a11c8c15c1a5c840c |

For each K the same context is used across both datasets, all backbones, all
three splits and every round. Coefficient denominators reflect the eligible
clients in the actual partition, without redistributing data/context.

Canonical CSV schemas, label handling, training-only Trust max-ID preprocessing,
temporal order and window slicing remain unchanged. W16; CIC train stride4,
Trust train stride2; test stride1. The printed Train Windows value is the sum
of local window counts before canonical minibatch-tail handling, not a full
dataset assigned separately to every client.

Native inference evaluates one common global model after the cloud update,
once per round. It uses the canonical full metric schema and common-model
evaluation batch multiplier2. No averaging across client predictions is used.

## Kaggle workflow, reporting and checkpoints

The notebook has exactly five code cells:

1. Recursive /kaggle/input/ CSV/partition audit, using the inspected shared
   template with method/paper identifiers substituted.
2. Exact writefile header for /kaggle/working/export_reports.py, with the shared
   final-only exporter and TFL-CNN identifier.
3. Exact writefile header for /kaggle/working/tfl_cnn.py, containing the complete
   standalone simulator and embedded contexts.
4. Canonical indexed STARTING TRIAL banners, multiline unbuffered CLI calls,
   16 configurable entries, all3default modes, suite-end exporter/listing.
5. Canonical simple final checkpoint inspection: presence/loading, nonempty
   tensor state, final round and macro-F1. No deeper method suite is added.

The literal universal resolver, its local/Kaggle fallback order and wildcard
partition fallback are retained. No Kaggle username or account-specific mount
is hardcoded. Generated scripts/results follow /kaggle/working/ paths.

Every round preserves round_{r:02d}.pt with all required keys: round, method,
model_name, dataset, mode, num_clients, model_state_dict, eval_metrics and
class_names. The model state is the actual complete global state, cloned toCPU.
Additional method_config/context hash metadata documents the reconstruction.
Native inference can be restored from this global checkpoint alone; no private
client bundle is required. No automatic resume is implemented.

Each configuration also saves method_config.json, the exact context_manifest.json
and aggregation_diagnostics.json. These sidecars carry method-specific evidence
without changing shared metric schemas or fifth-cell behavior. The JSON summary
is written after all requested splits finish, following the shared workflow;
interrupted runs still retain their completed round checkpoints.

Console templates, full metric dictionary tracking, CPU checkpoint semantics,
seven report metrics, three workbook sheets and Segoe UI were independently
compared with the inspected references. All final summaries/exported results
refer to the final configured round, CIC10 or Trust30 in the default runner.

## Verification performed

Environment: PyTorch2.12.1+cpu, CUDA unavailable. All tests used local CPU and
synthetic data. Check counts are validation records with overlapping scope,
not counts of independent experiments or statistical evidence of correctness.

| Evidence set | Passing records | Scope |
| --- | --- | --- |
| Root validation | 46 | Structure/compilation, path resolution, genuine all-backbone fixture training/reload, standalone CLI and simple audit |
| Independent shared review | 29 | Exact shared sources/templates, output formatting, runner coverage and actual exporter |
| Independent method review | 60 | Hand-derived equations, state/buffer policy, closed-form SGD step, failures and routing/inference probes |
| Independent context/source review | 77 | Exact archived bytes, coefficient arithmetic, participation, domains and input failures |

Root evidence includes:

- Exactly five code cells, required headers/newlines, ASCII-only source and zero
  prohibited tracking tokens. All cells compiled with py_compile after stripping
  only writefile headers or applying the actual IPython transformer to magics.
- Existing real local CSV/partition path presence for both datasets, without
  loading/training on those real datasets. Synthetic nested Kaggle discovery
  found4CSV files and12maps across both datasets/fleet sizes.
- Actual two-round K10 training for every exact backbone on both schemas, using
  the selected two-tier parameter/buffer rules. Complete global-state reloads
  reproduced loss, accuracy, macro-F1, MCC and confusion matrices.
- Actual training with empty/one-window clients and an empty RSU. The entirely
  ineligible CLI case returned an error without a success summary. Wildcard
  partition fallback succeeded through the actual CLI entrypoint.
- Four fresh BERT processes: both datasets at K10 andK100, each completing all
  three modes with T2. Final JSON entries matched round2 checkpoints, while all
  round1 files and exact context bytes remained available for inspection.
- Actual fifth-cell execution against four synthetic inspection objects. Their
  T10/T30 labels test inspection behavior; the learning fixtures themselves ran
  T2 and are not presented as completed default-round experiments.
- Original inspected reference/model hashes and frozen plan/context hashes
  remained unchanged.

The independent exporter fixture executed the actual embedded script's discovery
and dispatch, produced three Segoe UI worksheets and included BERT's seven
metrics. An earlier-round F1=0.99 and final F1=0.24 were synthetic sentinels;
only0.24 populated the final summary. These are not learning results.

Method review explicitly distinguishes its mocked routing updates from genuine
training: it checked frozen broadcasts and round2 state with deterministic local
updates, while a separate small classifier step checked closed-form SGD/CE.
The root's all-backbone runs provide the actual learning-path checks.

Fixture split maps are deterministic contiguous-block/ownership-rotation probes
with canonical filenames, not statistically sampled Dirichlet data. Production
continues to read the user's precomputed maps unchanged. Repeated per-client/
input-file assertions are not reported as additional distinct methodology checks.

Evidence directory:
[scratch/tfl_cnn_implementation](C:/Users/vanqu/Hoc_tap/DACN/scratch/tfl_cnn_implementation).
Key records: validation_results.json; functional_fixture.log; CLI_ciciov_k10.log;
CLI_trustiov_k10.log; CLI_ciciov_k100.log; CLI_trustiov_k100.log;
shared_review/results.json; method_review/implementation_results.json; and
fixture_review/context_source_review.json. Reproducible scripts and fixture
inputs are retained. Generated synthetic .pt weights are removed after checks;
fixture_cleanup.json records exactly which files were removed and their hashes.
The production notebook continues to preserve every round checkpoint.

## Limits and next action

No real-data learning, live Kaggle filesystem/GPU run, K100 GPU memory test,
default T10/T30 benchmark, full48-configuration experiment, convergence result
or runtime estimate was performed. CPU fixtures verify the selected mechanics;
they do not establish the source paper's omitted cloud rule or guarantee GPU
runtime behavior, useful scores, stability or completion within a Kaggle quota.

Use this updated notebook on Kaggle, attach the benchmark data, enable GPU and
execute cells0-2 before the selected runner groups. The16entries are comment-
editable; retain the three-split coverage for every reported benchmark group.
After actual runs, inspect final checkpoints and reports. Local edits do not
update an existing Kaggle copy automatically. No next FL method is selected.
