# FedCD with the reconstructed DAGSNet classifier

Historical standard-variant v1 report. Superseded by
`FedCD_DAGSNet_compact_implementation.md` after the user's resource-priority
instruction. The v1 configuration is archived at
`scratch/fedcd_dagsnet_compact/DAGSNet_v1_configuration.json`.

Date: 2026-11-11 (Asia/Saigon).

## Authorized scope and outcome

The user authorized DAGSNet integration into FedCD and required the three
baseline models, LightweightBERT and EXLSTM to remain unaffected. When asked
which reconstruction policy to prioritize, the user selected standard named
CNN variants with a documented input adapter, accepting higher GPU cost.

The user also explicitly selected batch64 for DAGSNet after reviewing the
activation-memory concern; all five previous classifiers retain batch512.
This classifier-specific setting is an authorized comparability qualification.

The new classifier is additive. The original five definitions, FedCD numerical
calculations, preprocessing, local/server optimizer settings, metric functions,
default experiment specifications and prior JSON/checkpoint names are retained.
The runner makes all twenty previous groups available as comments and enables
four DAGSNet groups, each covering all three canonical Dirichlet splits.
No other FL method notebook was edited.

Deliverables:

- `federated_train_src/Src/FedCD.ipynb`: complete embedded standalone simulator
  and exporter, six selectable classifiers and the canonical five-cell workflow.
- `federated_train_src/models/dagsnet.py`: reusable pure-PyTorch classifier.
- `reports/audits/DAGSNet_selected_configuration.json`: frozen reconstruction
  choices, mirrored by the embedded `DAGSNET_CONFIG` constant.
- `scratch/fedcd_dagsnet_integration/`: original notebook snapshot, validation
  scripts, native fixture logs, reporting fixtures and independent reviews.

## Scientific target and reconstruction boundary

Primary classifier reference: Khan et al., "A secure and efficient deep
learning-based intrusion detection framework for the internet of vehicles",
Scientific Reports 15, 12236 (2025), DOI `10.1038/s41598-025-94445-9`.
Relevant evidence is pp12-15, Eqs. (38)-(50), Figure 3, and Table 1 on p16.
The preceding review is `reports/audits/DAGSNet_classifier_paper_review.md`.

The paper specifies DenseNet, GoogLeNet, AlexNet and SqueezeNet feature branches,
feature concatenation and a final fully connected classifier. The specification
is silent on this detail: concrete variants and complete branch dimensions,
traffic-to-feature-map construction, fusion width, dropout placement/rate,
initialization and compression configuration. Those missing details are resolved
below as explicit reconstruction choices. This is not recovered author code or
a verified exact reproduction of the unknown original executable architecture.

The integration covers DAGSNet as a classifier. The full EDL-CMSO pipeline,
including ViT/GAT/wavelet extraction, CMSO selection and cryptography, is outside
the selected classifier scope. The existing benchmark preprocessing is retained.
The classifier paper's standalone optimizer/epoch recipe does not replace
FedCD's existing local CE and server consolidated-distillation objectives.

The feature branch geometries were checked against official TorchVision source:

- <https://docs.pytorch.org/vision/stable/_modules/torchvision/models/densenet.html>
- <https://docs.pytorch.org/vision/stable/_modules/torchvision/models/googlenet.html>
- <https://docs.pytorch.org/vision/stable/_modules/torchvision/models/alexnet.html>
- <https://docs.pytorch.org/vision/stable/_modules/torchvision/models/squeezenet.html>

TorchVision-derived code retains its BSD copyright, conditions and disclaimer
in both the reusable module and embedded notebook. No torchvision dependency,
ImageNet weight download or external classifier file is needed to run Kaggle.

## Frozen classifier configuration

| Detail | Selected configuration and qualification |
| --- | --- |
| DenseNet | DenseNet121 features, growth32, blocks6/12/24/16, stem64, bottleneck factor4, transition compression0.5. A named standard variant selected for reconstruction. |
| GoogLeNet | Nine Inception modules with standard v1 widths and stem. The nominal5x5 path uses an actual5x5 kernel/padding2, as required by DAGSNet Eq. (40). TorchVision's documented historical3x3 substitution is not copied. No auxiliary heads. |
| AlexNet | TorchVision-style One-weird-trick feature stack, including its original convolution/pooling geometry. It is not claimed to be the exact2012 grouped variant. |
| SqueezeNet | SqueezeNet1.1 feature stack and its eight Fire modules; original image classifier omitted. |
| Numeric input adapter | `(B,16,F)` -> unsqueeze channel -> bilinear interpolation64x64 with align_corners=False/antialias=False -> repeat3channels. This is a deterministic internal representation adapter, not a fitted transform or new external preprocessing. |
| Numeric scale | Values are unchanged in scale. No ImageNet normalization, Z-score transform or new feature selection is introduced. Interpolation does change the internal spatial representation. |
| Feature readout | Global-average-pool each final branch map to1x1, flatten and concatenate in Dense/Google/Alex/Squeeze order:1024+1024+256+512=2816. Pooling is an explicit reconstruction choice. |
| Benchmark adapter | Dropout0.5 followed by Linear2816-to128 without an activation. Rate, placement and latent128 projection are declared reconstruction/benchmark choices. |
| Output | Trainable Linear128-to-class logits. Existing CE/KL functions consume logits; probability activation is separate. |
| Initialization | No pretrained weights. Branch-specific standard initializations and PyTorch Linear defaults are recorded exactly in the configuration JSON. |
| Other claimed mechanisms | No additional unspecified attention, pruning or quantization algorithm is invented. |

At64x64, final maps are Dense1024x2x2, Google1024x2x2, Alex256x1x1 and
Squeeze512x3x3. Parameter counts are16,488,230 for CIC's six classes and
16,487,972 for Trust's four classes. CIC FP32 parameters alone occupy62.90MiB;
100 copies require about6.14GiB, excluding buffers, gradients and activations.
These counts describe this frozen reconstruction, not an author-reported model.

## FedCD integration and preservation

`forward_features(x)` returns exactly two vector tensors:

```text
early = concatenate(pooled branch features)       # (B,2816)
late  = Linear128(Dropout0.5(early))              # (B,128)
```

`forward(x)` returns `(head(late), late)` and `extract_features(x)` returns
the late vector. The added factory branch constructs the existing fusion/GMM
with dim_l2816, dim_m128, fused_dim128 and J3. It does not pass four spatial maps
into a method that expects two pooled vectors.

FedCD's weighted model averaging, shared fusion/GMM, mixture-moment term,
logit distillation, Adam settings and clipping retain their prior executable
calculations. The server's separate teacher and student forward/feature calls
remain separate, preserving its existing dropout and BN behavior.

Only DAGSNet receives an execution-storage policy: clear unused local gradients
after the local optimizer finishes, keep every teacher's full FP32 model on CPU,
and move one teacher to the training device for its proxy forwards before
offloading it again. All selected teachers still participate. No teacher sampling,
precision reduction, altered averaging or changed objective is introduced.
The earlier five classifiers do not enter these guarded branches.

The fifth cell receives only canonical basic state/final-round/metric assertions
and four DAGSNet sample paths. All eight previous sample paths remain. Detailed
architecture and reload tests remain outside the notebook.

New DAGSNet checkpoints add a method tag and classifier configuration, with a
matching `classifier_config.json` sidecar and summary metadata. Existing
classifier checkpoint/summary dictionaries retain their exact previous keys.
New-class cache reuse requires the same architecture configuration and requested
final round. The inherited cache policy for earlier classifiers is unchanged.

## Validation and three review passes

Primary evidence: `scratch/fedcd_dagsnet_integration/validation.json`.
Independent evidence: `classifier_validation.json`,
`independent_interface_review.json` and the final independent review in that
directory. Evidence clearly identifies synthetic CPU execution.

Forty-four primary checks passed. Two additional fresh native CLI probes for
the approved batch64 setting passed on CIC and Trust; their two-round model,
GMM and metric values match the earlier tiny-fixture runs. The fixtures' actual
batches fit below64, so this is not a full-batch memory measurement. The final
runner-only update is verified in `runner_batch64_followup_review.json`:
reversing only that authorized override restores the independently reviewed
notebook hash exactly. No simulator calculation changed after that review.

The first reporting-harness run assumed explicit micro scores in JSON and the
diagnostic headings of a different canonical exporter. The unchanged FedCD
exporter uses accuracy-derived micro scores and its existing diagnostic titles.
Those harness expectations were corrected and all reporting checks were rerun
against saved fixture results, without repeating or changing native training.

1. **Architecture and methodology.** Independent paper/source review verified
   four feature branches, actual1x1/3x3/5x5 Inception paths, pooling/concatenation,
   two-vector FedCD interface and frozen configuration. Batch2 rawCAN0..255
   and unit-range Trust probes verified every parameter/input gradient is
   present and finite, all branch shapes, strict state restoration and import
   RNG neutrality. Constant inputs retain their value through the adapter.
   Remaining paper ambiguities are reconstruction qualifications, not verified
   original-author details.
2. **Native execution and regression.** Twelve standalone T2 DAGSNet CPU
   configurations cover both schemas, both fleets and all three split names,
   with all100clients eligible at K100. Explicit training-only proxy indices
   ensure real distillation occurs. Checks require finite states/metrics,
   positive distillation loss, changed GMM weights and exact final evaluation
   after strict reload of both classifier and GMM states. Thirty paired legacy
   configurations at K10 compare60original/new round checkpoints, including
   every model/GMM tensor and metric except elapsed time. Additional native
   comparisons check that the DAGSNet storage policy preserves weights and
   metrics. Whole-simulator AST comparison independently removes only the
   additive classifier/guards and recovers the complete original executable AST.
3. **Workflow and reporting.** All five cells are compiled using IPython
   transformation for magics/shell syntax, with only writefile headers removed
   from script cells. Source is ASCII and contains no peak-selection token.
   Metadata/outputs, old runner entries and original exporter source are
   preserved except the stated new-class additions. The command loop changes
   only its batch argument to an entry-specific lookup: all old commands still
   expand to512, and the four DAGSNet commands expand to64. Nested Kaggle
   fixtures resolve both datasets/fleets. Both workbooks are reopened and
   checked against72configuration records:36final rows,72T2trajectory rows
   and36diagnostic sections per dataset. All six classifier names, agreed
   metrics, per-class values and matrices are verified. Previous-model summary
   values and formatting match the old exporter on identical records.

Of the72reporting records,42come from native synthetic training and30legacy
K100records are reporting-only fixtures derived from K10records. The latter
are not native K100 benchmark results. Partitions are deterministic nonempty
blocks exercising the three configured names, not freshly sampled Dirichlet
distributions. Training/proxy rows and generated test features are separate;
Trust transforms use training reference statistics only.

## Inherited limitations and execution boundary

Preserving the user's FedCD source retains its earlier fidelity qualifications:
pooled sigmoid fusion instead of the paper's spatial softmax description,
expected-mixture-mean similarity, shared GMM and covariance clamp. See
`reports/audits/FedCD_EXLSTM_implementation.md`. The old module header's exact-
fidelity claim is historical and is not independently certified by this task.

The existing local_epochs handling, singleton-batch skip, final-only JSON write,
old-class cache behavior and legacy local resolver paths are not silently fixed.
Both dataset/fleet nested Kaggle layouts are tested; absent expected local
datasets are reported in `live_paths.json`, without inferring missing Kaggle data.

Synthetic finiteness and regression checks are not real-data convergence,
detection-quality or GPU-performance results. Local software equivalence does
not guarantee identical numbers across different GPUs/library versions.
Batch64 activation memory and full-data runtime on Kaggle remain unmeasured.
The batch decision was supported by a partial analytical estimate, not a GPU
measurement: retained BatchNorm-related activations in DenseNet and GoogLeNet
across the two student graphs alone were estimated at10.36GiB for batch512
and1.295GiB for batch64, excluding many other allocations. See
`scratch/fedcd_dagsnet_integration/memory_estimate.json`. The user explicitly
approved the new-class-only64setting. Additional native CPU CLI probes verify
that approved setting on both schemas; their tiny effective batches do not
establish GPU capacity at64.
CPU teacher storage reduces device weight residency, but still needs host RAM
for the fleet. User-selected higher-cost standard variants remain explicit.

## Kaggle execution

Run the existing input audit and both writefile cells, then the selected runner
and final checkpoint audit. The default selection is DAGSNet only: CIC T10 and
Trust T30 at K10/K100, each with all three splits. Existing twenty entries remain
available for manual uncommenting. New artifacts use the distinct `dagsnet`
JSON prefix and `checkpoints/DAGSNet` directory.

The dataset Excel workbooks include all six classifiers whenever corresponding
JSON is present, including complete final summary, trajectory and diagnostics.
Review actual final-round JSON/checkpoint/Excel artifacts before marking a
Kaggle benchmark complete. No real-data or live Kaggle/GPU benchmark ran here.
