# DAGSNet classifier: paper review and source availability

Date: 2026-11-10 (Asia/Saigon).

## Scope and conclusion

The user selected the paper "A secure and efficient deep learning-based intrusion
detection framework for the internet of vehicles" as the next classifier
reference. This task covers understanding its classifier and checking source-code
availability. No notebook, classifier implementation or FL algorithm was changed.
The preceding FedMRL integration is delivered; the user's transition does not
independently establish completion of a real-data benchmark.

The proposed classifier is DAGSNet, a hybrid CNN feature-fusion network. Its
structural idea is clear: DenseNet, GoogLeNet, AlexNet and SqueezeNet provide
features that are concatenated for a fully connected prediction layer. The paper
does not uniquely specify an executable architecture. No verifiable author
implementation was located during this review.

## Primary evidence

- Local paper: `Paper/2025_Khan_DAGSNet_IoV_IDS.pdf`, 27 pages.
- Hasim Khan et al., Scientific Reports 15, 12236 (2025),
  DOI: `10.1038/s41598-025-94445-9`.
- Official publisher page:
  <https://www.nature.com/articles/s41598-025-94445-9>.
- Relevant paper locations: proposed methodology, pp4-5; preprocessing,
  pp8-9; feature extraction, pp9-10, Eqs. (19)-(28); CMSO, pp10-12;
  DAGSNet, pp11-15, Eqs. (38)-(50), Figure 3; training settings, p16,
  Table 1; data availability, p26.

Text was extracted across all pages. The architecture diagram, classifier
equations and training table were also inspected as rendered pages, rather
than relying on extracted text alone. Source-search evidence and limits are
saved in `scratch/dagsnet_classifier_review/source_availability.json`.

## How the classifier works

Figure 3 depicts four branches whose outputs are flattened and sent to a fusion
layer, followed by a fully connected layer and output. Equations (38)-(47)
describe the feature operations:

| Component | Specified operation and role |
| --- | --- |
| DenseNet | Each layer receives concatenated preceding feature maps; dense connections support feature reuse and gradient flow. |
| GoogLeNet (paper spelling: GoogleNet) | Inception branches combine 1x1, 3x3 and 5x5 convolutions and pooling for multi-scale features. |
| AlexNet | Convolutions with ReLU and max pooling produce hierarchical features. |
| SqueezeNet | Fire modules use a 1x1 squeeze followed by parallel 1x1/3x3 expand operations and concatenation. |

The explicit fusion equation is:

```text
F_combined = concat(F_DenseNet, F_GoogLeNet, F_AlexNet, F_SqueezeNet)
y = activation(W * F_combined + b)
```

This is feature fusion followed by learned classification. The paper does not
describe final inference as averaging four independently predicted class
probabilities. Equations (49)-(50) discuss both binary and multiclass outputs;
Table 1 specifies Softmax output and categorical cross-entropy for training.

The diagram suggests branch structures but does not provide the dimensions
needed for a complete model definition. It also includes classification-like
operations inside some branch illustrations, whereas the accompanying equations
refer to concatenating feature maps. Exact extraction taps are therefore
unresolved.

## Classifier versus the complete framework

The complete proposed framework is EDL-CMSO, which contains more than DAGSNet.
The main method description outlines:

1. Traffic collection and security/privacy mechanisms including AES-256,
   homomorphic encryption and secure multi-party computation.
2. Median imputation and Z-score normalization.
3. DWT coefficients, patch embedding/ViT representations and GAT representations.
   Equation (28) concatenates the wavelet, ViT and GAT outputs.
4. CMSO, a hybrid of Crayfish Optimization and Mother Optimization, for feature
   subset selection.
5. DAGSNet for detection/classification.

The pipeline prose is not fully consistent about ordering, but pp9-10 define
the extraction chain and the combined representation explicitly. The neural
classifier, feature-selection algorithm, upstream feature extractors and
cryptographic mechanisms must be distinguished when defining a future
benchmark scope. Implementing the four-branch classifier alone would not
reproduce the complete EDL-CMSO framework.

## Training details reported

Table 1, p16, reports batch size64, learning rate0.001 with adaptive decay,
100epochs, categorical cross-entropy, ReLU hidden activations and Softmax output.
The DAGSNet description on p11 mentions batch normalization, dropout, Adam and
attention. Model pruning and quantization are discussed on p14.

There is a material ambiguity: p11 names Adam for optimization, while Table 1
lists CMSO in its optimizer row. Elsewhere CMSO is described as feature subset
selection. The paper does not clearly reconcile these roles or specify the
learning-rate decay rule. These are source descriptions, not settings newly
selected for the DACN benchmark.

## Details needed before a faithful reconstruction

The specification is silent on this detail: the exact transformation from a
traffic feature vector or CMSO-selected representation into each CNN's input
feature map, including shape, channels and any resizing or reshaping.

Further missing or inconsistent information includes:

- Exact network variants, layer counts, channel/filter widths, strides/padding,
  DenseNet growth rate and transition compression. Figure 3 provides schematic
  blocks, but not a complete layer configuration.
- Whether original pretrained weights or training from initialization are used.
- The exact branch output tensors, flattening dimensions, fusion width and
  fully connected layer sizes.
- Placement/rates of dropout, complete batch-normalization placement and the
  claimed DAGSNet attention mechanism.
- Pruning schedule, pruning fraction, quantization bit width and whether those
  operations were applied in the reported experiment.
- For full-framework reconstruction: wavelet family/level, ViT dimensions,
  patch layout, GAT topology/neighborhoods and the feature-selection encoding,
  objective and search settings.

Standard torchvision models or a new 1D CNN adaptation could instantiate the
general idea, but neither choice is uniquely established by this paper. Such
choices would need to be documented as reconstruction decisions. No such
architecture or processing decision was made in this review. In particular,
the existing numeric window16/latent128 benchmark pipeline was not changed.

The presence of a SqueezeNet branch and prose about pruning does not establish
a concrete lightweight model budget. An exact parameter count, FLOPs or runtime
comparison with the project's classifiers cannot be derived from this
incomplete architecture description.

## Source-code availability

The local PDF and inspected publisher page contain no GitHub implementation
link, separate Code availability section or Supplementary Information section.
The availability statement on p26 offers data on reasonable request to the
corresponding author; it does not promise source code. The links on p14 are
datasets: CAN-intrusion, Kaggle CICIDS2017 and Kaggle CICIoV2024.

Targeted indexed searches using DAGSNet, EDL-CMSO, the exact title, DOI and
GitHub did not identify a verifiable author repository. Direct GitHub search/API
access was unavailable through the available tools, so the investigation is
not exhaustive. The supported conclusion is that no author implementation
was located, rather than that no implementation exists.

## Handoff

The classifier's conceptual operation and available training settings are now
recorded. No implementation or FL integration has been selected in this phase.
Before implementation, resolve the architecture/input gaps using author material
if obtainable, or explicitly define a reproducible reconstruction with the user.
Keep that scope distinct from reproducing the entire EDL-CMSO pipeline.

## FL integration feasibility follow-up (2026-11-11)

The user asked about integration difficulty; no implementation was requested.
DAGSNet is technically compatible in principle with local gradient training,
parameter aggregation and feature/prototype interfaces. An operational model
would need the established raw-logit, latent128 and method-specific head/feature
contracts. Its input adapter and any fusion-to128 projection would be explicit
benchmark adaptations, not specifications recovered from the paper.

Input compatibility is a concrete concern. The official torchvision AlexNet
documentation lists a minimum spatial size of 63x63 for its standard variant;
the benchmark's 16x8 and 16x7 numeric windows cannot be fed directly into that
stock image architecture. The paper leaves the required mapping unresolved.
Source: <https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.alexnet.html>.
This is an illustrative stock implementation constraint, not evidence that the
authors selected that precise variant.

Canonical CrossEntropyLoss consumes raw logits; an output Softmax belongs in
probability inference rather than before that loss.
Source: <https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>.
FL losses, optimizers, normalization/frozen-head wrappers and preprocessing must
remain those selected for each method, rather than automatically adopting the
classifier paper's separate full-training recipe.

If full-framework CMSO or structural pruning were included, independent client
choices could change input feature order or parameter dimensions and would need
a compatible sharing policy. Four CNN branches may increase memory/compute,
particularly for private-client evaluation at K=100; exact cost and speed
relative to existing classifiers remain unmeasured. No compatibility test or
training experiment was run in this follow-up. A reproducible reconstruction
must be defined before claiming exact-paper implementation or integrating it
with a selected FL method.
