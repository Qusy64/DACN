# Compact DAGSNet reconstruction with FedCD

Date: 2026-11-11. This revision supersedes the standard-variant reconstruction.

The user's latest instruction prioritizes computational resources wherever the
paper omits details, while retaining every stated classifier operation. This
supersedes the earlier choice of full standard CNN variants. The five previous
classifiers and FedCD's numerical training/evaluation procedures are preserved.

## Paper requirements and explicit assumptions

Reference: Khan et al., Scientific Reports15:12236, DOI10.1038/s41598-025-94445-9.

| Paper requirement | Reconstruction |
| --- | --- |
| Dense feature concatenation, Eqs38-39 | Three blocks with two dense layers each, growth8 and stem16. Counts and widths are assumptions. |
| Parallel1x1/3x3/5x5/pooling and stacked Inception modules, Eqs40-41 | Three compact modules with actual5x5 kernels. Widths and module count are assumptions. |
| ReLU convolution and max pooling, Eqs42-44 | Five convolutions, channels16/24/32/32/32. Kernel3 and pooling placement are assumptions. |
| Squeeze1x1 plus expand1x1/3x3, Eqs45-46 and Fig3 | Eight compact Fire modules, final feature projection32 and global pooling. Widths/taps are assumptions. |
| Four-branch concatenation and FC prediction, Eqs47-50 | Flatten and concatenate864features, Linear128/ReLU/dropout0.2, class logits. Softmax is available through predict_proba and included mathematically in CE. |
| BN, dropout and attention, p11 | BN in Dense/Inception paths, projection dropout and per-branch squeeze-excitation attention. Attention form/location and dropout rate are assumptions. |
| Pruning, p14 | Remove the lowest-magnitude10percent of effective Conv/Linear weights per layer, recomputing masks each forward. Fraction/schedule are assumptions; tensor shapes remain compatible across clients. |
| Lower-bit weight quantization, p14 | Symmetric per-output INT8 weight grids, straight-through training and an actual packed INT8 artifact. Bit width/scheme are assumptions. |

The specification is silent on these detailed choices. They are reconstruction
decisions, not claimed author settings. Original author code remains unavailable.

Numeric16-frame inputs become a single-channel map without resizing, replication
or scaling. Feature order, window strides, labels and test integrity are unchanged.
The full EDL-CMSO extraction/selection/cryptographic pipeline remains outside this
classifier task. FedCD retains its Adam/losses and the benchmark E1/T10-or30
protocol; the paper's standalone100epochs are not imposed on the FL benchmark.
Batch64 remains the approved DAGSNet setting; previous classifiers retain512.

## Resource use and compression limits

Measured classifier parameters:187,286(CIC) and187,028(Trust), approximately98.9%
below the earlier16.49M reconstruction. The earlier count was not paper-reported.
For CIC, serialized FP32 classifier state is858,157bytes; packed state is313,173.
Weight masters, activations, BN and biases remain FP32 during training. Masked
pruning and quantize/dequantize use dense FP32 kernels: no INT8 GPU speedup or
sparse-kernel FLOP reduction is claimed. Resource savings primarily come from
smaller branches/native inputs; packed export reduces stored weight precision.

## Validation and use

Evidence: `scratch/fedcd_dagsnet_compact/validation.json` and
`classifier_checks.json`. Forty-four distinct checks passed, covering twelve
native T2 CPU configurations, strict FP32 and packed-weight prediction reloads,
K100participation,60identical previous-model/GMM checkpoint pairs and complete
Excel coverage. Full batch64 CPU gradients are finite for both input schemas.
An independent pruning/straight-through gradient oracle passed. No real-data or
Kaggle/GPU benchmark was run; no hardware runtime improvement is asserted.

The three review passes check paper-operation coverage, native/regression
behavior and reporting/version separation. The72current reporting fixtures
include30legacy K100reporting-only records, not training runs. Earlier DAGSNet
JSON remains visible as `DAGSNet-previous`, separate from the compact version.

The notebook embeds the complete new classifier. Its new artifacts are under
`federated_results/{dataset}/k{K}/dagsnet_compact_v2/`, preserving earlier output
paths. The final-round `classifier_int8_round_T.pt` stores packed weights; normal
`round_T.pt` keeps the canonical floating-point state for exact FL restoration.
The fifth cell remains a simple checkpoint inspection.

Earlier source/configuration are archived in `scratch/fedcd_dagsnet_compact/`.
A Kaggle session already started with the previous notebook continues using that
uploaded revision. Upload the revised notebook for compact-v2 experiments.

## Behavior-preserving cache follow-up

A later reported slowdown prompted a cache for weight-derived pruning/quantized
values while parameters remain unchanged. It invalidates on parameter updates,
state loading, device/dtype changes and model copying. Architecture, compression
rules, FedCD calculations and all other classifier source remain unchanged.
Evidence: `scratch/fedcd_dagsnet_cache/validation.json`. Exact evaluation outputs,
training gradients/Adam updates, packed reload and native model/GMM checkpoints
matched the uncached implementation. GPU runtime was not measured. The user
subsequently clarified that methodological correctness takes priority over speed;
no further performance changes were made.
