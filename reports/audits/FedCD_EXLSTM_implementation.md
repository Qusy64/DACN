# FedCD with the reconstructed EX-LSTM backbone

Date: 2026-11-04 (Asia/Saigon).

On 2026-11-05, the user restored their FedCD notebook and requested an
additive EXLSTM integration. The current notebook starts from their restored
version and adds EXLSTM to the simulator, CLI, runner, exporter and checkpoint
samples. The runner has 20 active groups, including four EXLSTM groups for
manual selection in Kaggle. All 12 EXLSTM configurations passed synthetic
one-round CPU runs. Checkpoint reloads and both Excel exports passed.
See `scratch/fedcd_exlstm_integration/additive_integration/validation.json`.

The 2026-11-05 recheck confirmed that the paper's recurrent equations use tanh
while Table 2 lists ReLU. The implementation follows Table 2 and applies the
documented choices for the cell update, directional widths and attention
pooling. Independent NumPy forward parity and finite-gradient checks passed for
both benchmark input schemas. Eight paired one-round CPU runs compared the
current notebook with the user-restored notebook for all four legacy classifiers
on both synthetic dataset schemas. Model and GMM checkpoint tensors and final
metrics matched apart from elapsed time. Workbook cells also matched apart from
duration. Both versions generated LightweightBERT checkpoints and JSON results
but excluded that classifier from the workbook. No notebook or model code was
changed during the recheck. Real-data Kaggle/GPU verification remains pending.
See `scratch/fedcd_exlstm_integration/additive_integration/recheck/results.json`.

The sections below describe the 2026-11-04 revision.

## Outcome and authorized scope

The user explicitly selected FedCD as the first FL method to integrate with
EX-LSTM, then selected **EX-LSTM backbone only**, excluding the VAE. Updated
`federated_train_src/Src/FedCD.ipynb` and added the reusable classifier source
`federated_train_src/models/ex_lstm.py`. Other method notebooks were left
unchanged. No VAE, MLM or auxiliary classifier pretraining was introduced.

The result is a runnable, explicitly qualified reconstruction of the recurrent
attention backbone in the SIoV-IDS paper, integrated with the existing FedCD
simulator. It is not claimed to recover the missing SIoV-IDS author code or
reproduce the full VAE + EX-LSTM detector. The inherited FedCD fusion/GMM/loss
calculations are preserved; this task does not certify those calculations as
an exact reproduction of every FedCD paper equation.

The notebook retains five code cells and embeds all required EX-LSTM code.
Uploading the notebook does not require uploading the separate Python module.
Its default runner contains four EXLSTM dataset/fleet groups, each with three
Dirichlet splits: twelve configurations. MLP/CNN/GRU/BERT remain available
through the CLI but are not enabled in this classifier's default runner.

## Sources and reconstruction decisions

Classifier evidence: `Paper/2026_Laghari_SIoV_IDS_CICIoV2024.pdf`, Sections
3.1.2-3.1.3, Eqs. (6)-(21), Section 4.1 and Table 2. Relevant complete pages
were visually reviewed in the preceding paper audit. The ambiguity inventory
remains in `reports/audits/SIoV_IDS_EX_LSTM_classifier_review.md`.

FL evidence: existing FedCD notebook and
`Paper/Cac_Pp_lienquan/4. FedCD.pdf`, Algorithm 1 and Eqs. (1)-(12). PDF pages
4-5 were rendered, with page 4 visually inspected for the fusion/distribution
formulas. The AAAI publisher record also identifies the paper at
https://ojs.aaai.org/index.php/AAAI/article/view/39494.
No verified downloaded FedCD author implementation was available in this task.

The following choices were fixed before benchmark results. They are recorded
in `reports/audits/EXLSTM_selected_configuration.json` (also archived in the
task scratch directory), embedded
in the simulator, and exported as `classifier_config.json` beside checkpoints.

| ID | Selected rule | Evidence or qualification |
| --- | --- | --- |
| C01 | EX-LSTM-only backbone, no VAE | Explicit user selection in this task |
| C02 | Two bidirectional layers, 64 then 32 hidden units per direction; concatenated directions | Paper describes bidirectionality and lists 64/32, but wrappers/merge/width semantics are unspecified; per-direction interpretation is a reconstruction choice |
| C03 | Sigmoid input/forget/output gates; ReLU candidate and cell-output activation | Gives priority to Section 4.1/Table 2's ReLU over conflicting tanh equations |
| C04 | Additive cell update: c = forget*c_prev + input*ReLU(candidate) | Explicit interpretation of the missing operator in printed Eqs. (8)/(13); literal bracket multiplication with zero initial state would stay zero |
| C05 | Raw hidden states drive subsequent recurrence; input-gated interpolated HIS outputs feed higher layers and attention | Retains Eqs. (16)/(17) with a declared state/output interpretation |
| C06 | Attention scores are the dot product of last-layer forward/backward HIS at each timestep | Follows the score structure in Eq. (18) |
| C07 | Softmax over time, then weighted pooling of concatenated directional outputs | Completes Eqs. (19)-(21); the paper does not specify the required value/context construction |
| C08 | Dropout .3 on pooled context, followed by Linear64-to128 and a Linear128-to-classes head | Dropout rate is stated; placement and latent128 adapter are explicit benchmark choices |
| C09 | Ordered canonical numeric windows of length16, strides4/2 for CIC/Trust and test stride1 | Required benchmark adaptation; differs from the source paper's independent-packet processing |
| C10 | Train with the existing FedCD private cross-entropy and server distillation objectives | User selected compatibility with the existing FL protocol; no guessed focal/calibration objective is introduced |
| C11 | Xavier input weights, orthogonal recurrent weights, zero initial states, forget bias1 | Initialization defaults are reconstruction choices; the paper is silent on these details |
| C12 | Output logits for CE/KL; softmax is used to obtain prediction probabilities | Avoids applying softmax before a loss that already expects logits; class argmax is unchanged by softmax |

These decisions define one reproducible model variant. They are not uniquely
determined by the paper. The selected model is named `EXLSTM` in the CLI,
runner, JSON, checkpoint directories and workbook.

## Architecture and FedCD interface

For a batch of canonical `(B,16,F)` windows:

1. First bidirectional layer returns `(B,16,128)` interpolated hidden outputs.
2. Second bidirectional layer returns `(B,16,64)` outputs, consisting of
   aligned 32-dimensional forward and backward states.
3. Their directional dot products give `(B,16)` scores. Temporal softmax gives
   weights summing to one for each example.
4. Attention pools the 64-dimensional concatenated states into `(B,64)`.
5. Dropout and Linear64-to128 produce the benchmark latent vector.
6. The linear head produces class logits.

`forward(x)` returns `(logits, latent128)`. `extract_features(x)` returns the
latent vector. `forward_features(x)` returns the temporal mean of the first
layer, and the final latent128 vector. These two `(B,128)` feature taps match
the existing vector-valued FedCD fusion interface.

Parameter counts measured from the implemented module are 87,686 for CIC's
eight features/six classes and 86,916 for Trust's seven features/four classes.
These are counts of this reconstruction, not values claimed by the paper.
The module resets recurrent states for each independent input window. The
backward sequence is restored to chronological alignment before concatenation.

## Preserved FL behavior and necessary workflow corrections

Preserved the exact source definitions of existing MLP/CNN/GRU/BERT classes,
`FedCDFeatureFusionAndGMM` and `FedCDConsolidatedLoss`. Numerical tests also
compared the unchanged fusion/GMM/loss operations on identical inputs.

The integration retains local supervised training, sample-weighted model
aggregation, teacher/student proxy distillation, and single-global-model test
inference. EX-LSTM's head is trained normally; it is not a frozen prototype
head. The server uses proxy inputs without their class labels. No other FL
method's training mechanism was imported.

Necessary changes to shared behavior:

- Copied the exact universal resolver from the user's original section 6.
  CSV discovery remains recursive under `/kaggle/input/`; outputs remain below
  `/kaggle/working/`. Canonical local fallback order is retained.
- Preserved the existing FedCD-specific `federated_partitions_proxy` preference
  through a separate helper. When special proxy partitions are absent, the
  canonical `federated_partitions` layout is used. The original method's proxy
  index maps or first-5%-of-training-prefix fallback remain in use. The proxy
  extension is algorithm-specific and does not rewrite the universal resolver.
- The first cell reports canonical data/partition presence and GPU environment,
  with a separate FedCD proxy-map audit. It no longer advertises proxy CSVs
  that the simulator does not actually consume.
- Reused exact canonical FedAvg train-reference max-ID Trust preprocessing,
  and full canonical FedProto metric calculation. These replace the older
  FedCD /100 Trust-ID and zero-fill behavior; test statistics are not fitted.
- Retained canonical windows, final-frame labels and label mapping. The pandas
  integer-dtype predicate uses the supported equivalent API.
- Restored exact mean-client-loss/round/train_loss/elapsed_s/history tracking.
  Distillation total/feature/logit diagnostics are stored in a separate JSON,
  rather than changing the shared progress or metric-tracking template.
- Added the missing `method` checkpoint key. Every communication round saves
  complete CPU-cloned global model and fusion/GMM states. Reporting remains
  final-round-only, with no peak-round tracking token in notebook source.
- `local_epochs` now controls the client's training loop. Its default E1
  behavior is unchanged; the older implementation ignored larger values.
- Removed the metadata-insensitive result-cache shortcut so changing rounds
  or classifier settings cannot silently reuse an old summary as completion.
- Restored the inspected FedNH canonical exporter with only method identifiers
  and the EXLSTM model-list addition changed. The previous FedCD workbook used
  different header labels; the final workbook has the common layout and all
  five available classifier names. The fifth cell is the same simple canonical
  state/round/final-F1 sample inspection with EXLSTM path substitutions.

Old benchmark artifacts were not inspected or overwritten. Historical FedCD
results are not certified as preprocessing-equivalent to this corrected source.

## Inherited FedCD fidelity boundary

Preserving existing FedCD computations provides a controlled classifier
integration, not evidence that those computations exactly match original
author code. Specific inherited approximations remain visible:

- The notebook's pooled-vector fusion uses a sigmoid query/key gate, whereas
  printed Eq. (5) describes softmax cross-layer attention on feature maps.
- The GMM similarity term operates on mixture expected means. It is not a
  verified full Gaussian-mixture distance or a complete conventional RBF-MMD
  estimator. Printed Eq. (11) itself gives a positive exponential similarity
  term alongside prose calling it MMD. No silent sign or loss rewrite was made.
- Covariance logits retain the existing clamp before exponentiation. The
  feature/GMM predictor is shared across teacher/student feature processing.
- Existing defaults use local/server Adam lr.001, weight decay1e-4, clip1,
  temperature2, J3, feature coefficient.1, equal .5 feature/logit weighting and
  at most15 proxy batches. The paper's experiment configuration gives a
  distillation learning rate.01; this integration preserves the notebook's
  existing server rate instead of changing its experimental protocol.
- The proxy-prefix fallback is an in-domain training-pool proxy, not the
  independent image-domain proxy datasets used by the paper. It may overlap
  client rows when canonical partitions cover the whole training pool. Explicit
  proxy-reserved maps avoid that overlap when supplied. No test rows are used
  as the proxy fallback.

These points predate EX-LSTM and were not resolved by replacing the classifier.
An exact-FedCD-fidelity claim would require a separately scoped methodological
correction/reconstruction decision. This delivery does not make that claim.

## Three sequential self-review passes and validation

No sub-agents were used. The reviews covered:

1. **Source and scope critique:** matched stated recurrent widths/attention to
   the classifier paper; made each missing detail explicit; honored the user's
   no-VAE selection; identified inherited FedCD approximations rather than
   presenting them as newly verified author mathematics.
2. **Classifier and gradient critique:** independent NumPy cell calculations,
   double-precision autograd gradient checking, backward-time alignment,
   explicit attention/context calculations, frame-order sensitivity, byte-range
   finite outputs and nonzero finite gradients for every parameter tensor.
3. **Integration/artifact critique:** actual local and server updates, standalone
   CSV processes, checkpoint reloads, nested discovery, runner, simple audit and
   actual styled Excel export.

17 main records passed in
`scratch/fedcd_exlstm_integration/validation_results.json`:

- Five cells, exact writefile headers, ASCII source, zero forbidden tracking
  tokens and `py_compile` for all five cells. Script cells had only writefile
  headers removed; other cells used IPython's actual input transformer.
- Embedded classifier definitions exactly match the reusable module. Existing
  four classifier definitions and FedCD fusion/GMM/loss definitions match the
  initial notebook exactly.
- Both feature schemas passed architecture/attention/order/gradient checks.
  Single-example model inference also passed.
- Actual proxy distillation changed student and fusion parameters, preserved
  teacher weights and gradients, and produced identical outcomes when only
  proxy labels were changed.
- Actual local training exercised E2; two batches produced four forward calls.
- Four fresh standalone EXLSTM processes: CIC/Trust x K10/K100, T2, all three
  split filenames. Every round checkpoint existed; strict reloaded models
  reproduced final confusion matrices and macro-F1. Diagnostics/config sidecars
  were checked. These synthetic K100 fixtures used ten active and ninety empty
  clients, not 100 active GPU clients. The input maps are deterministic fixtures,
  not statistical Dirichlet samples.
- Real local CSV/partition paths resolved on both schemas. This was presence
  verification only, not real-data learning.
- Hashes of all other notebooks, source papers and centralized BERT remained
  unchanged.

Seven additional workflow records passed in
`scratch/fedcd_exlstm_integration/workflow_results.json`:

- Actual audit and resolver found four CSVs/twelve maps in a synthetic nested
  Kaggle mount. Both datasets/K values and special proxy-map preference passed.
- Executed the actual IPython-transformed runner with shell commands captured:
  four EXLSTM commands, T10/T30, all three default splits, exporter and listing.
- Actual simple fifth cell inspected four existing T2 synthetic checkpoints,
  with only paths redirected. No T10/T30 learning claim was manufactured.
- Shared-cell/template comparisons and full metric-tracking text matched the
  declared canonical substitutions.
- Actual exporter produced Overall/FedCD/Confusion Matrix sheets with Segoe UI
  and seven metrics. Final F1=.24 was used despite an earlier/legacy .99
  sentinel. The first test exposed old FedCD header differences; the exporter
  was replaced with the canonical reference and the workflow checks rerun.
- Actual wildcard partition and 5% prefix-proxy fallback succeeded. Missing
  partitions and empty training failed visibly.

These 24 named records overlap in scope; they are not 24 independent benchmark
experiments. Synthetic CPU outputs do not establish model quality, full-data
behavior, GPU memory capacity or runtime. Final hashes/checks are recorded in
`scratch/fedcd_exlstm_integration/delivery_manifest.json`.

## Kaggle execution and remaining limits

Use the updated notebook with the same attached benchmark inputs. Enable GPU,
run the audit and writefile cells, then select runner entries by commenting out
complete groups. The default is twelve EXLSTM configurations. All required
classifier/simulator/exporter code is embedded in the notebook.

The fifth cell checks four fixed samples, not the entire suite. Disabled groups
can report MISSING. The canonical shell runner does not explicitly abort on a
failed child command, so inspect logs for exceptions. Automatic resume is not
implemented. Existing FedCD singleton training/proxy batches are skipped; this
integration preserves that batch policy.

Only synthetic CPU validation was performed. Actual Kaggle/GPU execution,
100-active-client GPU memory, real-data T10/T30 learning and the complete
twelve-configuration benchmark remain pending. The reconstruction is not a
full SIoV-IDS implementation or an exact-author-code claim for either paper.

Reproducible scripts, the original notebook backup, source hashes, rendered
paper evidence, synthetic inputs/logs/JSON/workbooks and configuration are under
`scratch/fedcd_exlstm_integration/`. Generated synthetic checkpoint binaries
are removed only after validation, with paths/hashes in `fixture_cleanup.json`.
Production continues to save every round checkpoint.
