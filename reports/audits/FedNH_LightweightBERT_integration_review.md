# FedNH with Lightweight BERT: implementation and three-pass review

Date: 2026-11-03 (Asia/Saigon).

## Formal conclusion

Updated `federated_train_src/Src/FedNH.ipynb` implements the standard FedNH
author-code prototype branch with the paper's fixed scale 30, orthogonal
author-code initialization, equal-participant body aggregation, normalized
class-count-weighted semantic prototype aggregation, and normalized EMA with
rho=0.9. The original trainable classifier is replaced by the FedNH frozen
cosine head. The four canonical extractors remain available, including the
LightweightBERT encoder.

This is a FedNH implementation in the project's controlled IoV benchmark
context. It is not an exact reproduction of all experiments or the entire
classifier pipeline in either source paper. In particular, the canonical BERT
uses numeric windows, a 128-D projection and supervised initialization; the
Fed-CALiBER paper uses BPE tokenization and MLM pretraining. Matching four
encoder dimensions does not establish full original-pipeline fidelity.

The three self-review passes below were performed sequentially by the primary
agent. No sub-agents were used. Local tests found no remaining blocking defect
in the selected implementation target. No real-data training, Kaggle run, GPU
test or full T10/T30 benchmark was performed.

## Scope and evidence

Only FedNH's notebook, this report, task-specific scratch evidence and the
project handoff were changed. The downloaded author repository, both papers,
centralized BERT source, FedAvg and FedProto notebooks were hash-checked and
left unchanged. Existing notebook contents were backed up before modification.

Primary sources:

- FedNH paper: `Paper/Cac_Pp_lienquan/3. FedNH.pdf`, PDF pages 4-5, printed
  pages 7317-7318, Eqs. (1)-(4), Algorithm 1. Complete pages were rendered and
  visually inspected alongside extracted text.
- Downloaded repository: `federated_train_src/FedNH`, remote
  `https://github.com/Yutong-Dai/FedNH.git`, commit
  `60c3161412d576cddc8187af318cdc8a91a8709f`. Git status was clean.
- Author `src/flbase/strategies/FedUH.py`: initialization, fixed-scaling option,
  fresh optimizer and local training. `src/flbase/strategies/FedNH.py`:
  `_estimate_prototype` and standard `aggregate` branch. Also inspected
  `src/flbase/models/CNN.py`, `src/flbase/utils.py`, `src/utils.py`, the client
  loader, inherited server broadcast/run path, YAML and released run commands.
- Fed-CALiBER: `Paper/Fed-CALiBER.pdf`, Section IV-A, PDF pages 5-8,
  Figures 7-8, Table 2. Complete pages 6-8 were rendered and visually inspected.
- Canonical backbones and metrics: inspected definitions from FedProto.
  Trust preprocessing: inspected FedAvg train-reference function. BERT:
  `centralized_train_src/models/lightweight_bert.py`, exact class definition.
- Universal resolver: copied directly from the user's original attachment,
  section 6; all local/Kaggle fallback branches retained.

## Pass 1: challenge the specification and existing notebook

Question: does adding a BERT class to the previous notebook establish fidelity?

No. The review identified and addressed these issues:

| Existing issue | Correction and source basis |
| --- | --- |
| BERT absent from builder, CLI, runner and exporter | Added the canonical class; included BERT throughout the standalone and report paths |
| Body aggregation weighted by client sample count | Equal mean of eligible participating clients, as printed in Algorithm 1 line 9 and implemented by the author with server learning rate 1 |
| Persistent Adam state, weight decay 1e-4 and clip 1 | Fresh SGD per client/round, lr .01 with .99 per-round decay, momentum .9, weight decay 1e-5, clip 10; grounded in released Cifar run commands, optimizer helper and inherited FedUH training |
| Fixed scale 30 incorrectly presented as matching every repository default | Explicit target is the paper's fixed scale and the author's `FedNH_fix_scaling=True` option; the checked-in Cifar default has this flag False |
| Oracle/peak-round tracking and audit paths | Removed all such notebook code; summaries and audit use final-round metrics and paths only |
| Checkpoints omitted the canonical `model_state_dict` | Save a complete global FedNH model state, including body, prototype head and fixed scaling; retain every communication-round checkpoint |
| Trust ID division by 100 | Reuse canonical train-reference max-ID preprocessing from FedAvg; test statistics are not fitted |
| Incomplete local resolver and exact-file-only partition loading | Reuse the user's exact universal resolver and required wildcard fallback |
| CLI default forced T=10 for Trust | Dataset-derived default is CIC T=10 / Trust T=30; explicit rounds still supported |
| Head initialization claimed paper Eq. (1) equivalence | Label orthogonal initialization as the released author-code choice; remove the unrelated optional simplex implementation from the selected source target |

### Paper/code distinctions retained explicitly

1. Paper Eq. (1) describes a maximum-separation optimization. The released
   implementation uses `orthogonal_(torch.rand(C, d))`. The latter is selected
   here. Orthogonal rows are not claimed to be the exact maximum-separation
   solution of Eq. (1).
2. Paper Eq. (3) defines class means of normalized representations. The standard
   author implementation additionally normalizes each class mean before
   count-weighted server aggregation, then normalizes the aggregate before EMA.
   This notebook follows those released-code operations, rather than claiming
   the raw-mean-only interpretation and released code are identical.
3. The paper defines fixed scaling and suggests 30. The repository offers a
   fixed-30 option, although its Cifar YAML default leaves scaling trainable.
   The existing project configuration and paper-fixed setting are retained.
4. The paper and repository allow varying participation. The benchmark uses
   full participation among clients with at least one valid window. Empty
   clients do not contribute an untrained model to the body average.
5. The image experiment's E=5, B=64, R=200 and sampling ratio .1 are not the
   project benchmark. E=1, B=512, K10/K100 and dataset-specific T10/T30 are
   explicit benchmark controls. No source-dataset result reproduction is claimed.

### BERT architecture and classifier integration

The canonical class is copied verbatim. It has four encoder layers, hidden
dimension 256, four attention heads, FFN dimension 1024, GELU, residual paths,
post-attention/post-FFN normalization and CLS pooling. These specified reduced
encoder dimensions match Fed-CALiBER Section IV-A.

FedNH-specific changes are outside that unchanged class definition: the
adapter removes its ordinary trainable linear head, normalizes the 128-D
extractor output, and computes `30 * normalized_features @ prototype.T`.
The prototype parameter is frozen during local training and changes only in
the server's non-parametric semantic update. There is no second trainable
classifier, extra softmax before cross-entropy, nearest-Euclidean-prototype
substitution, or local prototype regularization loss.

| Pipeline detail | Fed-CALiBER | This controlled benchmark |
| --- | --- | --- |
| Input | Formatted CAN sentences including CAN metadata | Numeric 16-frame windows of canonical dataset features |
| Embedding | Vocabulary-1000 byte-level BPE, token/position/type embeddings, max32 tokens | Continuous feature projection, CLS and learned positions |
| Representation | CLS hidden256 to final classifier | Additional canonical latent128 Linear/BN/GELU/dropout projection |
| Initialization | MLM pretraining on normal CAN before supervised fine-tuning | Supervised initialization; no MLM checkpoint |
| Final classifier | Ordinary linear class layer in its FedAvg experiment | FedNH normalized, locally frozen class-prototype head |

The specification is silent on applying the original CAN tokenizer to
Trust-IoV interaction statistics. The existing numeric benchmark processing is
preserved; no invented tokenization or synthetic pretraining corpus is added.
The exact Fed-CALiBER full pipeline would require a separately authorized
experiment and different input/pretraining infrastructure.

## Pass 2: challenge the mathematics with author-function execution

The review did not rely only on comments or a hand-written reference formula.
Actual functions were AST-extracted from the unchanged author repository and
executed in isolated harnesses, avoiding unrelated image/dataset dependencies.

For both 8-feature/6-class and 7-feature/4-class BERT configurations:

- Verified four layers, hidden256, heads4, FFN1024 and normalized embeddings.
- Verified logits equal the explicitly calculated scaled cosine logits.
- Verified gradients reach the BERT input projection; prototypes remain frozen.
- Compared two local epochs at round 2 against the actual inherited
  `FedUHClient.training`, using the same canonical model state, seeds,
  dataloader, fixed scale, SGD, decay, clipping and cross-entropy. State tensors
  agreed within the stated floating-point tolerance.
- Compared locally collected class prototypes against actual
  `FedNHClient._estimate_prototype`, including unit-normalization and count
  scaling. Comparisons passed.
- Compared the entire server update against actual `FedNHServer.aggregate`,
  using unequal client class counts 1 and 9. State tensors and prototype heads
  agreed within tolerance. The unequal-count case specifically detects a
  sample-weighted body-average substitution.

Additional challenges checked missing classes, empty clients and a singleton
batch. Missing-class prototype directions are retained by positive-rho
normalized EMA. All five windows, including the singleton tail, were included
in the singleton fixture's prototype counts.

Explicit engineering policies:

- Author image models do not specify this benchmark's BN singleton behavior.
  The existing canonical BN layers use their running statistics only for a
  singleton batch; dropout remains active. Every window is retained.
- Body aggregation includes BN buffers with equal-client weights, then casts
  integer counters to their required state dtype. This extends the author's
  whole-state arithmetic to these canonical BN-bearing backbones.
- A single temporary client model is reused sequentially. Each call strictly
  reloads the same round broadcast, creates a fresh optimizer, collects
  prototypes and returns cloned CPU tensors. FedNH has no private persistent
  model state. This reuse does not turn it into personalized-model averaging.
- Prototype collection uses eval mode after all local epochs. Its order is
  deterministic rather than shuffled; no samples or classes are capped.
- Standard prototype aggregation is selected; advanced confidence/similarity
  aggregation options from the repository are not mixed into it.

Floating-point tolerance is used for mathematically equivalent summation and
average-of-differences paths. This is not a claim of GPU bitwise equivalence.

## Pass 3: challenge execution, artifacts and shared workflow

Main validation: 26 named records in
`scratch/fednh_bert_integration/validation_results.json`.
Workflow validation: 8 named records in
`scratch/fednh_bert_integration/workflow_results.json`.
These scopes overlap; the counts do not represent independent benchmark runs.

Checks passed:

- Exactly five code cells; exact writefile headers; all source ASCII; zero
  forbidden peak-tracking tokens. Extracted all cells, stripped only writefile
  headers from script cells, transformed other cells with IPython's actual
  transformer, then compiled them using `py_compile`.
- Exact source matches for canonical classifier classes, full metrics,
  train-reference Trust preprocessing and the user's universal resolver.
- Actual two-round CPU training of MLP, CNN, GRU and BERT on both synthetic
  schemas, with every-round checkpoints and strict full-state reloads.
  Reloaded global models reproduced the final confusion matrix and macro-F1.
- Fresh standalone BERT Python processes for both datasets, K10 and K100, all
  three canonical split names. These K100 fixtures had ten active clients and
  ninety empty clients; they establish nominal-K/path/empty-client handling,
  not the memory or speed of 100 active GPU clients. Split fixtures are
  deterministic test index maps, not statistical Dirichlet samples.
- Existing real local CSV/partition paths on both schemas were resolved as
  presence checks, without real-data learning. The recorded main checks resolve
  each schema at K10; nested fixtures cover both K10 and K100.
- Synthetic nested Kaggle mount discovered all four CSVs and twelve partition
  maps through the actual audit and resolver, independent of account name.
- Executed actual transformed runner while capturing shell calls: four BERT
  groups, correct T10/T30 and K10/K100, unbuffered commands, exporter and listing.
  Each group defaults to all three splits: Track A, twelve configurations.
- Executed actual simple fifth cell on four real T2 synthetic checkpoints,
  redirecting only its sample paths. These were not fabricated T10/T30 runs.
- Actual embedded exporter generated the BERT workbook with three worksheets,
  Segoe UI and the seven standard metrics. A synthetic earlier/legacy F1=.99
  could not replace final F1=.24 in its overall sheet.
- Actual wildcard partition fallback succeeded; missing partition and
  all-empty-training cases failed visibly. Train-reference preprocessing tests
  preserved scaling/median values when test IDs and missing values changed.
- Downloaded author source, papers, centralized BERT and reference notebook
  hashes remained unchanged. The source repository stayed clean.

The third review also added the required PyTorch/CUDA/GPU presence output to
the first audit cell. The tested training script stayed unchanged by that
display-only addition; final compilation and hashes were checked again.
Two test-harness assertions were corrected: ASCII bullet substitution was
initially omitted from the expected exporter, and the workflow comparison was
updated to account for the required environment-audit suffix. These were test
expectation corrections, not changes to the FL mathematics.

## Kaggle use and interpretation

The default runner is Track A: BERT only, CIC/Trust x K10/K100 x three splits.
All four canonical backbones remain callable. Comment out complete runner
entries to select a session. Run the input audit and both writefile cells before
the runner; attach the benchmark data and enable a GPU. Local notebook edits do
not update an already-uploaded Kaggle copy.

Cell 5 deliberately checks four fixed final checkpoint samples. If a group is
commented out, a corresponding MISSING line is expected. It does not claim to
validate every final artifact and contains no deeper method-validation suite.
The canonical shell runner does not explicitly abort on a child-process error;
inspect logs for exceptions. Automatic session resume is not implemented.

FedNH evaluates one aggregated global model each round. It does not evaluate
K separate private BERT models over the entire shared test set. This is a
methodological distinction, not a measured runtime guarantee.

Previously reported MLP/CNN/GRU completion is historical. The old notebook's
body-weighting and optimizer defects affect those backbones too. Their earlier
results are not certified as results of this corrected implementation. No old
benchmark artifacts were inspected or overwritten; this task does not upgrade
the method's full benchmark status.

## Deliverables and evidence

- Notebook: `federated_train_src/Src/FedNH.ipynb`.
- This report: `reports/audits/FedNH_LightweightBERT_integration_review.md`.
- Reproducible build, backup, source hashes, rendered pages, numerical tests,
  CLI logs, JSON summaries and workbook evidence:
  `scratch/fednh_bert_integration/`.
- Final hashes and artifact verification:
  `scratch/fednh_bert_integration/delivery_manifest.json`.
- Generated synthetic checkpoint binaries are removed after their validation;
  `fixture_cleanup.json` records each removed path and hash. Scripts, synthetic
  inputs, logs and report evidence remain. Production still saves every round.

No actual Kaggle/GPU, full-data T10/T30 learning, full twelve-configuration
benchmark, convergence, accuracy, GPU-memory or runtime conclusion is claimed.
