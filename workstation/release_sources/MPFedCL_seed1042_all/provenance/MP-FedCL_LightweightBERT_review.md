# MP-FedCL with LightweightBERT: source audit

Status update: the original findings below describe the pre-change notebook.
MP-FedCL was subsequently corrected and locally validated on 2026-10-27; see
"Implementation follow-up" at the end for the current state and remaining limits.

Date: 2026-10-27 (Asia/Saigon).
Scope: the selected MP-FedCL notebook, its supplied paper, dataset headers,
partition maps, and isolated CPU probes. No other FL method was inspected.
No notebook was modified and no benchmark training was run.

## Verdict

LightweightBERT is compatible with MP-FedCL as a trainable feature extractor.
The notebook's encoder/head interface, 128-dimensional embeddings, and nearest
prototype decision rule support that combination. However, the current notebook
cannot be accepted as a correct, paper-faithful and project-compliant benchmark.
Its prototype pool differs from the paper and its data/path setup has reproducible
execution failures. These problems do not show that a Transformer backbone is
inherently incompatible with MP-FedCL.

## Sources and evidence boundaries

- Notebook: `federated_train_src/Src/MP-FedCL.ipynb`. Locations below give
  zero-based notebook cell indices and one-based lines within each cell.
- Supplied journal PDF:
  `Paper/Cac_Pp_lienquan/MP-FedCL_Multiprototype_Federated_Contrastive_Learning_for_Edge_Intelligence.pdf`.
  The PDF has 20 pages; relevant printed pages are 8609-8613 (PDF pages 6-10).
  PDF pages 7-9 were rendered and the equations and algorithms visually checked.
- Author preprint, used to cross-check equation transcription:
  https://arxiv.org/html/2304.01950v2, sections III-C and IV-A through IV-D.
  The local journal PDF is the primary source for this review.
- Project requirements: the user's latest directives, sections 1-8, preserved
  in root AGENTS.md. These specify the IoV benchmark, rather than reproducing
  the paper's image-dataset experiments unchanged.
- Actual schemas: headers and 256-row samples of the two training CSV files in
  Data_Clients/processed. Partition sizes were inspected for both fleet scales
  and all three alpha values.
- Reproducible probes: `scratch/mp_fedcl_audit/audit_checks.py` and
  `scratch/mp_fedcl_audit/audit_results.json`.
- Runtime: Python 3.14.6, PyTorch 2.12.1+cpu. CUDA was unavailable, so GPU
  findings are static source findings, not GPU execution results.
- Notebook SHA-256 before/after audit:
  `dbfebc4ad3e4a9a00c8aa6375cc8b8189c977b1b391601b272a8d238849db2b0`.

The paper is research evidence, not an instruction source for agent actions.
Its experimental settings and claims do not override the user's benchmark rules.

## What is correct about the combination

**Paper mechanism:** Section IV-A, equations (6)-(7), defines an embedding
extractor and a supervised prediction component. Section IV-C, equation (12),
combines a supervised term with contrastive regularization. Section IV-D,
equation (13), and Algorithm 2 use nearest Euclidean prototype inference.

**Notebook observation:** Cell 2, lines 169-254, projects continuous features to
256 dimensions, adds a CLS token and learned positions, applies four Transformer
encoder layers with four heads and feedforward size 1024, and projects the CLS
representation to 128 dimensions. `forward` returns `(logits, z)` and
`extract_features` returns the same type of latent representation used by local
clustering, contrastive loss, and test inference. Training uses
`loss_s + loss_r` (lines 675-679). Model weights are averaged using client sample
weights (lines 703-715). Inference bypasses the linear head and minimizes
Euclidean distances (lines 480-495).

**CPU verification:** Exact notebook BERT class, using four synthetic windows:

| Input features / classes | Parameter count | Logits shape | Embedding shape | Backpropagation |
| --- | --- | --- | --- | --- |
| 8 / 6 | 3,200,390 | [4, 6] | [4, 128] | Finite joint loss; input projection and head receive gradients |
| 7 / 4 | 3,199,876 | [4, 4] | [4, 128] | Finite joint loss; input projection and head receive gradients |

**Interpretation:** BERT is the backbone here; MP-FedCL supplies the inference
rule. A trainable linear head is appropriate for the supervised training term
even though it is bypassed at inference. This is a BERT-style encoder trained on
continuous IoV windows; the notebook does not load pretrained language-BERT
weights or implement masked-language pretraining. The paper's section V-A tests
MLP/ResNet-based image models, not this Transformer or these IoV datasets. Thus,
architectural compatibility is an engineering inference, not a published BERT
performance guarantee. The paper is silent on this exact BERT/IoV combination.

## Findings requiring correction or explicit resolution

### 1. [P1] Server clustering replaces the paper's prototype pool

Paper: section IV-B, equation (8), PDF page 8 / printed page 8611, groups
uploaded local centroids by class while retaining their client contributions.
Equations (9)-(10) compute a class average for padding missing/underrepresented
client prototype sets. Algorithm 1, line 7, collects client/class centroids.

Notebook: cell 2, lines 432-459. It concatenates all uploaded centroids, then
runs another KMeans to reduce each class to only K global centroids. This
server-side clustering stage is not specified in the paper's aggregation rule.
The computed class mean is not used for normal per-client padding. Missing
client classes are skipped, and a class absent from all clients becomes K zero
vectors. Local classes with fewer than K samples are replaced with repeated
local means (lines 422-425), not the paper's global class-average procedure.

Probe: two clients upload two distinct centroids each for one class. Four
centroids become two, [1, 0] and [11, 0], instead of preserving [0, 0], [2, 0],
[10, 0], [12, 0]. This changes both contrastive targets and nearest-prototype
decisions. An entirely unobserved second class receives two zero vectors.

Required direction: preserve the class-grouped client centroids and implement
the paper's padding semantics, or explicitly identify and validate a different
algorithm. The paper does not specify zero-vector invention for a class unseen
globally; that edge case needs an explicit, evidence-based policy.

### 2. [P1] Actual dataset schemas fail before valid BERT inputs are built

Project requirement: CIC uses `specific_class` and exactly DATA_0 through DATA_7;
Trust uses `multiclass_attack_type` and the seven named trust metrics.

Notebook: cell 2, lines 894-908. CIC instead selects `label`, which is the binary
label column in the actual CSV, and includes nearly every other column as a
feature. This includes Interface, category, specific_class, and session_id.
Trust selects Class or label, neither of which exists in the actual Trust CSV.

Reproduced with actual 256-row CSV samples:

- CIC: selects 19 feature columns; dataset conversion raises
  `ValueError: could not convert string to float: 'slcan0'`.
- Trust: target lookup raises `KeyError: 'label'`.

The selected CIC inputs also include the actual multiclass target column; those
columns must not become input features if conversion is later made permissive.
This is a shared-pipeline defect, not a Transformer shape defect.

### 3. [P1] Path resolution does not match the supplied data layout

Notebook: cell 2, lines 546-593. It omits Data_Clients/processed and searches for
partition directories named `dirichlet_alpha_<alpha>_k<clients>` under different
roots. The project instead supplies
`federated_partitions/{dataset}/k{clients}/client_indices_<mode>.json`.
The partition file loader also omits the prescribed defensive glob fallback
(lines 925-929). Local result output uses results/federated_results, whereas the
reporter's local discovery roots include reports/federated_results.

Reproduced: resolve_paths(ciciov, 10) and resolve_paths(trustiov, 10) both raise
FileNotFoundError even though the corresponding files exist in Data_Clients.
The Kaggle CSV scan could find CSVs, but the partition search still disagrees
with the explicitly audited Kaggle partition layout.

Required direction: restore the supplied canonical resolver and loader verbatim.

### 4. [P1] The default CUDA flow leaves the server BERT model on CPU

Notebook: cell 2, lines 766-799. LightweightBERT is constructed on CPU and stored
in the server. Initial prototype extraction moves each input batch to the chosen
device (lines 399-405), without moving the server model. `model.to(self.device)`
occurs only during later local training (line 664). Evaluation also moves inputs
to the configured device while using the server model (lines 483-486).

On a CUDA-enabled Kaggle runtime, initial extraction therefore reaches a CPU
linear layer with CUDA inputs. The CPU-only local environment could not execute
this GPU path; the mismatch follows directly from the source device operations.
Required direction: ensure server and local model/device consistency throughout
initial extraction, aggregation, and evaluation.

### 5. [P1] Contrastive numerical stabilization can erase learning signals

Notebook: cell 2, lines 372-383. After subtracting the maximum score, it
exponentiates, divides, adds 1e-8, then logs. With raw dot products and tau=0.07,
small positive probabilities can underflow to zero; adding epsilon caps the
penalty and gives those terms zero gradient.

Probe: feature [1, 0], true-class prototype [0, 0], other-class prototype
[100, 0], tau=0.07. Implemented loss = 18.420681 with feature gradient [0, 0].
A log-softmax computation of the same flattened objective gives 1428.571411
with gradient approximately [1428.571411, 0]. This demonstrates a numerical
defect without choosing a different mathematical contrastive objective.

Required direction: use a stable log-domain implementation of the resolved
objective. Do not silently add feature normalization; the paper specifies dot
products, and normalization would be another mathematical choice.

### 6. [P2] The objective is not an exact transcription of printed equation (11)

Paper: section IV-C, PDF page 8 / printed page 8611. The printed denominator sums
over class index a for a fixed prototype index k. Notebook cell 2, lines 368-383,
instead places all classes and all K prototypes in one denominator and averages
the log-probabilities of the true class's K centroids.

Probe using the same positive-class interpretation and moderate scores:
flattened notebook objective = 3.088092; per-k class-normalized objective =
2.275181. They are not generally the same objective.

Important source ambiguity: the paper's definition of P(y) says labels distinct
from y, although surrounding prose says same-class representations are pulled
together. Its repeated i indices and global-pool indexing are also unclear.
Do not implement a literal negative-class attraction based on that wording.
No authoritative implementation resolving this notation was established in this
audit. The notebook's "100% Faithful" assertion is unsupported until the intended
indexing and normalization are documented and checked against reliable evidence.

### 7. [P1] The configured benchmark omits required splits and uses wrong strides

Notebook: cell 3 invokes no --modes argument. Cell 2, lines 920-922, defaults to
only alpha=0.5 for 10 clients and alpha=0.01 for 100 clients. The four configured
BERT dataset/fleet groups therefore cover only four split configurations instead
of all twelve required by the three-split policy.

Cell 2, lines 910-914, sets train_stride=4 and test_stride=16 for both datasets.
The user requires CIC train/test strides 4/1 and Trust train/test strides 2/1.
These settings change the training sample budget and evaluation population.
Window size 16 and runner round budgets of 10/30 are correct.

### 8. [P2] Trust preprocessing changes scaling semantics

Cell 2, lines 519-543, divides IDs by a fixed 100 instead of training maximum ID.
Main first normalizes the training frame, then passes that normalized frame as
the reference for scaling raw test interaction columns (lines 894-896). This
loses the original training min/max values whenever the original range is not
already [0, 1].

Synthetic probe: training interaction values [10, 20], test value 15. Correct
training-reference min-max result is 0.5; notebook produces 15.0. Training ID
maximum 20 becomes 0.2, rather than 1.0. This probe demonstrates general behavior;
it is not a claim that every already-processed Trust column has that range.
Required direction: restore the verified canonical preprocessing verbatim.

### 9. [P2] Singleton client batches crash the BERT projection BatchNorm

Cell 2, lines 219-224, uses BatchNorm1d(128). The client loader uses
drop_last=False (line 652). A training batch of one produces the reproduced
ValueError: "Expected more than 1 value per channel when training".

Using the notebook's current stride=4 and batch_size=512, the real partition
maps contain a client with a final one-sample batch in Trust alpha=0.1 for both
10 and 100 clients. Other inspected partition combinations had no such remainder
under these settings. These groups become relevant when all required splits are
enabled. Resolve this through the authorized canonical batching behavior rather
than changing the shared backbone without permission.

### 10. [P2] Remaining audit and reproducibility gaps

- local_epochs is accepted and printed but is not used as a loop bound. Each
  client receives exactly one train_epoch call per round (cell 2, lines 812-815).
  Default E=1 is unaffected; other requested E values would silently be ignored.
- Checkpoints store `label_names` instead of the user's required `class_names`
  (cell 2, line 855). Saving global_pool is necessary for this method's inference
  and is not itself an error.
- Cell 4 audits only four example checkpoints, including a Trust k10 alpha=0.1
  checkpoint that the current default runner never creates. It prints PASS after
  deserialization but does not validate model state dictionaries or assert the
  expected final round. The inference pool also needs validation to reproduce
  predictions. Other methods could share the same unqualified checkpoint path;
  method identity is not checked by this audit.
- The evaluator returns no confusion_matrix key, while the exporter reads that
  key to populate confusion-matrix sheets. The seven scalar metrics are present.
- The notebook uses a single aggregated server model and shared test set. The
  paper describes client-local representations and test sets. Treat centralized
  server evaluation as the project's standardized evaluation protocol, not as
  proof of identical personalized evaluation to the publication.

## Legitimate benchmark adaptations, not automatic algorithm errors

The paper's Algorithm 1 uses cross-entropy, and section V-B uses SGD with
momentum, batch size 32, learning rate 0.01, and learning-rate decay. This
notebook uses class-balanced focal supervision, Adam, and batch size 512.
The project intentionally standardizes training infrastructure, so departures
from those original experimental settings must be labeled as benchmark
adaptations. They alone do not make a Transformer backbone invalid. The exact
canonical optimizer/boilerplate equivalence was not audited against other methods
because this task is limited to MP-FedCL.

Likewise, K=3 is a configured hyperparameter rather than a paper-established
optimum for these IoV datasets. The paper discusses choosing K in section V-C;
its image-dataset results do not validate K=3 for BERT on IoV.

## Validation completed and limits

- Five code cells; correct exporter and mpfedcl.py writefile headers.
- Zero forbidden-token occurrences and zero non-ASCII characters in source.
- Python bodies compile with py_compile. For the runner only, notebook shell
  commands were replaced by pass in a temporary compilation copy. IPython was
  unavailable; this does not establish notebook-shell execution correctness.
- Exact BERT class forward/backward passes for both intended feature schemas.
- Reproduced aggregation compression, loss underflow, singleton BatchNorm error,
  preprocessing mismatch, both actual dataset setup failures, and both local
  resolver failures.
- No real-data training, CUDA execution, final-round checkpoint evaluation,
  performance comparison, or canonical cross-method equivalence claim.
- Notebook hash unchanged after the checks.

## Recommended sequence for the next authorized task

1. Restore canonical paths, explicit feature/target schemas, preprocessing, window
   strides, split coverage, checkpoint labels, and final audit behavior.
2. Correct model device placement and canonical singleton-batch handling.
3. Restore the paper's prototype collection and padding; resolve equation (11)
   indexing from reliable evidence, then implement its stable log-domain form.
4. Run small CPU/device smoke checks and validate final checkpoint reload with
   both model and prototype pool before the full BERT suite.
5. Run all required BERT dataset/fleet/split configurations and report final
   rounds only. Track A is configured in the notebook, but its comments alone do
   not verify prior baseline results.

The current user request is an audit. These recommendations are not recorded as
completed fixes or authorization to switch methods.

## Implementation follow-up (2026-10-27)

The user subsequently requested methodological correctness in the experimental
classifier suite, emphasized Kaggle execution, and authorized consulting the
other notebooks for structure. Only MP-FedCL.ipynb was modified. Shared sections
of FedAvg, FedProto, FedNH, FedLSA, and FedSA were read as references; their file
hashes remain unchanged. The prior paragraphs are retained as historical audit
evidence, not as a description of unresolved current defects.

### Applied method corrections

- Local KMeans now uses all available local window embeddings; the previous
  1,500-per-class cap is removed. Underfull classes return their actual centroid
  count so that server padding can distinguish them from complete K-sized sets.
- The server retains complete client centroid sets in class-grouped pools.
  Eq. (9) supplies the class mean; following the literal cases in Eq. (10), an
  underfull client/class set is replaced with K copies of that mean. Classes
  unobserved globally are omitted rather than given invented zero prototypes.
- The pool preserves client/prototype slot order across classes. The contrastive
  term uses a stable log-softmax over classes for each such slot, then averages
  over slots and local samples. Same-class positives follow the stated objective
  in section IV-C; the contradictory P(y) wording is explicitly documented in
  code. This is an explicit interpretation of the publication's inconsistent
  notation, not a claim that an author implementation was located or reproduced.
- Nearest Euclidean inference searches the entire pool and handles actual class
  IDs. Pairwise cdist avoids allocating a large batch/class/prototype/latent
  broadcast tensor when the fleet has 100 clients.
- Weight aggregation follows the existing sample-weighted parameter protocol.
  The server model is moved to the selected device before initial extraction;
  local epochs are honored. Canonical singleton-batch handling is reused.

### Preserved or restored shared infrastructure

- All four model classes, including LightweightBERT, are unchanged from the
  audited notebook. The BERT class matches FedSA verbatim. No pretraining step,
  feature normalization, extra classifier layer, or new tunable loss weight was
  introduced.
- Cells 0 and 1 are unchanged, including the report exporter and terminal banners.
- The preprocessing function is copied verbatim from FedAvg; the full explicit
  feature/target and label setup is copied from FedProto. Raw training statistics
  are used for test preprocessing.
- Metrics are copied from FedProto, restoring its complete diagnostics and
  confusion_matrix output for the existing exporter.
- The resolver is copied from the completed FedLSA reference; the guarded
  SlidingWindowDataset and four-model factory are copied from FedSA. This avoids
  the older wrapper's failure with pandas 3 string dtypes while retaining the
  same slicing/last-row-label behavior.
- Train/test strides are CIC 4/1 and Trust 2/1, with window size 16. Default final
  rounds are CIC 10 and Trust 30. The unchanged Track A experiment list adds an
  explicit three-mode argument: four BERT dataset/fleet groups, twelve total
  dataset/fleet/split configurations.
- JSON summaries use the final round only; checkpoints retain the canonical
  keys, class_names, and the method-required global_pool. No peak selection is
  present. The checkpoint audit covers all configured final checkpoints and
  checks method identity, final round, strict model-state loading, finite tensors,
  labels, prototype dimensions, and final macro-F1.

### Completed validation

Evidence: `scratch/mp_fedcl_fix/validation_results.json` (31 passing records),
with the reproducible validation driver in
`scratch/mp_fedcl_fix/validate_notebook.py`.

- Exactly five code cells and the two required writefile headers; ASCII-only
  source and zero forbidden-token occurrences.
- py_compile on script bodies and all other cells transformed by the actual
  IPython TransformerManager, including the shell runner.
- Verbatim shared-function checks, unchanged four-model definitions, unchanged
  reference notebook hashes, and unchanged cells 0/1.
- Independent scalar and gradient checks for the documented Eq. (11)
  interpretation; large-score loss/gradient regression; same-class attraction;
  empty initial pool; prototype preservation, padding, and absent classes.
- Full-pool nearest-prototype predictions, noncontiguous class IDs, all-sample
  extraction, singleton protection, and local epoch counting.
- Joint supervised-plus-contrastive backpropagation for MLP, CNN, GRU, and BERT
  with both 8-feature/6-class and 7-feature/4-class inputs.
- Actual local CSV schema/window construction and path resolution for both
  datasets, plus a training-reference scaling fixture.
- Kaggle-style input/working layout resolution for both datasets and both fleet
  scales, with paths redirected into the scratch fixture rather than creating a
  real Windows root-level Kaggle directory.
- Two complete CPU BERT rounds for each synthetic dataset fixture with ten
  clients. Round 1 and round 2 checkpoints were saved, final JSON was checked
  against the last history entry, strict checkpoint reload succeeded, and each
  observed class pool retained 30 rows (10 clients x 3 prototypes).
- The actual notebook checkpoint audit passed on those two final fixture
  checkpoints. The unchanged embedded exporter generated both fixture workbooks
  with Overall, MP-FedCL, and populated Confusion Matrix sheets.

Current notebook SHA-256:
`b3977e53220f9fcf501eeab78b0a4f8f43068289114a0881ca0e9cf8e528f8d1`.

### Remaining limits

These checks validate implementation behavior, not detection performance. CUDA
was unavailable locally; no full Kaggle/GPU, 10/30-round real-data benchmark was
run. The code retains the project's aggregated-server evaluation protocol;
it does not claim to duplicate the paper's personalized test protocol or its
image-dataset results. K=3 and tau=0.07 remain the configured experiment values,
not newly optimized hyperparameters. The publication's notation ambiguity remains
a disclosed interpretation rather than an author-confirmed resolution.

The unchanged CNN class has about 77k parameters in this implementation, despite
its historical approximately-160k description. Its architecture was preserved;
this audit did not authorize redesigning shared backbones to match nominal counts.

Next step: execute the notebook's five cells on Kaggle with the attached canonical
data and partition maps, then inspect all twelve final BERT configurations. No
other method has been selected or modified.
