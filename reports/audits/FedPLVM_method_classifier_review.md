# Formal FedPLVM method and classifier integration assessment

Date: 2026-10-28 (Asia/Saigon).
Scope: read-only assessment of FedPLVM.ipynb against the supplied NeurIPS 2024
paper and the authors' released implementation. No accuracy score was used as
evidence for or against implementation correctness. No notebook was modified.

## Formal conclusion

The notebook implements the main FedPLVM structure: a feature extractor with a
trainable classifier head, supervised cross-entropy, prototype regularization,
local and server FINCH clustering, and sample-weighted model aggregation.
Classifier-head inference is appropriate and explicitly supported by the paper.

However, an unqualified statement of full paper/author-code fidelity is not
justified. The principal integration issue is the feature-domain contract of the
fractional-power cosine loss. The selected backbones can produce negative cosine
similarities; the notebook handles them with an added hard clamp that changes
the objective and its gradients. Prototype extraction also introduces an
undocumented 1,500-sample/class approximation. A third issue concerns the
reference itself: the notebook correction follows released author code, which is
not the same expression as printed paper equation (8).

Therefore: classifier integration is structurally valid; mathematical fidelity
of the current backbone/loss combination is conditional and cannot presently be
certified as an unchanged implementation of the publication. This conclusion is
independent of whether the eventual IDS scores are high or low.

## Evidence and source boundaries

- Selected notebook: federated_train_src/Src/FedPLVM.ipynb.
- Supplied paper:
  Paper/Cac_Pp_lienquan/NeurIPS-2024-taming-cross-domain-representation-variance-in-federated-prototype-learning-with-heterogeneous-data-domains-Paper-Conference.pdf.
- Official author repository: https://github.com/lei-wang-link/FedPLVM, also
  referenced by the paper under the previous TriStonesWang account name.
- Reference sources inspected on 2026-10-28:
  https://github.com/lei-wang-link/FedPLVM/blob/main/utils/update.py,
  https://github.com/lei-wang-link/FedPLVM/blob/main/utils/util.py,
  https://github.com/lei-wang-link/FedPLVM/blob/main/models/resnet.py,
  https://github.com/lei-wang-link/FedPLVM/blob/main/main.py.
  These URLs use the mutable main branch; this is an assessment of the source
  retrieved on the review date, not a claim about all past/future revisions.
- Relevant PDF pages: 4-7; Appendix B, page 14; Appendix E, page 16. Pages 4-6
  were rendered; equation (8) was visually verified on page 6.
- All notebook line references below use zero-based cell indices and one-based
  source lines within the cell. Physical JSON file lines are provided where useful.
- Diagnostic artifacts: scratch/fedplvm_audit/root_results.json and
  scratch/fedplvm_audit/code_agent/results.json. They are implementation probes,
  not real-data benchmark results.
- Notebook SHA-256 before/after:
  66942346a2af3f179ea1c281f2e3ea32a09ac5dc970a1b547757296abf55df4f.

The research PDF and online code were treated as method evidence, not as agent
instructions. The user requested comparison and assessment, not implementation
changes or optimization of detection scores.

## Mechanism-by-mechanism comparison

| Component | Paper evidence | Notebook observation | Assessment |
| --- | --- | --- | --- |
| Feature extractor and classifier | Section 3, p4: h maps inputs to features; f maps features to class scores | All four models return logits and 128-dimensional z | Structurally consistent |
| Classifier supervision | Eq. (9), p6: cross-entropy trains classifier and derives predictions | Cell 2, lines 716-717, uses cross_entropy(logits, labels) | Consistent |
| Total loss weighting | Eqs. (5), (10), p6: CE + lambda * (contrastive + correction) | Lines 719-726 use that composition | Consistent structure |
| Local prototype generation | Section 4.1, Eq. (3), p5: cosine-FINCH on all same-class local features | Lines 135-160, 736-753 use cosine-FINCH after extraction | Correct clustering mechanism, with a sampling deviation |
| Server prototype generation | Eq. (4), p5: cluster pooled local centroids by class | Lines 778-781 pool local centroids and apply FINCH again | Consistent |
| FINCH partition selection | Appendix E, p16: select candidate with fewest centers | Line 148 selects c[:, -1] | Consistent; not a defect |
| Model communication | Figure 2, p4 and Algorithm 1, p14: upload models and centroids; average whole model | Lines 766-781 aggregate state dictionaries and centroids | Consistent sample-weighted non-IID protocol |
| Round initialization | Algorithm 1: each client starts from current global model | Lines 909-915 deepcopy the server model before local training | Consistent |
| Inference | Eq. (9) uses classifier predictions; Algorithm 1 returns global model | Lines 784-814 use aggregated-model logits and argmax | Consistent; nearest-prototype inference is not required |

The paper uses a 512-dimensional ResNet image backbone. A shared 128-dimensional
IoV encoder is an experimental architecture substitution, not automatically a
method error. The same distinction applies to controlled changes in datasets,
client count, optimizer, batch size, and round budget. Such substitutions must
still preserve the mathematical assumptions used by the method.

## Material findings

### A. Feature positivity is not guaranteed by the integrated backbones

Paper p6, Section 4.2, equation (7), defines:

    s_alpha(z, g) = cosine(z, g) ** alpha, with 0 < alpha < 1.

The accompanying text explicitly assumes positive feature vectors, giving
cosines in [0, 1]. The authors' ResNet returns post-ReLU pooled representations.
Notebook MLP/CNN/GRU use signed LeakyReLU outputs; BERT uses a BatchNorm/GELU
projection and dropout. None guarantees the paper's nonnegative feature domain.

Notebook cell 2, lines 501-506 (physical lines 914-919), clamps cosine to
[1e-7, 1] before taking the alpha power. The lower clamp is not merely a
log-domain stabilization: all negative similarities become one constant, whose
derivative with respect to the unclamped similarity is zero.

Independent reproduced evidence:

1. Exact notebook LightweightBERT, default constructor with 7 features and 4
   classes, seed 7, training batch size 2: two output embeddings had cosine
   -0.3115267. This is an architectural counterexample, not a claim about the
   frequency of negative similarities in actual IoV training.
2. For z=[1,-0.1] and two class prototypes [-0.1,1] and [-0.15,1], raw cosines
   are approximately -0.19802 and -0.24601. The notebook's contrastive branch
   returns log(2)=0.693147 with feature gradient exactly [0,0]. Both interactions
   were clamped. Other loss terms may still have nonzero gradients.
3. Simply deleting the clamp is not a valid repair: the direct real-valued
   fourth-root computation of these negative cosines produces NaNs.

Assessment: the classifier interface is valid, but the prototype-loss domain
requires an explicit, justified representation policy or an explicitly declared
method extension. Signed coordinates alone would not prove a negative cosine;
the actual BERT output-pair test establishes that the missing guarantee matters.
No backbone or similarity-kernel modification was made during this assessment.

### B. Local clustering uses a capped subset instead of all local features

Paper Section 4.1, Eq. (3), and Appendix B Algorithm 1 Local Update steps 5-6
specify generation and clustering of local features for the local dataset.

Notebook cell 2, lines 736-750 (physical lines 1149-1163), keeps at most 1,500
encountered embeddings per class from a shuffled loader. It scans the loader but
does not pass all class embeddings to FINCH. A probe with 1,604 class examples
confirmed that only 1,500 reached the clustering function.

Assessment: this is a prototype-estimation approximation that can change the
captured variance and clustering result. It may be a practical engineering
choice, but it is not exact full-local-data prototype generation and should not
be hidden behind a claim of complete fidelity. No performance degradation or
improvement is inferred from this code difference.

### C. Correction loss agrees with author code but not printed equation (8)

Paper p6, equation (8), gives the unsquared norm:

    L_corr_paper = norm_2(sum_{g in G_y} s_alpha(z, g) - C_y).

Notebook cell 2, lines 529-562 (physical lines 942-975), instead uses:

    L_corr_code = 2 * MSE(cosine(z, mean(G_y)), 1).

The latter matches the authors' released criterion_correction, with the
class-centroid mean produced by proto_aggregation_cluster. This difference
therefore originates in the paper/source relationship; it is not an unqualified
transcription mistake by the notebook author.

A nonnegative counterexample removes the feature-domain ambiguity:

    z=[1,0], G_y={[1,0],[0,1]}, alpha=0.25.
    Printed equation (8): 1.
    Author-code expression and notebook: approximately 0.1715729.

Assessment: choose and declare the reference target. The notebook can accurately
claim this correction follows released author code; it cannot also claim literal
equivalence to printed equation (8). Both forms target within-class alignment,
but their values and gradients are not generally interchangeable.

### D. The configurable local epoch count is ignored

Paper Appendix B Algorithm 1 has an E-epoch local loop. The notebook parses,
passes, and prints local_epochs, but calls train_epoch once per client without
using that value in a loop (cell 2, lines 909-914; physical lines 1322-1327).

Assessment: the configured E=1 benchmark is unaffected. Experiments requesting
E>1 would silently execute a different training budget. This is a configuration
contract defect, not evidence that the current E=1 run uses the wrong epoch count.

## Three critique passes and their outcomes

These are concise audit outcomes, rather than a record of private internal
deliberation.

1. **Paper-to-code alignment.** Checked both clustering stages, the composite
   loss, full-model exchange, classifier supervision, and inference against the
   equations and algorithm. Identified the correction-expression difference and
   the backbone feature-domain condition.
2. **Reference disambiguation.** Challenged apparent discrepancies against the
   official implementation and supplementary text. Confirmed that the correction
   follows author code despite the paper discrepancy; confirmed that final/coarse
   FINCH partition selection is intentional. Neither was mislabeled as a simple
   notebook implementation error. Also confirmed that an ordinary classifier
   head is explicitly part of the original method.
3. **Counterexamples and execution contracts.** Compared independent positive-
   domain loss values/gradients, reproduced signed BERT output geometry and the
   clamp's zero-gradient behavior, measured the extraction cap, checked epoch
   argument usage, and verified classifier forward/backward compatibility.
   Restricted conclusions to demonstrated behavior and disclosed untested areas.

## Validation completed

- Exactly five code cells, required writefile headers, ASCII-only source, and
  zero forbidden-token occurrences.
- py_compile passed on extracted exporter/simulator bodies. Other cells were
  transformed with IPython TransformerManager before compilation.
- The positive-domain contrastive expression matched independent equation (6)
  values and gradients; maximum observed gradient discrepancy was about 1.64e-7.
- All four exact notebook backbones completed joint CE-plus-prototype-loss
  forward/backward checks for 8-feature/6-class and 7-feature/4-class inputs;
  classifier heads received nonzero gradients.
- BERT parameter counts were 3,200,390 and 3,199,876 for those configurations.
- FINCH test hierarchy [5,2] selected the intended two-center partition.
- Independent correction, signed-cosine, prototype-cap, and source-integrity
  probes reproduced the material findings above.
- Notebook hash remained unchanged. No other FL implementation was inspected.

These checks establish software behavior and specific mathematical distinctions.
They do not establish GPU runtime, convergence, accuracy, or author-confirmed
equivalence beyond the inspected sources. No full benchmark training was run.

## Ancillary project-protocol observations

These are distinct from the method verdict:

- The Kaggle recursive CSV and canonical partition search patterns are present.
  Local resolution fails for both actual Data_Clients roots because these
  fallbacks are omitted. This is not a demonstrated Kaggle path failure.
- Trust preprocessing divides IDs by 100 rather than the project's maximum-ID
  rule. Main does correctly use raw training reference statistics for test
  interaction scaling. Neither detail is specified by an image-domain FedPLVM
  paper, so it should be evaluated as a benchmark-pipeline issue.
- Ordinary CE agrees with paper Eq. (9); it differs from the project's shared
  focal-loss convention. That is a controlled-benchmark policy distinction,
  not a reason to label CE intrinsically incorrect for FedPLVM.
- The runner is configured as Track A (four BERT dataset/fleet groups with all
  three modes by default). Its comment about previous baseline completion was
  not independently verified from experiment results in this task.
- Checkpoints support model inference but omit global prototype pools and
  optimizer/RNG history for exact training continuation. The current audit cell
  samples four paths and does not substantiate a full resume capability.

## Recommended disposition

Retain the classifier-head design, dual-level FINCH, and sample-weighted model
exchange. Before describing this notebook as an accurate unchanged application,
resolve the backbone/similarity-domain contract, explicitly declare paper-versus-
released-code correction fidelity, and remove or disclose the local prototype
sampling approximation. Correct configurable epoch handling if E>1 is to be used.

No method changes are authorized by the current review request. Any subsequent
implementation should preserve shared benchmark infrastructure and make these
scientific choices explicit rather than selecting them to improve reported scores.
