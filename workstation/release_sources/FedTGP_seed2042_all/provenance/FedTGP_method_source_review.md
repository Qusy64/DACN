# FedTGP method and source review

Date: 2026-10-29 (Asia/Saigon).

## Conclusion

FedTGP is structurally compatible with the project's LightweightBERT feature
extractor and classifier head. Classifier training is part of the original
method. Native inference, however, uses the nearest learned global prototype.
Client models remain private and persistent; no averaging or redistribution of
client model parameters belongs in this method.

The selected directory is an author-source reference, not a ready-to-run IoV
benchmark. Its essential server generator and margin-augmented contrastive loss
match the paper's structure. It also contains a confirmed stale-prototype update
defect, differences from printed equations, and execution/reporting behavior
that must be addressed or disclosed in a future adaptation. These findings are
independent of accuracy or F1.

No production source or notebook was changed. No Kaggle, GPU, or full benchmark
training was performed. Only audit artifacts and project memory were written.

## Scope and evidence

The user explicitly selected FedTGP and requested analysis of the paper and
`federated_train_src/FedTGP`. This authorizes the method switch from FedPLVM;
it does not certify completion of earlier experiments or request a new notebook.
Track A/B remains undetermined because prior FedTGP classifier benchmark
evidence was not supplied or inspected.

Sources:

- Paper: `Paper/Cac_Pp_lienquan/FedTGP.pdf`, 9 PDF pages, published AAAI 2024,
  printed pages 16768-16776. Method pages 3-5 were read; complete pages 4-5
  were rendered and visually checked for equations and Algorithm 1.
  SHA-256: `4a6d9f805e2a68a5aa571c7b08482d023a6ada9af0eb98c52c5fee391c58af54`.
- Publication: <https://ojs.aaai.org/index.php/AAAI/article/view/29617>.
- Local repository remote: <https://github.com/TsingZ0/FedTGP>.
  Local HEAD: `c77cbbb31eb30d13066cd11f7f4a2e732aeaae24`.
  The working tree was clean before and after review.
- Pinned client source:
  <https://github.com/TsingZ0/FedTGP/blob/c77cbbb31eb30d13066cd11f7f4a2e732aeaae24/system/flcore/clients/clienttgp.py>.
- Pinned server source:
  <https://github.com/TsingZ0/FedTGP/blob/c77cbbb31eb30d13066cd11f7f4a2e732aeaae24/system/flcore/servers/servertgp.py>.
- The similarly named `[AAAI] FedTGP.pdf` inside the source repository is a
  37-page slide deck, not the 9-page research paper. It was not substituted
  for the paper when checking equations.

All line numbers below refer to the unchanged local Python files and are
one-based. Source-derived observations, printed-paper claims, and proposed
adaptation choices are distinguished explicitly.

## The method

Paper page 3, Problem Statement / Eqs. (1)-(2), defines a private feature
extractor and classifier for each client. All clients share a common feature
dimension and class interpretation, while their model architectures can differ.
A local class prototype is the mean embedding of that client's examples of
the class.

Paper page 4, Figure 3 and Trainable Global Prototypes, introduces one trainable
vector per class plus a shared FC-ReLU-FC processing network on the server.
Their outputs are the global prototypes. The server learns these prototypes
using the uploaded client/class prototypes as labeled examples.

For an uploaded prototype p with class y, the server distance to global
prototype g_c is d_c = ||p-g_c||_2. Eqs. (7)/(10) are cross-entropy on logits
`-d_c - delta * 1[c=y]`: the positive-class distance receives the margin.
This is unsquared Euclidean distance, not cosine similarity or squared-distance
logits. Every global class prototype participates in the denominator.

Algorithm 1, page 4, orders the operations as: select clients; send global
prototypes; train private client models; calculate their current class means;
upload these means; calculate the adaptive margin; train server prototypes.
Only prototypes are exchanged. Class means across clients are used to estimate
the margin; they do not replace the individual uploaded prototypes used to
train the server generator.

Page 5, immediately after Eq. (11), states that inference assigns an input to
its closest global prototype. Thus the trained head provides supervised
gradients locally, while native test decisions use feature/prototype distance.
The source's MSE-based nearest-prototype decision has the same ordering as
Euclidean distance because every prototype has the same dimension.

## Paper-to-source comparison

| Component | Observed implementation | Assessment |
| --- | --- | --- |
| Private client models | `clienttgp.py:21-58`; no model aggregation in the active server path | Matches the communication design |
| Local classifier | `base(x)` followed by `head(rep)` and CE, plus prototype MSE | Valid native classifier training; local regularizer qualification below |
| Local prototype means | `clienttgp.py:67-88,156-170` | Mean operation correct; model timing and loader omit current/full-data embeddings |
| Server training examples | `servertgp.py:95-100,124-141` | Retains every uploaded client/class prototype; correct |
| Prototype generator | `servertgp.py:171-192` | Class embedding plus FC-ReLU-FC; correct structure |
| Contrastive loss | `servertgp.py:132-141` | Matches Eq. (10) for a given scalar margin; numerical edge cases below |
| Adaptive margin | `servertgp.py:103-115,139` | Differs from literal printed Eq. (9) |
| Prediction | `clienttgp.py:90-120` | Nearest global prototype; correct native rule |

### Confirmed defect: prototypes use the pre-update model

`clienttgp.py:60` calls `collect_protos()` before line 61 saves the trained
model. Collection reloads the previously saved model at line 69. `load_item`
is a real disk `torch.load` (`clientbase.py:151-156`), not a shared in-memory
reference. Consequently, the uploaded means describe the model before the
current local training update. This contradicts Algorithm 1, lines 5-7.

An isolated CPU probe executed the unchanged client methods with actual disk
serialization. Training changed extractor weights. Uploaded means exactly
equaled pre-training means and differed from post-training means, with maximum
coordinate difference 0.014861591. This is an execution defect, rather than a
judgment about benchmark performance.

Proposed correction in a later authorized implementation: collect from the
trained in-memory model, or save that model before the collection reload.

### Upstream discrepancy: adaptive margin

Printed Eq. (9), page 4, uses one scalar:

```text
Q_c = unweighted mean of received client prototypes of class c
delta_paper = min(max_{c != j} ||Q_c-Q_j||_2, tau)
```

Released source instead computes:

```text
gap_c = min_{j != c} ||Q_c-Q_j||_2
delta_source = min(max_c gap_c, margin_threshold)
```

For centers [0,1,3] and threshold 100, the printed formula gives 3 while the
released formula gives 2. They agree in some cases, including two classes,
but are not generally equivalent. The paper's prose about class margins and
the released implementation do not resolve this into one unambiguous target.
This is a paper-versus-author-code discrepancy, not a mistake introduced by
the user's repository. Any adaptation must identify which definition it uses.
The released code uses a single scalar; inventing separate per-class margins
would introduce another method variant.

### Upstream convention: local MSE regularization

Eq. (11), page 5, writes a class-averaged Euclidean distance between each local
class prototype and its learned global prototype. `clienttgp.py:46-54` instead
uses elementwise sample-level MSE between embeddings and their class's global
prototype. Its comment explicitly follows the inherited official FedProto MSE
implementation. These regularizers differ in squaring, normalization, and
sample/class weighting; their numerical lambda settings cannot simply be
equated.

The paper lists lambda=0.1. `main.py:199` defaults to 1.0, while the provided
`run_me.sh` uses 10. An author-code reproduction can legitimately retain the
released convention if it is documented; it should not be described as literal
implementation of every printed equation.

## Classifier integration for this project

LightweightBERT is compatible in principle. A canonical 128-dimensional feature
output and its supervised classification head can satisfy FedTGP's interface.
Euclidean distances accept signed features; no fractional-power cosine-domain
restriction is present. Using the same backbone architecture on all clients
is a homogeneous special case of a method that supports heterogeneous models.

The specification is silent on this detail: the paper provides no IDS-specific
preprocessing, temporal-window policy, LightweightBERT configuration, or
optimal IoV hyperparameters. The user's canonical benchmark defines those
choices. Feature dimension 128 replaces the original paper's default 512 and
must be recorded as a controlled benchmark setting.

For native methodology, retain all clients' private model states across rounds,
exchange prototypes, and evaluate each client's feature extractor with nearest
global prototypes. Head argmax can be a separately labeled evaluation variant;
it is not the paper's stated default. Averaging BERT client weights to fabricate
a single global model would alter the core communication method.

The selected source has vision model-family dispatch in `main.py:32-123` and
no LightweightBERT implementation. This review did not integrate or execute
the project's actual BERT. Synthetic signed 128-dimensional prototype checks
support mathematical compatibility, not an end-to-end classifier certification.

## Execution and benchmark integration

- **Data layout:** `utils/data_utils.py:6-23` expects per-client
  `../dataset/{dataset}/{train|test}/{id}.npz`. Only Cifar10 statistics are
  present locally. There is no IoV CSV/window/Dirichlet resolver in this source,
  and `federated_train_src/Src/FedTGP.ipynb` does not currently exist.
- **Tail samples and small clients:** `clientbase.py:51` uses `drop_last=True`
  for both local training and collection. Collection consequently excludes
  tails and all data from clients smaller than a batch. A 3-example/batch-4
  fixture yielded zero batches. Empty received prototype sets are not handled
  robustly by server training. A later adaptation should use a collection
  loader that covers every available sample and the canonical small-batch
  policy for training.
- **Distance numerics:** `servertgp.py:132-136` expands squared norms and then
  takes an unguarded square root. A synthetic exact-coincidence case produced
  finite CE but NaN gradients; float32 cancellation also produced negative
  squared distances. These are reproduced edge cases, not observed failures
  in an IoV experiment. A stable Euclidean-distance operation should preserve
  the unsquared-distance method in a later implementation.
- **PyTorch serialization:** full model objects are saved, and `load_item`
  calls bare `torch.load` (`clientbase.py:146-156`). A newly created local
  full-module fixture failed with UnpicklingError under installed
  PyTorch 2.12.1+cpu. PyTorch's documented default since 2.6 is weights-only
  loading when no pickle_module is supplied:
  <https://docs.pytorch.org/docs/2.12/notes/serialization.html#torch-load-with-weights-only-true>.
  No claim is made about the user's current Kaggle runtime version. The stale
  prototype probe used explicit full-object loading only for its newly created,
  trusted fixtures; the separate compatibility check retained the bare default.
- **Round semantics:** `servertgp.py:54-72` evaluates before updating within
  `range(global_rounds+1)`. With T=2 and eval_gap=1, evaluated states are after
  0,1,2 updates, but 3 updates execute. The last evaluation therefore represents
  T updates, while the final in-memory/disk state receives an extra update.
  These states must be aligned with round checkpoints in the project adapter.
- **Results:** source reports maximum accuracy across rounds
  (`servertgp.py:80-83`, `result_utils.py:6-14`). The paper also selected peak
  rounds, but the user's final-round-only protocol overrides this experimental
  choice. The current source does not produce the seven-metric JSON/Excel
  reports or per-round checkpoints required by this project.
- **Persistence:** default temporary model/prototype files are deleted after
  HDF5 results are saved (`serverbase.py:143-164`). Saving client and generator
  state for final auditing or future resumption needs explicit handling in a
  later adapter; this source is not a round-checkpoint resume implementation.
- **Cost settings:** paper page 5 uses server epochs S=100; the launcher also
  sets 100, while the CLI default is 1000. Server work uses only client/class
  prototypes, but still adds optimizer steps every round. No Kaggle timing
  or total-duration estimate was measured.

The source's best-round reporting, image dataset splits, and original
1000-round experiment are experimental settings to adapt to the user's
benchmark. They are not grounds for changing the user's fixed T=10/30 or
re-splitting test data.

## Validation and limitations

- All 15 Python files under the selected `system` directory compiled via
  `py_compile`; bytecode was directed to audit scratch rather than source.
  Syntax compilation does not establish full execution correctness.
- Independent Eq. (10) evaluation using direct Euclidean norms matched the
  released matrix-form mean loss: 3.321003447711855. Maximum gradient
  difference was 4.16e-17. The printed summed objective was divided by the
  number of uploaded prototypes to match PyTorch mean CE.
- The independent three-center margin counterexample reproduced the 3-versus-2
  discrepancy. This passed as a counterexample test, not as equivalence.
- The exact source generator produced finite losses and gradients on signed
  128-dimensional synthetic prototypes for 4 and 6 classes. Its parameter
  counts were 33,536 and 33,792 respectively; these are server parameters,
  not changes to the client's canonical backbone budget.
- Equal weighting of received client prototypes when estimating class centers
  was checked directly against the source function.
- Stale prototype collection, default serialization incompatibility, dropped
  small-client batches, and distance numerical edge cases were probed separately.
- SHA-256 manifests for all 23 non-Git source-repository files matched before
  and after the review. `git status --short` remained empty.
- No real dataset training, full module/import integration, BERT client run,
  Kaggle/GPU execution, or benchmark result verification was performed.

Audit evidence: `scratch/fedtgp_audit/root_results.json`, `verify_core.py`,
`source_hashes_before.json`, `source_agent/probe.py`, `source_agent/results.json`,
and `paper_agent/findings.md`.

## Proposed next implementation scope

Create a separate FedTGP benchmark notebook only when requested. Reuse canonical
data/model/reporting infrastructure, preserve private client models and native
prototype inference, correct post-training prototype collection, and disclose
the chosen paper/author-code margin and local-regularizer conventions. Keep
numerically stable unsquared Euclidean loss, final-round reporting, complete
checkpoint state, and small-client behavior explicit. Then exercise at least
two synthetic rounds and a short Kaggle run before a full suite. Track A/B
requires evidence or a user decision before setting runner coverage.
