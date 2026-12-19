# FedMRL method and Kaggle notebook implementation

Date: 2026-10-29 (Asia/Saigon).

## Outcome and authorization

The user explicitly selected FedMRL, authorized reading its paper and source,
and requested `federated_train_src/Src/FedMRL.ipynb` with StandardMLP,
Standard1DCNN, StandardGRU, and LightweightBERT. The notebook is implemented as
Track B: 16 model/dataset/fleet groups, each containing all three Dirichlet
splits, for 48 configurations. No earlier method is marked benchmark-complete
by this switch. No earlier method notebook or original FedMRL source was edited.

The implementation preserves the paper's independent-head, representation-fusion
method and default mix-large inference. Original image architectures are replaced
by the user's fixed numeric IoV backbones. These adaptations are identified below;
this is not a claim to reproduce the original CIFAR results or architecture set.

## Sources reviewed

- `Paper/Cac_Pp_lienquan/FedMRL.pdf`, 24 pages: Sections 3.1-3.2, Eqs. (2)-(10),
  Section 5.1, Algorithm 1 in Appendix A, and Appendix C.3 / D. Full method pages
  4-5, algorithm page 14, and inference/limitations page 18 were rendered and
  visually checked across the reviews.
- Official publication:
  <https://proceedings.neurips.cc/paper_files/paper/2024/hash/7a9ee756fb71d401bcb5230db02c11db-Abstract-Conference.html>.
- Official source checkout: `federated_train_src/FedMRL`, remote
  <https://github.com/LipingYi/FedMRL>, commit
  `8b90f41e973ef0977f185510c8f0b7a2c778647a`.
- Relevant source: `experiments/FLHetero/FedMRL_homo.py`,
  `FedMRL_hetero.py`, `Models/CNNs.py`, and node/data setup. The README identifies
  the two scripts as the model-homogeneous and heterogeneous experiments.

Read-only paper/source reviews are saved in
`scratch/fedmrl_implementation/paper_review/findings.md` and
`source_review/findings.md`.

## Core method implemented

For client k, G is the shared homogeneous small model, F_k is the private
backbone, and P_k is a private affine representation projector.

```text
small = G.extract_features(x)                     # d1 = 100
large = F_k.extract_features(x)                   # d2 = 128
fused = P_k(concat(small, large))                 # 128
coarse = fused[:, :100]                          # nested prefix, not a second projection
small_logits = G.head(coarse)
private_logits = F_k.head(fused)
local_loss = CE(small_logits, y) + CE(private_logits, y)
```

This follows Eqs. (2)-(9). Both losses backpropagate through both extractors and
the projector; each head is trained by its own branch. There is no detached
teacher, KL distillation, contrastive loss, or prototype exchange. Equal branch
weights and equal learning rates follow the paper's defaults. The projector is
one affine layer with no activation, as in Section 5.1 and the released class.

At the start of each local round, the entire current global G is broadcast.
Each client trains its received G together with its persistent F_k and P_k.
Only a cloned G state is returned for sample-weighted server aggregation, using
local training-window counts. F_k and P_k are never averaged or redistributed.
The canonical aggregation includes the complete G state, including its head.

Default inference is mix-large: both feature extractors, P_k, and F_k.head.
The G head is not used for prediction. This is explicitly supported by the
main-text inference statement and Appendix C.3, pages 17-18.

The released scripts evaluate a client's updated combination before global
aggregation, using its locally trained G. The notebook aggregates G on the server
and then evaluates retained client combinations without rebroadcasting the new
global state. That preserves the same local prediction state. The next global
broadcast occurs at the next local-training call. Final model restoration must
therefore include the saved local G, not silently replace it by aggregated G.

## Paper/source qualifications

| Observation | Implementation decision |
| --- | --- |
| Paper Eqs. (6)-(10) and the heterogeneous script use separate small/private heads; the homogeneous script additionally assigns head-prefix `.data` | Use independent heads, consistent with the paper and heterogeneous script. Appendix D describes a single-header MRL-E extension as future work |
| Source upload cache stores un-cloned `state_dict()` tensors while reusing one model object | Clone each uploaded small state, preventing later client updates from overwriting earlier uploads |
| Source model API recomputes each backbone for externally supplied classifier features | Extract each backbone once, then apply the heads directly; an actual-source probe confirmed identical logits and joint gradients |
| Optimizer instances can carry momentum between different client identities | Reset SGD state for every client/round; no cross-client optimizer-state transfer |
| Source aggregation weights use train/validation/test sample totals | Use canonical training-window counts; held-out data do not determine model weights |
| Source evaluation does not explicitly put every component in eval mode | Set G, F_k and P_k to eval mode for the canonical BN/dropout backbones |
| Original scripts contain hardcoded CUDA3, an integer-typed fractional argument and debugging/redundant-graph overhead | Use ordinary available CUDA/CPU selection, fixed full benchmark participation, and one backward pass |
| Algorithm 1's displayed round-index range is inconsistent with exact T-round benchmark notation | Execute exactly rounds 1 through T, consistent with the source's T updates and the user's final-round policy |

These decisions avoid copying execution defects into the benchmark. They are
documented separately from the selected mathematical target.

## IoV architecture and experiment adaptations

All four private backbone classes are unchanged canonical copies with 128-D
features. In particular, the existing LightweightBERT remains the continuous
16-frame, four-layer/256-hidden/four-head/FF1024 benchmark adaptation; no new
MLM or tokenization pipeline is introduced.

The additional auxiliary architecture is method-specific. The specification is
silent on this detail: the paper defines image CNN auxiliary models, not an IoV
numeric-input model. The notebook derives G from the canonical StandardMLP
pattern, changing only its last feature layer, corresponding BN width, and head
to d1=100. The four private backbone definitions are not changed. The value 100
is used by the author's homogeneous script and appears in the paper's dimension
search; d1=100 satisfies the required d1 <= d2=128. The projector is Linear(228,128).

For CIC, the additional G has 126,346 parameters and the projector has 29,312.
For example, a private MLP client has 133,766 backbone/head parameters and
289,424 parameters including the FedMRL auxiliary model and projector. Backbone
budgets and method overhead must be reported separately. The small model is only
slightly smaller than the private MLP; original-paper communication or compute
savings must not be assumed for these substituted architectures.

Defaults: SGD lr=0.01 for all three components, momentum=0.9, weight_decay=0.001,
separate gradient clipping at norm 50, equal CE weights 1, local_epochs=1,
batch_size=512. Learning rate and batch/epoch choices are supported by Section
5.1; momentum/decay/clipping follow released code. Momentum persistence across
rounds is not specified by the paper; the reset policy is explicit.

Full participation is used for the controlled benchmark. The paper's original
N=100 experiment selected 10 percent each round, so this notebook does not claim
to reproduce that participation schedule. Each runner group uses one fixed
private backbone across its clients, rather than mixing architectures within
the group. This is the requested backbone benchmark; FedMRL supports such a
homogeneous special case. Client and server implementations also accept mixed
private architectures sharing the configured feature interface.

Input schemas, labels, temporal order, preprocessing, window size 16, train
strides 4/2 and test stride 1 follow the user's canonical pipeline. Trust scaling
uses the raw training reference and max-ID implementation from FedAvg. No test
data fit transforms. Rounds are CIC=10 and Trust=30, K=10/100, with alpha modes
0.5, 0.1 and 0.01. The full shared test set is evaluated for each nonempty client;
the final scalar metrics are means of client metrics, not ensemble predictions.
This is the canonical benchmark evaluation substitution for per-client paper
test sets and can be expensive for K100 BERT.

## Kaggle structure and shared reuse

The notebook contains exactly five code cells:

1. FedPLVM-style recursive `/kaggle/input/` presence audit, shared status text and
   formatting, with only method/paper identifiers substituted.
2. `%%writefile /kaggle/working/export_reports.py` using the established final-only
   exporter, BERT support, seven metrics, Segoe UI and the same worksheets.
3. `%%writefile /kaggle/working/fedmrl.py`, the complete standalone simulator.
4. The same indexed `STARTING TRIAL [i/N]` runner, unbuffered Python execution,
   multiline CLI arguments, suite-end export and workbook listing.
5. Simple final checkpoint inspection only: presence, loading, nonempty tensor
   state, final round and macro-F1. No reconstruction/prototype/JSON deep audit.

There are no account-specific Kaggle mount paths. The resolver is the literal
user-supplied universal implementation, including local fallbacks. Canonical
partition wildcard fallback is retained. The three private baselines, metrics
and window slicing originate in the canonical references; BERT comes verbatim
from its existing centralized module. The only dataset-class compatibility
change is pandas' supported integer-dtype predicate. Detailed provenance is in
`scratch/fedmrl_implementation/shared/provenance.json`.

Canonical fleet metrics, round-history tracking, CPU server-state checkpoint
copies, 80-character banners and common progress structure are reused. Only
the FedMRL prediction path and method-specific fields differ.

## Checkpoints

Every round preserves round, method, model_name, dataset, mode, num_clients,
model_state_dict, eval_metrics, and class_names. model_state_dict is the actual
aggregated auxiliary G, marked as state_representation=`shared_auxiliary_model`.
It is not an averaged private backbone or sufficient standalone mix-large model.

Each configuration also retains `client_models_latest.pt`, containing every
private F_k, locally trained G_k and projector P_k state for the latest round.
Historical server files preserve the global trajectory and metrics, but do not
reconstruct historical personalized states. This avoids storing 100 BERT client
models in every round file. Pair bundles only with equal-round server metadata.
There is no automatic resume or stored optimizer/RNG continuation contract.

## Verification and limits

71 root validation records passed, plus 23 independent shared-review checks.
An independent method review and additional CPU fixture found no blocking
implementation issue for the selected target.

Evidence includes:

- Exactly five code cells, writefile headers/newlines, ASCII-only source and zero
  forbidden tracking tokens. All extracted cells compiled via py_compile; script
  headers alone were stripped, other cells used actual IPython transformation.
- Exact private backbone, metric, max-ID preprocessing, original resolver and
  documented window-class source comparisons; exact shared-cell templates.
- Actual transformed runner capture: all 16 groups, all three default modes,
  correct T10/30, valid CLI flags, common numbered output/export tail.
- Existing real local resolver presence for both datasets, and synthetic nested
  Kaggle-mount discovery at both K10/K100. Actual input-audit execution found
  four CSVs and 12 partition maps in the fixture.
- Independent tensor-level Eqs. (2)-(10) loss/gradient agreement; prefix-loss
  gradients reach both extractors/projector; independent head storage; feature
  extractors called once.
- Finite joint gradients across all four exact backbones on both dataset schemas,
  including both heads and the projector.
- Local_epochs=2, singleton tails, retained data counts, cloned upload isolation,
  empty clients, weighted G-only aggregation, preservation of private/local-small
  states, global-head-free inference, and no cross-client momentum transfer.
- Two-round K10 synthetic CPU simulations for every backbone on both schemas.
  Full F/local-G/projector and server state restoration reproduced fleet metrics.
  These deep checks ran in separate scripts, not in the fifth notebook cell.
- Fresh standalone BERT subprocesses on both synthetic schemas through all three
  modes, including wildcard partition fallback, final-only JSON and checkpoints.
- Actual simple fifth-cell inspection against four synthetic final checkpoints.
- The embedded exporter independently generated Overall/FedMRL/Confusion Matrix
  sheets with Segoe UI and BERT's seven final metrics; earlier F1=0.99 remained
  trajectory data while final F1=0.24 populated the final summary.
- All four inspected reference notebooks, the centralized BERT module and all
  non-Git original FedMRL source files retained their hashes.

No real-data training, live Kaggle filesystem access, GPU run, K100 GPU memory
test, complete 48-configuration benchmark, or runtime estimate was performed.
CPU fixture scores are validation artifacts and not comparative benchmark data.

Evidence: `scratch/fedmrl_implementation/validation_results.json`, `validate.py`,
`functional_fixture.log`, `CLI_ciciov.log`, `CLI_trustiov.log`,
`shared_review/results.json`, `source_review/new_implementation_review.json`,
`source_review/results.json`, and `reference_hashes.json`.

Generated synthetic checkpoint weights were removed after verification; reproducible scripts, fixture inputs, logs, JSON results and workbook evidence remain. `scratch/fedmrl_implementation/fixture_cleanup.json` records the scope and removed files.

Notebook SHA-256:
`65ce779721e509c4f25b23881d62d4ce84bba6118da4a2612a48ba1167d7492e`.

Attach the benchmark dataset on each Kaggle account, enable a GPU, and use the
new notebook source. Run audit/writefile cells before the selected runner
groups. The runner is comment-editable; the full suite is not guaranteed to fit
one session. Local modifications do not update an already uploaded Kaggle copy.
