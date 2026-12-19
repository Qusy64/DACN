# FedTGP Kaggle notebook implementation

Date: 2026-10-29 (Asia/Saigon).

Latest update: shared Kaggle workflow was compared with FedPLVM and standardized
at the user's explicit request. The first cell now uses recursive
`/kaggle/input/` discovery, including the supplied nested mount. Shared audit,
exporter, runner and progress output follow the inspected reference templates;
all non-print simulator AST remains unchanged. Current details and verification
supersede the original shared-cell descriptions below:
`FedTGP_shared_workflow_standardization.md`.

Current notebook SHA-256:
`fa43908a30aaff57efe5dda8922eddc5bc594e4a5c51861fc4d73d040167c01a`.

## Fifth-cell correction after delivery

At the user's explicit request, only notebook cell 4 (the fifth cell) was
replaced with the inspected FedAvg checkpoint template. It retains canonical
banners and PASS/MISSING output, final-round paths and metrics, and basic
state-dictionary/final-round checks. The four sample paths cover the four
backbones, with the method/classifier substitutions stated in the validation
record. It does not regenerate prototypes, reconstruct models, inspect private
client bundles, or compare JSON and trajectory artifacts.

All other cells and notebook metadata are unchanged. Thirteen focused checks
passed, including the exact edit boundary, canonical output comparison,
IPython-aware compilation of all cells, synthetic checkpoint inspection and
missing-file output, and real local resolver checks for both datasets. No
training or Kaggle/GPU execution was performed for this correction.

Evidence: `scratch/fedtgp_checkpoint_cell_fix/validation_results.json` and
`fixture_output.txt`. The earlier descriptions of strict embedded final-audit
behavior below describe the original implementation and are superseded by this
section. Deep checks belong in separate validation scripts. The old one-time
`scratch/fedtgp_implementation/build_notebook.py` contains the superseded audit
template and must not be used to regenerate the corrected notebook.

Notebook SHA-256 immediately after the fifth-cell-only correction:
`d1e2f0cb5aef30d83b67a2eee4365791f113e16ef8171d64a306cfeccb10d6db`.

## Deliverable and scope

Created `federated_train_src/Src/FedTGP.ipynb` at the user's explicit request,
including StandardMLP, Standard1DCNN, StandardGRU, and LightweightBERT. No other
method notebook or author-source file was changed. This is Track B: 16
model/dataset/fleet groups with three Dirichlet splits each, 48 configurations.
No full benchmark results are claimed.

The paper/source analysis remains in `FedTGP_method_source_review.md`. This
implementation record supersedes that report's statement that no adapter exists.

## Scientific implementation target

The user explicitly selected the official author's sample-level MSE convention
in response to the Eq. (11) clarification on 2026-10-29. Local training is
cross-entropy on the private classifier head plus lambda times elementwise
sample MSE to the label's global prototype. This is a released-code training
reproduction, not literal full-client class-mean differentiation of Eq. (11).

The server follows printed Eq. (9): calculate an unweighted center of received
client prototypes for each observed class, take the maximum Euclidean distance
between distinct centers, and cap the scalar margin at tau. This deliberately
differs from the released code's maximum nearest-center gap. Eq. (10) uses
unsquared Euclidean distance, adds the margin to the true-class distance, and
applies cross-entropy to the negative distances. No cosine replacement, feature
clipping, or squared-distance server logits are introduced.

Paper references: `Paper/Cac_Pp_lienquan/FedTGP.pdf`, PDF pages 3-5, printed
pages 16770-16772; Eq. (2), Figure 3, Algorithm 1, Eqs. (9)-(11), and the
nearest-prototype inference paragraph following Eq. (11).
Author-code reference: `federated_train_src/FedTGP`, commit
`c77cbbb31eb30d13066cd11f7f4a2e732aeaae24`, especially
`system/flcore/clients/clienttgp.py:42-54` and
`system/flcore/servers/servertgp.py:120-155,171-192`.

Client models persist privately across rounds. No client parameter averaging or
server redistribution of client weights occurs. Algorithm 1 initializes and
broadcasts server prototypes before round one. Prototypes are extracted from
the updated in-memory client model after all local epochs, using every local
window, without the source repository's stale disk reload or dropped tails.
All uploaded client/class means are server training examples. Class centers
are used only for estimating the scalar margin; they do not replace those
examples or introduce client sample-count weights into server optimization.

The actual server model is a class embedding plus FC-ReLU-FC with 128 input,
hidden, and output dimensions. Native prediction uses each private client's
extractor and its nearest learned global prototype; head argmax is not the
reported prediction rule.

The paper does not specify the project's four IoV classifiers. They are
controlled benchmark substitutions, preserved from existing source rather
than claimed to be architectures from the FedTGP paper. In particular, the
existing LightweightBERT class is copied unchanged, with four transformer
layers, d_model=256, four heads, d_ff=1024, CLS pooling, and latent_dim=128.

## Canonical reuse and explicit exceptions

- StandardMLP, Standard1DCNN, StandardGRU, and the metrics function are verbatim
  copies of their inspected FedProto reference definitions.
- LightweightBERT is a verbatim copy of
  `centralized_train_src/models/lightweight_bert.py:27-141`. The designated
  three reference notebooks do not define this newer backbone.
- Trust preprocessing is the verbatim max-ID implementation from FedAvg,
  with the raw training dataframe supplied as the reference for both splits.
  Test data do not fit scaling or median statistics.
- The universal resolver is copied verbatim from the user's original section 6,
  including all Kaggle/local fallback locations. The partition-file wildcard
  fallback is retained exactly.
- The sliding-window class preserves canonical slicing and final-frame labels.
  Only its integer-dtype predicate is replaced by pandas' equivalent supported
  API so pandas 3 string extension dtypes do not raise TypeError.
- Fleet evaluation uses the canonical shared-global-test loop and full metric
  schema. Its docstring now accurately identifies the benchmark substitution
  for the original paper's per-client test sets. Only type/mathematical comments
  differ from the copied evaluation body.
- Canonical mean-client-loss tracking, round/train_loss/elapsed_s augmentation,
  history append, progress output, 80-character banners, and checkpoint keys
  are retained. Method-specific additions are separately named.
- The exporter retains the canonical worksheets, typography and metric layout.
  It includes BERT and selects final_metrics only. Unicode text is transliterated
  to ASCII, as required.

Engineering policies where the paper is silent:

- Singleton training batches use the existing BatchNorm layers' running
  statistics for that batch, then restore training mode. The canonical model
  architecture and all samples are preserved; dropout remains active.
- If fewer than two classes are observed among uploaded prototypes, the margin
  is zero. Missing classes have no measured class center. All global prototype
  outputs still participate in the server loss denominator.
- Private client models are offloaded to CPU outside training/evaluation. The
  canonical fleet evaluation itself is preserved. This does not change model
  communication or numerical precision.
- Distance computation uses direct differences and vector norms to avoid the
  released expanded-square/sqrt cancellation and zero-distance gradient issue.
- A summary is written after each completed split with the canonical final-only
  schema, so completed splits survive an interruption later in the group.

Source provenance and exact transformations are recorded in
`scratch/fedtgp_implementation/shared/provenance.json`.

## Kaggle layout and experiment coverage

All five cells are code:

1. CSV, partition, visualization, and GPU/environment audit against
   `/kaggle/input/iov-federated-benchmark-data/`.
2. `%%writefile /kaggle/working/export_reports.py`.
3. `%%writefile /kaggle/working/fedtgp.py`, a complete standalone script.
4. A comment-editable 16-entry experiment list invoking the script and exporter.
   Each entry covers all three canonical modes. Nonzero child-process exit codes
   stop the runner instead of silently continuing.
5. Final checkpoint audit, following only enabled runner entries and modes.

Defaults/runner: local SGD lr=0.01, E=1; author-MSE lambda=10 from run_me.sh;
server SGD lr=0.01, S=100, batch=10, margin threshold=100. Local batch=512,
latent_dim=128, the canonical input windows and benchmark T values are
controlled project settings. The runner uses CIC T=10 and train stride=4;
Trust T=30 and train stride=2; window=16 and test stride=1 for both; K=10/100;
and dirichlet_alpha_0.5/0.1/0.01 for every group.

All four models remain defined when entries are commented out. The final audit
uses the active entries, so disabled cases are not treated as missing outputs.

## Checkpoint representation and storage

Every `round_{r:02d}.pt` preserves the required keys: round, method, model_name,
dataset, mode, num_clients, model_state_dict, eval_metrics, class_names.
`model_state_dict` contains CPU clones of the actual server generator state.
The explicit state_representation is `server_prototype_generator`; no averaged
global classifier is fabricated.

Round files also contain global prototypes, server diagnostics, method settings,
and a reference to `client_models_latest.pt`. The latter stores every client's
private state dictionary for the latest completed round of that configuration.
It is overwritten each round and retained at the final round. The audit requires
its round and identity to match the final server checkpoint, strictly loads all
client and generator states, regenerates the saved global prototypes, checks
all configured trajectory files, and compares checkpoint metrics with JSON.

Earlier round files retain server/prototype/metric trajectories; they cannot
reconstruct historical private client models. Saving 100 BERT client states
in all 30 rounds would cost roughly 38.4 GB for one split. The latest-only
private bundle avoids that duplication while preserving final models.
No automatic session resume or exact interrupted-run continuation is implemented.

## Verification

51 root validation records passed. In addition, an independent shared review
passed 17 checks on reuse, coverage, and the actual embedded exporter. An
independent method review found no blocking defect in the selected combination
of printed-paper server margin and user-selected author-code local loss.

Root checks included:

- Exactly five code cells, required writefile headers/newlines, ASCII-only source,
  zero forbidden tracking tokens, and full 48-configuration runner coverage.
- All five extracted cells compiled using py_compile. Only writefile headers
  were stripped for script cells; other cells used IPython's actual input
  transformer. Required magics remain in the notebook.
- Exact source matching for all four model classes, preprocessing, metrics,
  and the original universal resolver.
- Real local CSV and partition resolution for both datasets. These were
  presence checks, not real-data training runs.
- Independent Eq. (10) values/gradients, Eq. (9) max-pairwise/threshold/degenerate
  cases, and finite gradients at exact Euclidean coincidence.
- Joint supervised/MSE gradients for all four backbones on 8-feature/6-class
  and 7-feature/4-class inputs; nonzero classifier-head gradients.
- Two-round K=10 synthetic CPU simulations for every backbone on both schemas,
  with saved checkpoints and strict model reloads.
- BERT through the actual main CSV/preprocessing/summary path on both schemas
  and all three splits, including the partition wildcard fallback.
- Execution of the actual final-audit cell against six synthetic final BERT
  checkpoints. An additional negative test confirmed that a head-only incomplete
  backbone state is rejected by strict loading.
- Post-update prototype equivalence to explicit updated-model means, all five
  windows retained with a singleton tail, and local_epochs=2 exercised.
- Both embedded Excel exports produced Overall/FedTGP/Confusion Matrix sheets
  with Segoe UI. The independent exporter fixture confirmed earlier F1=0.99
  cannot replace final F1=0.24 in final summaries.
- Fresh standalone Python subprocesses ran BERT for two CPU rounds on both
  schemas using the actual resolver against synthetic canonical directory trees.
- All three canonical notebook hashes remained unchanged.

Synthetic training fixtures used server_epochs=2 to keep checks small; production
defaults remain 100. No real-data learning, full suite, K=100 GPU memory test,
Kaggle execution, or Kaggle runtime measurement was performed. The final edits
after the 46 main checks only corrected evaluation documentation and strengthened
audit coverage; executable simulator AST equality was verified for the
documentation change, and all cells were recompiled.

Evidence: `scratch/fedtgp_implementation/validation_results.json`,
`validate.py`, `validate_boundaries.py`, `fixture_run.log`,
`standalone_ciciov.log`, `standalone_trustiov.log`,
`shared_review/results.json`, and `reference_hashes.json`.
Synthetic binary model fixtures were deleted after validation to avoid retaining
about 1.07 GB of test weights. Inputs, JSON results, Excel evidence, and logs
remain; `fixture_cleanup.json` records the checked cleanup scope. This did not
remove production files or benchmark results.

Initial notebook SHA-256 before the fifth-cell correction:
`fb434c7dfc84b31e5782b7750af140d213386b65f528547d975314ff9f388268`.

## Execution guidance

Attach the benchmark dataset and enable a Kaggle GPU. Run cells 0-2 first.
Cell 3 contains the full suite and can be narrowed by commenting out entries.
For an initial real-environment smoke test, use only Trust/LightweightBERT/K=10
with rounds=2 and modes=["dirichlet_alpha_0.5"]. Then restore T=30 and all three
modes before gathering benchmark results. Two rounds exercise updated prototype
feedback. Cell 4 audits whichever entries/modes were actually enabled.

The full shared-test fleet evaluation remains computationally expensive,
especially for K=100 BERT; no guarantee is made that all 48 configurations fit
one Kaggle session. Completed split JSONs and final private models should be
preserved with the corresponding round files. Synthetic fixture scores are
not benchmark data and must not enter comparative reports.
