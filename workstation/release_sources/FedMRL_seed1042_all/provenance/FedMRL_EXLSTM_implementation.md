# FedMRL with the shared EX-LSTM backbone

Date: 2026-11-10 (Asia/Saigon).

## Outcome and authorized scope

The user explicitly selected FedMRL for EX-LSTM integration, superseding the
earlier deferral for this method. The only experiment notebook modified is
`federated_train_src/Src/FedMRL.ipynb`. Supporting work consists of this report,
`scratch/fedmrl_exlstm_integration/`, and the repository handoff in `AGENTS.md`.
The original FedMRL checkout and reusable EX-LSTM source are unchanged.

EXLSTM is an additional private backbone. The four earlier private classifiers,
auxiliary model, projector, training algorithm, optimizer settings, preprocessing,
evaluation and checkpoint calculations retain their original executable source.
The runner enables four EXLSTM groups: CIC-IoV2024 and Trust-IoV, each at K=10
and K=100. Each group runs all three canonical Dirichlet splits. The original
sixteen model/dataset/fleet entries remain grouped as comments for manual
selection, following the canonical notebook layout.

This is a benchmark-context integration of the existing documented FedMRL
implementation and EX-LSTM reconstruction. It is not a claim to reproduce the
original papers' complete image or VAE-based detection pipelines.

## Source basis and retained qualifications

- FedMRL paper: `Paper/Cac_Pp_lienquan/FedMRL.pdf`, Sections 3.1-3.2,
  Eqs. (2)-(10), Section 5.1, Appendix A Algorithm 1 and Appendix C.3 / D.
- Official source: `federated_train_src/FedMRL`, original remote
  <https://github.com/LipingYi/FedMRL>, previously audited revision
  `8b90f41e973ef0977f185510c8f0b7a2c778647a`.
  The relevant implementation is `experiments/FLHetero/FedMRL_hetero.py`,
  especially feature concatenation, projector, prefix slicing, independent
  heads, summed CE and separate gradient clipping in its local update.
- Existing method audit: `reports/audits/FedMRL_method_and_implementation.md`.
  Its documented paper/source and benchmark-context qualifications still apply.
- Shared classifier: `federated_train_src/models/ex_lstm.py` and frozen
  architecture decisions in `reports/audits/EXLSTM_selected_configuration.json`.
  The latter originated with FedCD; its FedCD-specific loss field does not
  replace FedMRL's dual-CE objective.
- EX-LSTM source paper: Laghari et al., SIoV-IDS, JNCA 245 (2026), 104389,
  `Paper/2026_Laghari_SIoV_IDS_CICIoV2024.pdf`, Sections 3.1.2-3.1.3 and 4.1,
  Table 2. No verified author implementation was available for the established
  reconstruction.

The specification is silent on this detail: the image-based FedMRL paper does
not define an auxiliary model for numeric IoV windows. The existing auxiliary
MLP with output width 100 and affine fusion to 128 are retained. Independent
heads follow the paper and heterogeneous author script; the homogeneous script's
prefix-head assignment is not adopted. Existing corrections for state-dictionary
aliasing, cross-client optimizer momentum, evaluation mode and training-only
aggregation weights remain documented in the original audit.

EX-LSTM retains the established explicit interpretations of the missing cell
operator, ReLU/tanh discrepancy, per-direction units and attention readout.
Matching those frozen choices is reproducible; exact recovery of unavailable
author code is not established. The VAE remains excluded by user choice.

## Classifier and FL integration

The shared classifier is copied into the standalone simulator with identical
executable class ASTs. It retains two bidirectional layers with 64 and then
32 units per direction, sigmoid gates, ReLU recurrence, input-gated hidden
interpolation, directional dot-product attention over 16 frames, dropout 0.3,
Linear(64,128), and a trainable Linear(128,num_classes) head. Raw hidden states
drive recurrence; interpolated outputs feed the next layer and attention.
No feature normalization, activation, additional projection or VAE is added.

For client k, the existing FedMRL computation is:

```text
g = G_k.extract_features(x)                 # 100
f = EX_k.extract_features(x)                # raw 128
h = P_k(concat(g, f))                       # Linear(228,128)
loss = CE(G_k.head(h[:, :100]), y) + CE(EX_k.head(h), y)
```

Both losses send gradients through both extractors and the private projector.
The nested prefix is a representation slice; it does not truncate class logits.
The two heads are independently trainable. EXLSTM's ordinary tuple-returning
`forward` remains available, but FedMRL explicitly uses its extractor and head.

Only the complete auxiliary G is broadcast and sample-weight aggregated.
Each client's EX_k, P_k and locally updated G_k are retained. Current-round
mix-large inference uses EX_k.head(P_k(concat(G_k(x),EX_k(x)))) and excludes
the auxiliary head. Newly aggregated G is broadcast at the next local update,
not before current-round personalized evaluation.

All configurations retain SGD lr=0.01, momentum=0.9, weight_decay=0.001,
separate norm clipping at 50 for G/F/P, and fresh optimizer state per
client/round. The runner retains batch_size=512 and local_epochs=1. No new
classifier-specific or dataset-specific optimizer override was introduced.

## Notebook, checkpoint and Excel behavior

All five cells remain code cells. Cell 1 retains the recursive Kaggle input
audit. Cells 2 and 3 write the complete exporter and standalone `fedmrl.py` under
`/kaggle/working/`. Cell 4 uses the grouped twenty-entry selection layout and
the original command/output loop. Cell 5 retains the canonical short final-round
checkpoint audit, with only its sample classifier paths changed to EXLSTM.
No deep method tests were added to the notebook audit cell.

Canonical window16, strides4/2 for training and stride1 for testing, feature
columns, label encoding, latent128, round counts10/30 and account-independent
recursive input discovery remain unchanged. Both real local CSV pairs and
partition directories resolved during inspection; no real-data training was run.

Every round retains its server checkpoint. `model_state_dict` is the actual
shared auxiliary state. `client_models_latest.pt` contains the latest private
EX states, locally trained auxiliary states and private projector states.
Exact final inference needs that bundle and the equal-round server checkpoint.
Earlier server checkpoints do not reconstruct earlier private states; this
inherited latest-only policy and lack of automatic resume are unchanged.

The Excel exporter now includes all five classifiers in the final summary,
round trajectory and final diagnostics. It preserves the original seven metrics
and adds micro precision, recall, F1 and MCC to the existing columns, matching
the canonical summary/trajectory column order and Segoe UI formatting.
Missing micro metrics in older single-label JSON use saved overall accuracy;
missing MCC remains blank. Per-class precision, recall, F1, FPR, FNR and support
retain both existing key aliases. Fractional fleet confusion matrices are
written as floating-point values with `#,##0.####` display formatting.

The reported scalar and per-class scores remain averages of individual client
scores. The stored mean confusion matrix is a separate diagnostic; nonlinear
F1 and MCC are not recomputed from it. Summary rows use the final round only.

## Validation and three review passes

Machine-readable evidence is in
`scratch/fedmrl_exlstm_integration/validation.json`, with standalone logs,
synthetic JSON, private tensor digests and fixture workbooks beside it.
Independent source review and finiteness probes are in
`scratch/fedmrl_exlstm_integration/independent_review.json`.

1. **Algorithm and classifier interface.** The three embedded EX-LSTM class
   ASTs match the shared classifier after excluding documentation. Removing only
   the additive classes, factory branch, CLI choice and documentation recovers
   the entire original simulator executable AST. Independent review cross-checked
   the author script and retained audit. Four tiny native probes covered raw CAN
   and train-reference-normalized Trust inputs, seeds42/7, two clients and ten
   rounds each. Every state and metric remained finite at the unchanged settings.
   These probe evaluation rows overlap their generated training rows; they test
   software finiteness, not generalization or detection quality.
2. **Execution and preservation.** Twelve standalone two-round CPU EXLSTM
   configurations cover both schemas, both fleets and all three split names.
   K=100 fixtures give all 100 clients valid training windows. Every round
   checkpoint matches its saved history; strict restoration of the shared state
   and all three personalized state maps reproduces every final fleet metric
   exactly. Twenty-four original/new legacy configurations at K=10 compare
   48 server checkpoint pairs and 1,440 private branch/client/round digest pairs.
   All tensors and numerical metrics match exactly, excluding elapsed time.
   Legacy private payloads are hashed at their actual save calls rather than
   duplicated on disk; EXLSTM bundles are actually written and reloaded.
3. **Workflow and reporting.** IPython-aware compilation preserves notebook
   magics and compiles all five audit copies. Header, ASCII, prohibited-token,
   metadata, runner coverage and canonical fifth-cell checks pass. Nested,
   account-independent Kaggle fixtures verify both datasets and fleets. Exported
   workbooks are reopened and checked for 60 configuration records: 30 final
   rows, 60 trajectory rows and 30 diagnostic sections per dataset. Every saved
   metric, per-class value and fractional matrix entry is checked against JSON;
   summary values and formatting match the canonical reference. Of those
   records, 36 come from native synthetic training and 24 legacy K=100 records
   are reporting-only fixtures derived from K=10 data. They are not K=100
   training results. A validation-harness style comparison initially compared
   openpyxl proxy objects directly; it was corrected to compare copied style
   objects, and the validation was repeated.

Fixtures use raw CAN values in 0..255 and train-reference-normalized Trust
features. Partition files deliberately provide deterministic nonempty client
blocks; their three names exercise split coverage, not a fresh Dirichlet draw.
These are synthetic CPU software checks. They establish neither real-data
convergence nor Kaggle/GPU runtime, score quality or completion of a benchmark.

## Running and remaining work

Upload the updated notebook, attach the usual benchmark dataset and enable
the desired Kaggle accelerator. Run cells 1-3, then the selected experiment
runner and the final audit. The default selection runs only EXLSTM, covering
four groups and twelve configurations. CIC finishes at round10 and Trust at
round30. All earlier classifiers remain available through manual uncommenting.

Download each dataset's `*_Federated_Report.xlsx`, result JSON and matching
checkpoint/private bundles. Review final real-data artifacts before marking
these benchmarks complete. This integration has not run a live Kaggle session.
