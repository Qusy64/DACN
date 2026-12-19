# FedMRL with compact DAGSNet v2

Date: 2026-11-16 (Asia/Saigon). Scope: the user-selected FedMRL integration,
standalone Kaggle notebook, supporting CPU validation/report and AGENTS handoff.
No other FL notebook, shared classifier or benchmark result workbook was edited.
The user's intention to finalize experiments does not establish completed GPU
coverage or authorize another method.

## Classifier integration

`federated_train_src/Src/FedMRL.ipynb` embeds the exact compact native16 v2
source and configuration from `federated_train_src/models/dagsnet.py`, SHA256
`dfd2ff0a272dfaa57715413a94869969e00b2a2ba6242d97bf92e8ff81a5e091`. The Dense/Inception/Alex/Fire branches,
per-branch attention, BN/dropout, flatten/concatenate864, raw128 projection and
trainable DAGSLinear classifier are unchanged. Input remains (B,16,8) or (B,16,7)
numeric windows. No resizing, new preprocessing, normalization, frozen head or
additional projection was introduced.

DAGSNet is the private F model. The complete original auxiliary G, private
projector and method calculation are retained:

```text
generalized = G_k.extract_features(x)                 # 100
personalized = DAGS_k.extract_features(x)              # raw128
fused = P_k(concat(generalized, personalized))         # Linear228to128
loss = CE(G_k.head(fused[:, :100]), y)
     + CE(DAGS_k.head(fused), y)
```

The two losses both reach both extractors and the projector. Their heads are
independent. The nested prefix slices representations, not class predictions.
The unchanged DAGSLinear head accepts fused features directly, including signed
values produced by the affine projector. Its pruning/INT8-grid STE calculation
remains the established shared implementation.

| Dataset | Private DAGSNet | Auxiliary G | Projector | Total per-client parameters |
| --- | ---: | ---: | ---: | ---: |
| CIC-IoV2024 | 187286 | 126346 | 29312 | 342944 |
| Trust-IoV | 187028 | 122048 | 29312 | 338388 |

The shared configuration's training text records its initial FedCD integration
provenance. It does not override FedMRL's actual training configuration.

## Scientific basis and retained qualifications

FedMRL reference: Federated Model Heterogeneous Matryoshka Representation
Learning, `Paper/Cac_Pp_lienquan/FedMRL.pdf`, Sections3.1-3.2, Eqs.(2)-(10),
Section5.1, AppendixA Algorithm1 and AppendixC.3. Pages4-5,14 and17 were rendered
and reviewed. Author repository: `federated_train_src/FedMRL`, at
`8b90f41e973ef0977f185510c8f0b7a2c778647a`, clean when inspected. Relevant source
is `experiments/FLHetero/FedMRL_hetero.py`, including concatenation, affine
projector, prefix, independent heads, dual CE, separate gradient clipping and
mix-large inference. The existing method audit remains applicable.

Only the complete auxiliary model G is broadcast/sample-weight aggregated.
The private DAGSNet and projector are never aggregated. Each client's local G
is retained for current-round mix-large inference; the newly aggregated G is
broadcast at the next training call. Prediction uses both extractors, P and the
private DAGS head, without the auxiliary head.

SGD lr0.01, momentum0.9, weight_decay0.001, equal CE weights1, fresh optimizer
per client/round and separate norm50 clipping for G/F/P remain unchanged.
E1, full participation and canonical windows/labels/preprocessing are retained.

The specification is silent on this detail: an auxiliary architecture for
numeric IoV windows. The existing auxiliary MLP/dimension100 and affine228to128
mapping remain documented benchmark adaptations, not recovered image-model
specifications. Independent heads follow the paper/heterogeneous script rather
than the homogeneous script's additional head-prefix assignment. Prior cloned
uploads, training-only aggregation counts, eval-mode handling, optimizer reset
and exact T-round corrections remain explicit. Within each run all clients use
the chosen private backbone; original mixed-architecture/partial-participation
image experiments are not claimed reproduced.

DAGSNet remains the previously selected paper-guided classifier reconstruction,
not recovered author code or the full EDL-CMSO detector. Reference: Khan et al.,
Scientific Reports15:12236, DOI10.1038/s41598-025-94445-9, Eqs.(38)-(50)/Figure3.
The specification is silent on this detail: complete branch widths/depths,
input mapping, attention form and compression settings. Existing compact widths,
native input, dropout0.2, 10percent magnitude pruning and per-output INT8-grid/STE
assumptions remain. Computation uses FP32 dense kernels; packed INT8 export does
not imply hardware INT8 acceleration. No classifier redesign or performance
retuning was introduced.

## Kaggle workflow and saved state

The notebook retains five code cells, original metadata, exact writefile headers,
recursive account-independent `/kaggle/input/` discovery and generated scripts/
outputs below `/kaggle/working/`. Processing, feature columns, temporal window16,
strides4/2 for training and1 for testing, and all five previous classifiers retain
their exact executable source. Console templates and the simple final audit
are preserved; only method/classifier/version substitutions apply.

Cell4 enables four DAGS groups: CIC/Trust at K10/K100, each running all three
canonical Dirichlet modes. CIC runs T10 and Trust runs T30. DAGS uses the
previously approved batch64. Twenty previous classifier entries remain grouped
as comments with batch512 and their original settings for manual selection.

DAGS outputs use `federated_results/{dataset}/k{K}/dagsnet_compact_v2/`.
Every round preserves the actual shared auxiliary model_state_dict, canonical
metadata/history and existing method_config, with DAGS-only classifier/version/
batch/round metadata added. The unchanged `client_models_latest.pt` contains
all private F, locally trained G and projector states, plus DAGS-only metadata.
Pair that latest private bundle with its equal-round server checkpoint.
Earlier server checkpoints alone do not reconstruct earlier private states.

Each split also exports `final_dagsnet_int8.pt`, a self-contained final inference
bundle: compressed private DAGS models, FP32 local auxiliary/projector maps,
global auxiliary state, client window counts, final metrics and classifier
metadata. Restore each private DAGS with `load_compressed_state_dict`, restore
the corresponding local G/P and evaluate through the unchanged mix-large fleet
path. Do not replace saved local G with aggregated G before current-round
evaluation. Ordinary FP32 checkpoints remain. No result cache or automatic
optimizer/RNG training resume was introduced.

## Metrics and Excel

FedMRL preserves the mean of individual client scalar/per-class metrics on the
shared test set. Its mean confusion matrix is a separate diagnostic. Nonlinear
Macro-F1 and MCC are not recomputed from that averaged matrix. This differs
from a method that first averages confusion matrices and then calculates F1.

All six available classifiers are included in both dataset Excel workbooks:
Overall, FedMRL trajectory and Confusion Matrix sections. Accuracy, micro/macro/
weighted precision/recall/F1, MCC, losses and timing retain their original schema
and field order. Raw mean-matrix fractions and both-axis class labels remain,
with per-class precision/recall/F1/FPR/FNR/support. The existing alias handling
and Segoe UI style are unchanged. No metrics correction was needed here.

Final summaries use T only; all rounds remain in trajectories. Cell4 launches
training. Export-only recovery can write/run the exporter from cell2 against
available JSON. The existing downloaded/master workbooks were not overwritten
by local validation.

## Three review passes and evidence

1. Source/interface: removing additive DAGS definitions, factory/CLI entry and
   guarded artifact metadata restores the entire previous executable AST.
   Every unchanged original function, including both-loss calculation,
   auxiliary/client/server/evaluation/metrics/preprocessing and five prior
   classifiers, also matches as exact source. Shared DAGS source/configuration
   is embedded verbatim. Five cells, ASCII, forbidden selection-token absence,
   notebook metadata and exact headers pass. py_compile strips only writefile
   headers from script copies and uses IPython transformation for other cells.
   Actual runner interpolation is checked without launching benchmarks.
2. Method/classifier: full batch64 on both schemas matches shared DAGS logits/
   gradients and two SGD updates under an explicit independent dual-CE
   calculation. Each loss reaches both extractors and the projector, while
   head gradients remain independent. Oracles verify sample-weighted auxiliary
   aggregation and the distinction between mean-client F1 and mean-matrix F1.
   Twelve standalone native T2 CPU configurations cover both datasets/fleets/
   all mode names; all100 K100 clients have nonempty windows. Shared and all
   three private component maps are finite. FP32 and packed final reloads
   exactly reproduce every saved fleet metric. Changing only a restored local
   auxiliary head leaves mix-large predictions unchanged, as required.
3. Regression/reporting: thirty native legacy T2 configurations compare60
   server checkpoint pairs and1800 private-branch/client/round state-digest
   pairs. Every model/metric/configuration tensor or value matches except
   elapsed time. Legacy private payloads are hashed at their actual save calls
   instead of duplicated on disk. Both reopened Excel workbooks cover72fixture
   records,36 final rows/72 trajectory rows/36 matrix sections per dataset.
   Every exported metric, matrix entry, label and diagnostic matches JSON;
   support/accuracy, fractional display and fonts pass. The unchanged fifth-cell
   body is also exercised on explicitly labeled audit-only fixtures; those
   fixture checks are separate from native scientific checkpoint reloads.

Thirty old-model K100 records are reporting fixtures only, not new K100 training.
Fixture partition names exercise control flow rather than reproduce statistical
Dirichlet draws. Both real local CSV pairs and partition directories are checked
without using them for training. Temporary weights are removed, with native
group cleanup bounding disk usage; two small fixture workbooks remain.

Evidence: `scratch/fedmrl_dagsnet_integration/validation.json`
(34 passing main checks), `classifier_checks.json`, private state
digests, standalone logs, source hashes and `synthetic_results.json`.
CPU worker limits apply only to isolated validation copies, not the notebook.

No full-data or Kaggle/GPU benchmark ran. These checks do not establish GPU
memory capacity, real-data stability/convergence, runtime or completion of the
experiment suite. Next: upload this revised notebook, run the selected DAGS
groups and review actual final-round JSON, matching private/server artifacts
and both Excel reports. No other FL method is selected by this task.
