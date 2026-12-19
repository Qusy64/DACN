# FedTGP EX-LSTM integration

Integration began 2026-11-09; completed validation 2026-11-10 (Asia/Saigon).

## Result and selected settings

`federated_train_src/Src/FedTGP.ipynb` now includes the established EXLSTM
recurrent-attention backbone. It retains its ordinary trainable classifier
head and raw128 features. Local CE trains the head; native reported predictions
use each private extractor's nearest learned global prototype.

The user explicitly authorized investigating a CIC-specific EXLSTM learning
rate after the unchanged default produced nonfinite prototypes. The notebook
runner now selects:

| Model/dataset | Local SGD learning rate | Server learning rate |
| --- | ---: | ---: |
| EXLSTM, CIC-IoV2024 | 1e-10 | 0.01 |
| EXLSTM, Trust-IoV | 0.01 | 0.01 |
| Any of the four earlier classifiers, either dataset | 0.01 | 0.01 |

This is an explicit benchmark hyperparameter adaptation and must accompany
comparisons of the results. No architecture, input scaling, normalization,
loss formula, gradient clipping or server update was changed to achieve it.
The rate was selected for numerical finiteness on synthetic training/prototype
fixtures, without tuning on real test scores. It is not a claim of an optimal
learning rate or full-data stability.

Cell 4 applies the override explicitly. The standalone simulator retains its
original `--lr 0.01` default for compatibility. Manual EXLSTM/CIC invocations
must therefore pass `--lr 1e-10`; the supplied notebook runner already does so.
The actual rate is saved in each checkpoint's `method_config.lr`.

## Numerical compatibility investigation

An isolated native FedTGPClient/FedTGPServer probe used seed42, four overlapping
window16/stride4 samples from 28 rows of raw CAN bytes 0-255, initialized global
prototypes, plain SGD and CE+10*sample-MSE. At lr 0.01 the first local loss was
13,487.07421875. The updated parameters remained finite but reached magnitude
42,202.95; uploaded prototypes were nonfinite, and actual server aggregation
raised `FloatingPointError: Nonfinite server contrastive loss`.

Smaller rates were not uniformly stable. In fixed-initial-prototype 20-call
probes, several rates from 0.003 down to 3e-7 failed. A 1e-9 candidate passed
two complete rounds across both fleets/all splits but failed at round5 of
the root seed42 ten-round fixture. That candidate was rejected.

The selected 1e-10 completed ten native rounds for K10/K100 across all three
Dirichlet modes, with all clients active, full 100-epoch server updates and
finite states/metrics. An independent seed7/K10 ten-round probe also passed;
its largest uploaded coordinate over the trajectory was 341.1961 and its final
largest private parameter was 1.0000324. These are bounded synthetic execution
checks, not evidence about real-data convergence, F1 or GPU speed. Trust-shaped
normalized fixtures remained finite at the original 0.01 rate.

## Preserved methodology and classifier

The reference remains the selected mixed paper/author-code target documented
in `FedTGP_notebook_implementation.md` and `FedTGP_method_source_review.md`.
Paper: Zhang et al., AAAI 2024, `Paper/Cac_Pp_lienquan/FedTGP.pdf`, PDF pages 3-5,
Figure 3, Algorithm 1 and Eqs. (2),(9)-(11). The downloaded author repository is
at commit `c77cbbb31eb30d13066cd11f7f4a2e732aeaae24` with clean Git status.
The similarly named repository PDF is a slide deck, not the research paper.

The integration preserves these existing choices:

- Persistent private client models; no client model averaging or replacement
  by an aggregated classifier. Plain local SGD is recreated each call.
- User-selected author-code CE + lambda 10*elementwise sample MSE to detached
  class prototypes, rather than literal differentiation of full-client means
  in printed Eq.(11).
- Initialized server prototypes before round 1, full post-training eval-mode
  local prototype extraction and complete sample coverage. This intentionally
  avoids the author's stale disk reload.
- Printed Eq.(9)'s capped maximum pairwise distance between class centers,
  rather than the released nearest-center-gap variant. All uploaded client/
  class means remain unweighted server training examples.
- Trainable class embeddings and FC-ReLU-FC server generator, unsquared
  Euclidean distances and the positive-class adaptive margin in the server CE.
- One complete shared test-set pass through each active private extractor
  every round. Per-client scalar/per-class metrics are averaged afterwards;
  the confusion matrices are averaged separately. Nonlinear fleet F1/MCC
  cannot generally be recovered from that averaged confusion matrix.

Every original simulator calculation remains unchanged after removing only
the EXLSTM classes, builder branch and CLI choice, ignoring documentation.
The classifier-specific rate is an explicit runner argument, not a hidden
change to the local update formula. Independent source review confirmed this.

The three EXLSTM classes match the shared `models/ex_lstm.py` executable AST:
bidirectional 64/32 per direction, sigmoid gates, ReLU cell operations, raw
recurrent hidden states with interpolated emitted states, directional dot
attention, temporal softmax, weighted context, dropout 0.3, linear64-to-128
adapter and trainable head. Parameter counts are 87,686 for CIC and 86,916 for
Trust. This remains the previously selected paper-guided reconstruction,
without the VAE. Ambiguous activation/operator/width/pooling choices stay
documented in `EXLSTM_selected_configuration.json`. Exact unavailable author
code or the full SIoV-IDS detector is not claimed.

## Workflow, reports and checkpoint scope

All five cells remain code cells. Cell 0 and all cell metadata/outputs are
unchanged. Exact writefile headers, recursive account-independent Kaggle input
discovery, preprocessing, labels, windows/strides, output paths and final-round
reporting are retained. The three standard models and LightweightBERT remain
available. Cell 4 groups all twenty entries; only four EXLSTM groups are active,
each covering all three splits. Defaults remain CIC T10 and Trust T30.

The runner's only additional execution decision is the approved local-rate
mapping above. Original 16 classifier/dataset/fleet groups retain 0.01 when
uncommented; server epochs 100, server batch 10, server lr 0.01, lambda 10 and
margin threshold 100 remain unchanged. Training and evaluation work is still
method-dependent; this task does not establish EXLSTM GPU speed relative to BERT.

Cell 5 is the inspected canonical checkpoint-only template with FedTGP/EXLSTM
substitutions. It does not regenerate prototypes or inspect complete bundles.
Round checkpoints retain the actual SERVER generator `model_state_dict`,
global prototypes, metrics and method configuration. The complete private
client states remain in `client_models_latest.pt`, overwritten each round.
Final inference reproduction requires matching generator/bundle rounds.
Earlier server checkpoints do not recover historical client states. No
automatic resume was introduced.

Excel includes all five classifiers in Overall, FedTGP trajectory and Confusion
Matrix sections. Existing columns and Segoe UI formatting are retained; micro
precision/recall/F1 and MCC are appended to summary and trajectory. Per-class
diagnostics and raw fractional fleet-average matrices are preserved. Matrix
values are stored directly rather than rounded to integer counts. Metrics
remain the saved native per-client averages, not recomputed from the matrix.
Legacy missing micro scores use saved accuracy; missing MCC is blank.

Cell 4 launches training then exports. Export-only recovery can use the exporter
written by cell 2 against available JSON without launching training. Workbook
names remain `CIC-IoV2024_Federated_Report.xlsx` and
`Trust-IoV_Federated_Report.xlsx`.

## Validation and review

Fifty-seven distinct local check records passed after deduplicating the repeated
static checks in phased validation. Three review areas were covered:

1. Source/interface: unchanged original numerical implementation, exact shared
   EXLSTM classes, raw128/head gradients, independent margin oracle and separate
   read-only review of both the integration and final 20-group rate mapping.
2. Native execution: twelve EXLSTM model/dataset/fleet/split configurations,
   CIC T10 at 1e-10 and Trust T2 at 0.01, with server epochs 100. Every K100
   client had valid windows. Every retained generator checkpoint strictly
   reloaded; final matching private bundles reproduced the native fleet metrics.
   Fresh standalone Python CLI processes also passed for both schemas.
3. Regression/reporting: twenty-four paired old-classifier K10/T2 cases gave 48
   identical server checkpoint pairs, apart from elapsed time, and 480 matching
   private-client/round SHA256 payload comparisons. The legacy private save
   calls used a recording/hash sink to avoid duplicating large BERT bundles;
   EXLSTM bundle files were actually written and reloaded. Both Excel workbooks
   were reopened against 60 records: 30 final rows/30 diagnostic sections each,
   with 108 CIC and 60 Trust trajectory rows due to different fixture round
   budgets. Values matched JSON, including fractional matrices; summary fields,
   fonts and number formats matched canonical FedNH. Of 60 export records, 36
   are actual synthetic configurations and 24 old-model K100 records are
   explicitly constructed export fixtures.

Five-cell compilation used IPython TransformerManager for notebook magics/shell
commands and stripped only writefile headers from script cells before
`py_compile`. Actual magics remain. Source is ASCII-only with no peak-selection
token. The final runner mapping was checked for all 20 manually enabled groups;
only the two EXLSTM/CIC groups use 1e-10. Basic audit and legacy exporter fallback
checks passed. Both real local CSV paths resolve; no real-data training ran.

Evidence is under `scratch/fedtgp_exlstm_integration/`: original notebook,
integration and phased validation scripts, `validation.json`, phase results,
synthetic export records, numerical findings, source hashes, independent review
and logs. Temporary synthetic weights/workbooks were removed after checks.

Final notebook SHA-256:
`8c53faf747665809a294dcb320c5dea84b806a530798f4351623833b080e6d37`.
Only FedTGP.ipynb, this report, supporting evidence and AGENTS.md were changed.
No live Kaggle/GPU or full real-data benchmark was executed. Next: the user
runs the selected suite on Kaggle and reviews final-round artifacts. The
bounded finiteness checks do not guarantee stability on every real input.
