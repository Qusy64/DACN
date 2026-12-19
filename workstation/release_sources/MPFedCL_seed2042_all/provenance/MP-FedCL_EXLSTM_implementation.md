# MP-FedCL with EX-LSTM

Verified on 2026-11-08 in the DACN workspace.

Updated `federated_train_src/Src/MP-FedCL.ipynb` with the shared EX-LSTM
backbone and its existing `(logits, z)` and `extract_features` interfaces.
The 128-dimensional embeddings feed local KMeans, the contrastive loss and
Euclidean prototype inference. The classification head participates in local
supervised training. Inference uses the global prototype pool, following the
existing notebook's Algorithm 2 / Eq. (13) implementation. An independent
check confirmed that changing the head does not change prototype evaluation.

Read the source paper's Section IV-A through IV-D and visually reviewed PDF
pages 7 and 9, including Algorithm 1, Algorithm 2 and Eq. (13). The original
method functions, four classifier definitions, preprocessing, resolver and
training loop match their pre-integration source exactly. The EX-LSTM class
calculations match `federated_train_src/models/ex_lstm.py`, apart from comments
and the class description. Its established reconstruction choices remain
documented in `reports/audits/EXLSTM_selected_configuration.json`.

Cell 4 uses the user's grouped layout. All five classifiers are listed for
each dataset/fleet combination. Only EXLSTM is active, producing four groups
with all three Dirichlet splits. CIC-IoV2024 uses T=10 and Trust-IoV T=30.
The fleet size is 10 or 100 clients. The separate clustering parameter stays
at three local centroids per class. The fifth cell uses the inspected FedNH
checkpoint-only template. Prototype checks are in the validation script.

Both dataset Excel files retain Overall, method trajectory and Confusion
Matrix sheets. Every model is included in the exporter. The summary and
trajectory append micro precision, recall, F1 and MCC. Native JSON already
stores these fields and the raw confusion matrix. The exporter also accepts
older single-label records using saved accuracy for absent micro fields.
The original seven metrics, losses and timing retain their established
positions. Per-class precision, recall, F1, FPR, FNR and support are exported
with the final-round matrix.

Validation included five-cell IPython-aware compilation, exact preservation
of the original method source, shared-backbone identity, gradients through
the combined local objective, nested account-independent Kaggle input paths,
wildcard partition fallback and runner dispatch. Twelve standalone EXLSTM
configurations ran two CPU rounds each. K=100 fixtures had all 100 clients
active. Every final checkpoint reloaded strictly and reproduced the saved
prototype metrics. Each class pool had the expected client/centroid slots.

The four original classifiers were compared with the pre-integration notebook
on both datasets, all three splits, K=10 and two rounds. All 48 paired
checkpoints had identical model weights and prototype pools. All original
metrics matched apart from duration. Both Excel workbooks were reopened and
matched against 60 configuration records, including separate K=100 fixtures
for legacy classifiers. No historical Kaggle score reproducibility is claimed
from these controlled CPU comparisons.

The notebook retains the existing IoV task loss and published-notation
interpretations documented in `MP-FedCL_LightweightBERT_review.md`, including
class-balanced focal supervised loss and the chosen same-class attraction
interpretation. This classifier addition does not establish complete original
paper pipeline reproduction. Live Kaggle/GPU T10/T30 benchmarking is pending.

Evidence is under `scratch/mpfedcl_exlstm_integration/`, including
`before.json`, `validate.py`, `validation_results.json` and CLI logs. Synthetic
weights, inputs and workbooks were removed after validation. Cell 4 starts
training. Cell 2 and the standalone exporter command regenerate reports from
available result JSON.
