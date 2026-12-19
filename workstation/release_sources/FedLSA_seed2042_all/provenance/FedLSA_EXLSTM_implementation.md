# FedLSA EX-LSTM integration

Verified on 2026-11-08 in the DACN workspace.

Updated `federated_train_src/Src/FedLSA.ipynb` to embed the existing shared
EX-LSTM reconstruction and expose FedLSA's `extract_features`,
`project_features`, `classify` and `(logits, h)` interface. The shared
two bidirectional recurrent layers, hidden interpolation, attention,
dropout and 64-to-128 adapter retain their established calculations.
FedLSA's identity projector and L2 normalization feed both the classifier
and the anchor compactness objective. The projector adds no parameters.

The source paper is `Paper/Cac_Pp_lienquan/2. FedLSA.pdf`. Its Methodology
preliminaries on PDF page 3 define normalized projected features and a
classifier over them. PDF page 4 Eq. (3) uses that classifier for server
anchor optimization. PDF page 5 Eqs. (7)-(10) and Algorithm 1 define
client anchor alignment and the combined local objective. These pages
were extracted and visually inspected for the adapter contract.

The original MLP, CNN, GRU and LightweightBERT definitions, the local
training loop, model aggregation, anchor generator, anchor optimization,
preprocessing and resolver retain their prior source. Default notebook
execution selects EXLSTM for both datasets and K=10/K=100, with all three
Dirichlet modes. Cell 4 lists all five classifiers together for each
dataset/fleet group, matching the user's FedCD/CAFedCL example. The
sixteen previous-classifier entries are commented for manual selection.
The fifth cell follows the inspected
FedNH checkpoint-only template with EXLSTM sample paths.

Excel retains the canonical Overall, method trajectory, and Confusion Matrix
worksheets and existing field order. It appends micro precision, recall,
F1 and MCC to summary and trajectory sheets. New JSON and checkpoints
include explicit micro metrics and the raw confusion matrix, so the
existing per-class table and matrix can both be exported. Old single-label
JSON without micro fields uses its saved accuracy. Older records without
the raw matrix still retain their available per-class table.

This integration follows the existing IoV FedLSA benchmark recipe. It is
not a new verification of exact original-paper reproduction. Inherited
differences include class-balanced focal classification loss versus the
paper's ordinary CE in Eq. (9), division by temperature inside the
separation exponential versus the printed placement outside it in Eq. (4),
and Trust-IoV ID scaling by 100 versus the project's specified max-ID
scaling. These were documented rather than silently changing the previous
classifier experiments. The shared EX-LSTM remains the declared backbone
reconstruction documented in `EXLSTM_selected_configuration.json`.

Validation passed on CPU. The shared EXLSTM and adapted model produced
identical raw features after strict state transfer for both schemas.
Normalized outputs and gradients passed, as did exact forward comparisons
for all four original classifiers. Actual client updates, model aggregation
and default 100-epoch server anchor training ran successfully. Twelve
standalone EXLSTM cases ran two communication rounds each across both
datasets, both fleets and every split. The K=100 fixtures had all 100
clients active. Strict checkpoint reload reproduced final predictions and
metrics. Five-cell IPython-aware compilation, nested Kaggle-style paths,
local resolver fallback, runner dispatch and the simple fifth-cell audit
passed. Both generated Excel workbooks were reopened and checked against
60 model/dataset/fleet/split fixture records, including legacy JSON.

Evidence is retained under `scratch/fedlsa_exlstm_integration/` as
`before.json`, `validate.py`, `validation_results.json`, source-page images
and CLI logs. Temporary synthetic weights and workbooks were removed after
verification. Live Kaggle/GPU runs, real-data T10/T30 performance and final
benchmark artifacts remain pending. Cell 4 launches training. Cell 2 plus
the standalone exporter command rebuilds reports from existing JSON.

The user requested the grouped runner layout on 2026-11-08. Only cell 4
changed for this revision. All other cells and the notebook metadata matched
the previous revision. The four original classifiers were then compared
with the pre-integration notebook using matched synthetic CPU runs for both
datasets, all three splits, K=10 and two communication rounds. All 24 paired
configurations produced bitwise-identical model weights and anchors in all
48 checkpoint pairs. Their original metrics also matched, excluding elapsed
time. Added micro metrics and raw matrices are extra recorded fields.
This establishes controlled regression parity. Historical Kaggle scores can
also depend on the random state, data, GPU kernels and runtime environment.
Evidence is in `scratch/fedlsa_exlstm_integration/runner_recheck/results.json`.
