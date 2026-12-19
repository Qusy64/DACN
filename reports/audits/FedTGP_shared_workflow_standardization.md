# FedTGP shared workflow standardization

Date: 2026-10-29 (Asia/Saigon).

## Cause and scope

The user supplied a Kaggle mount at
`/kaggle/input/datasets/quangduyduy/iov-federated-benchmark-data` and explicitly
requested comparison with working notebooks, particularly FedPLVM. Only
FedTGP was edited. FedPLVM and the designated FedAvg/FedProto/FedNH references
were inspected for shared infrastructure and left unchanged. This was not a
new scientific audit of those methods or a method switch.

Two observed problems must be distinguished:

1. The original FedTGP first-cell audit searched
   `/kaggle/input/iov-federated-benchmark-data/`. The user's nested mount falls
   outside that directory. FedPLVM and the canonical references search all of
   `/kaggle/input/` recursively. The narrow audit root was an implementation
   deviation. Its correction had already been applied locally in the interrupted
   preceding turn, then was verified again in this comparison.
2. The earlier fifth-cell AssertionError came from an added prototype
   regeneration comparison, beyond the canonical checkpoint inspection.
   It had already been removed at the user's request. Its underlying numerical
   cause remains unverified because affected Kaggle checkpoint files were not
   inspected.

The simulator's own resolver already searched recursively under
`/kaggle/input/`. Therefore the missing audit messages did not establish that
the simulator itself could not find data. The user's startup excerpt ends at
the runner banner and contains no child-process FileNotFoundError or training
traceback. A training failure or Kaggle GPU compatibility failure cannot be
inferred from that excerpt.

The lack of an initialization message before CSV loading was another relevant
difference: FedPLVM identifies the experiment early; the earlier FedTGP script
printed its dataset status only after loading the CSVs. This made the startup
interval harder to interpret.

## Corrections

| Area | Verified reference | FedTGP change |
| --- | --- | --- |
| Input audit | FedPLVM cell 0; same recursive root as canonical references | Reused the reference cell with method/paper labels substituted; scans `/kaggle/input/`, uses `[FOUND]` / `[MISSING]`, matching spacing and flushed output |
| Exporter | FedPLVM cell 1, canonical workbook layout | Exact copy with FedTGP method identifiers; retains BERT, seven metrics, final-only summaries, Segoe UI and existing worksheets |
| Initialization | FedPLVM main-driver output | Prints the same initialization structure before CSV loading, with FedTGP settings |
| Simulation/progress | FedPLVM common logging structure | Separate common rounds/batch line and method-hyperparameter line; matching active-client/window lines and round metrics with flushed output |
| Runner | FedPLVM cell 3 | Uses `STARTING TRIAL [i/N]`, multiline unbuffered Python commands, then the reference suite-end exporter and workbook listing |
| Final inspection | FedPLVM cell 4 and previously authorized basic checks | Matching final-only title, banners, field widths and PASS/MISSING lines; retains only basic tensor-dictionary/final-round/metric checks |

The current fifth-cell sample paths and all 16 Track B experiment entries were
preserved. Each group still defaults to all three canonical Dirichlet modes,
for 48 configurations. CIC uses T=10; Trust uses T=30. Method-specific CLI
settings remain unchanged. The simulator still saves completed split summaries
as before; this comparison did not alter its output schema or checkpoint writes.

FedPLVM's older Trust ID division by 100 and its incomplete local resolver
fallbacks were not copied. FedTGP already uses the user-required max-ID
preprocessing from FedAvg and the original universal resolver from the user's
section 6. The canonical classifiers, data windows, label rules, metric
function, and actual FL computations were preserved.

This preprocessing difference is numerically material, not just a different
spelling of the same operation. Inspection of only the ID columns in the local
training CSV found max(Trustor)=94 and max(Trustee)=95. Division by 100 therefore
produces maxima 0.94/0.95; the required max-ID normalization produces 1.0/1.0.
Consequently, a successful FedPLVM execution does not establish preprocessing
equivalence to the current benchmark specification. Existing cross-method
benchmark results should not be claimed fully standardized on this basis.
FedPLVM remains unchanged; reconciliation belongs to its explicitly authorized
scope. Evidence: `scratch/fedtgp_standardization/trust_id_stats.json`.

The shared-test fleet evaluation cost is a separate methodological distinction:
FedTGP retains private client models and evaluates their nearest-prototype
predictions. A comparison with a method that evaluates one aggregated model
does not justify changing FedTGP into model averaging. No timing prediction
or GPU benchmark conclusion is made here.

## Verification

24 focused records passed in
`scratch/fedtgp_standardization/validation_results.json`:

- Five code cells, exact writefile headers, ASCII-only source, zero forbidden
  tracking tokens, and all five extracted cells compiled with py_compile.
  Script cells had only writefile headers stripped; other cells used IPython's
  actual input transformer.
- Notebook metadata and existing outputs were preserved.
- The complete simulator AST is identical before/after when print statements
  are removed. Thus all FL algorithms, classifiers, preprocessing, resolver,
  optimizer settings, evaluation computations, JSON writes and checkpoint
  computations are unchanged by this standardization.
- First-cell and exporter source match FedPLVM exactly after stated method and
  paper-label substitutions.
- The actual first-cell audit discovered four CSVs and all 12 partition maps in
  a synthetic directory tree matching the user's nested mount.
- The unchanged actual resolver selected that nested fixture for both datasets
  and K=10/100. Both datasets also resolved existing real local CSV/partition
  paths. These local presence checks are not real-data training.
- Execution of the actual transformed runner with shell calls captured verified
  16 command groups, correct T values and method arguments, all three default
  modes, numbered reference output, and suite-end export/list commands. No
  captured shell command launched a full benchmark.
- Fresh standalone Python processes ran two BERT CPU rounds for both schemas
  on synthetic CSVs using the canonical local fallback layout. Those tests used
  K=10, batch=8, S=2; production settings remain batch=512 and S=100. The
  initialization message appeared before loaded-dataset and round output.
- The fifth cell inspected four minimal synthetic final checkpoints and emitted
  the simple reference PASS format without prototype regeneration.
- The copied exporter generated the styled BERT workbook with final macro-F1
  0.24 despite an earlier trajectory value of 0.99. An initial test assertion
  referenced the wrong spreadsheet coordinate; the test was corrected to locate
  the Macro-F1 header. No production exporter correction or training repeat was
  needed for that test-only error.
- All four reference notebook hashes remained unchanged.
- Verified the retained FedAvg max-ID preprocessing against the actual local
  training ID columns and recorded the older reference discrepancy explicitly.

An independent read-only comparison confirmed the shared templates, CLI flags,
coverage, simple final cell and unchanged simulator logic. Evidence is in
`scratch/fedtgp_standardization/independent/shared_comparison.md`.

No live Kaggle filesystem access, GPU execution, full benchmark, or K=100 GPU
memory measurement was performed. The supplied T4/PyTorch information remains
user-reported. These checks establish the local corrections and execution
contracts, not an unobserved successful Kaggle run.
Synthetic checkpoint binaries were removed after validation; logs, input
fixtures, JSON evidence and the sample workbook remain. Cleanup scope is
recorded in `scratch/fedtgp_standardization/fixture_cleanup.json`.

Current notebook SHA-256:
`fa43908a30aaff57efe5dda8922eddc5bc594e4a5c51861fc4d73d040167c01a`.

## Applying the correction in Kaggle

Use the updated `federated_train_src/Src/FedTGP.ipynb` as the Kaggle notebook
source, or copy its updated cells into the Kaggle copy. Local file edits do not
change an already uploaded notebook automatically. Run the audit and writefile
cells so the corrected source is written to `/kaggle/working` before executing
the runner. The first cell should report FOUND under the supplied mount when
the expected CSVs and partition files are present there.
