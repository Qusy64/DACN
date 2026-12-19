# FedSA DAGSNet seed42 workstation package

Date: 2026-11-20 (Asia/Saigon). Current user scope: only FedSA, DAGSNet and seed42.
The user performs all workstation access, uploads, environment provisioning,
job submission and backup privately. No school credentials are needed here.

## Source preservation and methodology

The Kaggle notebook is unchanged. The package carries a source snapshot and
hashes. Its generated Python preserves every original classifier, client/server,
loss, evaluation, preprocessing and resolver definition verbatim. Removing only
the four optional path arguments and their dispatcher restores the whole original
executable AST. The embedded Excel exporter is also verbatim; its sheet builders
are called with run-specific input and output instead of global Kaggle discovery.
No other FL implementation or classifier was modified or trained on real data.

The shared compact DAGSNet v2, calibrated trainable head, persistent private Adam,
class-balanced focal classification, original regularization/contrastive terms,
prototype aggregation/EMA and mean-client-confusion-matrix evaluation remain.
Full-fleet testing still scales with K. The inherited scientific qualifications
in FedSA_DAGSNet_implementation.md remain; this migration does not establish exact
agreement with every printed paper equation or recovered unavailable author code.

## Inputs and campaign

The four processed CSVs and 12 existing client maps are copied without changes.
A real read-only audit checks all headers/taxonomies, row counts, map bounds,
client IDs, disjoint/exhaustive training-row coverage and usable windows for
every client. CIC has1126571train/281648test rows (281633test windows); Trust
has157063train/39266test rows (39251test windows). No transforms or partitions
were fitted, regenerated or altered. Checksum evidence is in input_audit.json.
The historical local Kaggle-upload Trust CSVs have identical feature rows and
ordering; their missing multiclass column is exactly reproduced by the existing
notebook fallback labels. Actual remote Kaggle inputs were not inspected; the
historical upload folder has no combined CIC CSVs for a bytewise comparison.

Twelve production scenarios cover both datasets, K10/K100 and all three alphas.
Seed42, batch64, E1, lr0.001, lambda1=.1, lambda2=.01, lambda3=1, EMA=.9,
window16, original train/test strides and T10/T30 are explicit. One-alpha jobs
bound restart scope. A separately labeled one-round pilot is never counted as
a completed benchmark. Other seeds and the other missing methods are not run.

## Slurm, storage and backup

Launchers use normal, one2g.35gb MIG slice,8CPU,64G RAM and a72-hour ceiling.
Private account/environment details are filled by the user in a private file.
The submitter creates log directories before sbatch and passes an absolute
working directory, retains GPU visibility and propagates failures. It blocks
submissions within one hour or before the previous execution has a matching
verified backup receipt, and checks10GiB free space. Account-wide policies and
driver/runtime availability must still be checked privately on the real cluster.

Every job retains raw JSON, full metrics/Excel, source/configuration/environment,
all round checkpoints and the final compressed fleet. Ordinary round checkpoints
represent client0 and anchors; they are neither a full fleet nor automatic
optimizer/RNG resume state. Packed final fleet semantics remain unchanged.

The laptop PowerShell helper defaults to the requested DACN/HPC_Backups folder.
It confirms terminal scheduler state, seals stable outputs including Slurm logs,
downloads the entire run to staging, checks SHA256/size/file coverage, moves the
verified local copy and uploads a receipt. Failed transfers/checks retain original
remote outputs. Explicit -ClearRemote deletes only the matching verified run,
with containment/symlink checks and another checksum/receipt comparison. Shared
data, code, environments and receipts remain. Transfer retries recopy files;
they do not promise byte-offset resume. Backup is user-initiated, not unattended.

The local consolidator requires12verified completed production backups and
rejects duplicate attempts, mixed seeds/settings/source versions, missing cases
and implicit report overwrite. It preserves the canonical three-sheet format,
full micro/macro/weighted metrics, MCC, class diagnostics and labeled fractional
raw matrices. Saved final-round metrics are exported without recomputation.

## Validation and limits

Twenty-one grouped checks passed. Twelve native T2 CPU portable configurations
cover both fleets/schemas/all split names with finite checkpoints and packed
fleet structure. Six K10 configurations match the original's12round checkpoint
pairs, final packed fleets and complete metrics except timing. All five earlier
classifiers match ten T1 CPU checkpoint/metric pairs on both schemas. Batch64
classifier outputs, gradients and BN/parameter state match on both schemas.
Actual package runner CPU pilots pass on both synthetic schemas. All12native
fixture reports reopen with identical metrics, labels, raw matrix values and
Segoe UI formatting. No full real-data training was performed.

All15Bash scripts pass bash -n (read-only checks outside the Windows sandbox,
because sandboxed MSYS/WSL startup is blocked). PowerShell parses and its actual
backup helper is exercised with local SSH/SCP mocks: valid copy/receipt/cleanup,
corrupt-transfer refusal and sibling preservation. Pure-Python checks reject
bad receipts, changed files and traversal paths; mocked submission checks cover
working directory/log/account forwarding, rate limits and pending backups.
Both consolidated workbooks reopen with full coverage using explicitly expanded
T10/T30 REPORTING fixtures, not native final-round training. Missing/duplicate/
mixed-seed cases and output overwrite are rejected.

Evidence: scratch/fedsa_workstation/validation.json, delivery_validation.json,
bash_checks.json, synthetic_results.json and CPU logs. The package contains the
small validation summaries; disposable training weights are removed.

No SSH connection, actual Slurm submission, GPU execution or complete benchmark
ran. Local checks do not prove cluster wheel availability, GPU numerical parity,
full-data convergence/runtime or that any job fits72hours. The next step is the
user's private environment setup and CUDA pilot, followed by the12seed42 cases.
