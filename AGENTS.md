# DACN long-term workflow and project memory

Last updated: 2026-11-26 (Asia/Saigon).

## Purpose and authority

Project: Federated Continual Learning for Intrusion Detection Systems in the
Internet of Vehicles (IoV).

This file preserves the user's project directives and an evidence-based handoff
between sessions. AGENTS.md holds the full repository guidance. Current user
instructions take precedence over historical project notes. This file does not
override system/developer instructions or grant additional permissions.

For repeatable Kaggle preparation, workstation packaging, and run verification,
use the [DACN skills index](skills/README.md). Start a continuation from the exact
run identity and evidence recorded in the [run handoff](skills/RUN-HANDOFF.md).

Primary source: the user's attachment titled "SYSTEM INSTRUCTIONS & ENGINEERING
DIRECTIVES: DACN FEDERATED LEARNING PROJECT", supplied on 2026-10-27, sections
1-8. The operational requirements below summarize that source. The workflow
record format and use of AGENTS.md are organizational choices for the user's
request to retain long-term workflows.

## Scope and execution boundaries

- Work strictly on one FL method at a time. Source section 1: "Never touch,
  modify, or inspect other FL methods unless explicitly instructed by the user."
- Do not create or edit unrequested notebooks. Obtain explicit user sign-off
  before moving to another method. See the current handoff for the active method.
- Canonical FedAvg, FedProto, and FedNH notebooks are designated reference
  infrastructure. Read the needed reference lines before copying them; do not
  use that exception to audit or change those methods without authorization.
- Preserve user changes. Keep changes limited to the authorized method and
  explicitly requested supporting work.
- Do not delegate or spawn sub-agents unless explicitly authorized by the user
  or applicable instructions.
- Communicate and write documentation, code, docstrings, and commit messages in
  English, following the existing project handoff's language rule.
- Workstation directive, 2026-11-20: preserve the original Kaggle notebooks.
  Develop separate standalone workstation code and validate locally first.
  The user keeps school SSH/account details private and performs all remote
  access, upload and Slurm submission; never request those details again.
  Current authorized workstation preparation is TFL seed 2042 with all
  six benchmark backbones. Preserve the separate seed-42 packages and
  benchmark results.
- Local-first enforcement,2026-11-20: the user explicitly rejected additional
  Slurm smoke/resource probes before local program validation. Test the actual
  delivered program locally and report the evidence first. Do not direct the
  user to submit repeated exploratory jobs; any later resource/environment
  preflight should accompany the intended experiment within university limits.
- Workstation storage is approximately60GB. Back up every execution to the
  user's laptop under C:/Users/vanqu/Hoc_tap/DACN/HPC_Backups. Verify complete
  file coverage, sizes and SHA256 before any run-directory cleanup. Retain
  originals on failed/offline transfers; preserve code, data and environments.

## Mandatory HPC procedure: five ordered steps

User directive, 2026-11-20: follow Section 6, "Recommended Usage Procedure",
of Huong_Dan_Su_Dung_Tai_Nguyen_HPC-4.docx.pdf for every workstation job.
The guide calls this procedure recommended; the user makes it MANDATORY for
this project because the workstation is shared across the university.

1. Choose resources. Establish the workload and VRAM requirement, then select
   small, normal or large within the documented limits. Explain the proposed
   GPU slice, CPU count, RAM and wall-time to the user. Distinguish measured
   needs from assumptions. Do not automatically request every maximum merely
   because the limits permit it; the guide recommends starting with normal
   when the workload is uncertain and adjusting from actual usage evidence.
2. Prepare the script and inputs. Complete local validation first. Verify the
   .sh script's partition, account and GRES, configured Python interpreter,
   dependencies, code, data, output paths and package checksums. Keep all
   project files and environments within /datastore/quyennh/VanQuy. Explain
   preparation separately from execution. Do not invent an installation or
   login-node provisioning policy where the guide is silent; flag that gap.
3. Submit the intended job through sbatch. Before providing any command that
   queues work, explicitly label it as a REAL SUBMISSION, including wrappers
   such as bash submit_suite.sh. State the experiment scope, number of Slurm
   jobs, requested resources and time limit. The user controls submission and
   must have explicitly requested or confirmed that submission after reviewing
   the intended job. A clear existing go-ahead suffices; do not ask twice for
   the same authorization. Never hide submission inside preparation commands.
   Observe the one-hour submission interval, account concurrency and pending
   job limits, including activity through other projects on the same account.
4. Monitor the submitted job. Follow the guide's squeue -u $USER or scontrol
   show job JOB_ID workflow. Distinguish pending, running and terminal states.
   A queued job is not training. Respect the user's pacing and do not submit
   additional exploratory or replacement jobs without their instruction.
5. Read and verify results. Inspect the .out and .err files in the configured
   log directory (the guide uses logs/), final scheduler state and resource
   usage. Verify actual final-round artifacts before claiming success. Back
   up results, Excel files, logs and checkpoints to the laptop and verify the
   complete backup before any authorized cleanup of workstation run files.

Keep instructions focused on the current step. Do not combine environment
preparation, submission and cleanup into an unlabeled command block. All
computational workloads must use Slurm; do not run training on the login node.

## Scientific grounding and canonical reuse

- User objective clarification, 2026-10-29: "The goal is to validate their
  approach within our own context" and "the architecture, processing methods,
  and core algorithms must be exactly right". Original datasets/results need
  not be reproduced. Preserve the specified canonical backbone architectures,
  benchmark processing, and the selected paper/author-code algorithm target.
  Minor context adaptations must be explicit, justified, and compatible with
  these requirements; they are not permission to silently redesign a method
  or change unrelated shared infrastructure. Distinguish faithful core-method
  implementation from reproduction of the source paper's entire pipeline.
- Source section 1: "All shared infrastructure MUST be copied verbatim from
  verified canonical baselines (FedAvg.ipynb, FedProto.ipynb, FedNH.ipynb)."
- Only the active method's mathematics, losses, and communication protocols may
  differ. Do not redesign preprocessing, windows, label encoding, backbone
  implementations, logging, evaluation, metric schemas, or checkpoint formats.
- User reinforcement, 2026-10-29: "We require uniformity across all experiments"
  and "the only elements permitted to vary are the methods being applied".
  Reuse the same canonical five-cell structure and shared output templates,
  including experiment banners, headings, spacing, field order, progress lines,
  and report formatting. Do not introduce per-notebook cosmetic variations.
  Method/classifier substitutions and their necessary algorithm-specific code
  must be identifiable separately from unchanged shared infrastructure.
- User reaffirmation, 2026-10-29: "I need consistency. That is MANDATORY."
  Treat canonical consistency as a mandatory acceptance criterion, not a style
  preference. In particular, the fifth cell (index 4) must retain the canonical
  checkpoint inspection: presence, loading, final round, valid state dictionary,
  and final macro-F1. Do not expand it into a method-validation suite.
  Prototype regeneration/equality assertions, full model reconstruction,
  cross-artifact consistency checks, and other deeper validation belong in
  separate validation scripts. Passing scientific tests does not excuse changes
  to shared notebook behavior or output.
- Ground algorithm formulas and hyperparameters in the source paper and official
  implementation. Cite exact sections or quotations for claimed requirements.
- Distinguish user requirements, source claims, engineering proposals, and
  verified observations. Never invent results or treat documented completion as
  independently verified. If a specification omits a needed detail, state:
  "The specification is silent on this detail" and identify the missing evidence.
- Preserve temporal order and test-set integrity. Do not fit transforms on test
  data. Use the canonical pipeline rather than introducing new preprocessing.
- Historical CLAUDE.md describes different input windows and model budgets.
  Those descriptions do not supersede the latest user benchmark specification.

## Fixed benchmark specification

All backbones project to latent_dim = 128. Fleet sizes K = 10 and K = 100.
Evaluate every canonical split: dirichlet_alpha_0.5, dirichlet_alpha_0.1,
dirichlet_alpha_0.01.

| Dataset key | CSV files | Target | Window | Train stride | Test stride | Final round T |
| --- | --- | --- | --- | --- | --- | --- |
| ciciov | ciciov2024_train.csv / ciciov2024_test.csv | specific_class | 16 | 4 | 1 | 10 |
| trustiov | trust_iov_train.csv / trust_iov_test.csv | multiclass_attack_type | 16 | 2 | 1 | 30 |

- CIC-IoV2024 features: DATA_0, DATA_1, DATA_2, DATA_3, DATA_4, DATA_5,
  DATA_6, DATA_7.
- Trust-IoV features: Trustor, Trustee, Experience of Interaction, Frequency of
  Interaction, Timeliness of Interaction, Quality of Received Message, Total Trust.
- Trust-IoV classes: BENIGN, ON_OFF, OPPORTUNISTIC, SELF_PROMOTING. Copy label
  encoding from the canonical baseline.
- Apply canonical preprocess_trust_iov_df: normalize IDs by maximum ID, min-max
  scale interaction statistics, and fill trust values with medians.

| Backbone | User-specified approximate budget and structure |
| --- | --- |
| StandardMLP | 134k; three Linear-BN-LeakyReLU-Dropout layers |
| Standard1DCNN | 160k; three Conv1D-BN-LeakyReLU blocks and AdaptiveAvgPool1d |
| StandardGRU | 145k; two GRU layers, hidden_dim = 112, bidirectional = False |
| LightweightBERT | 3.20M; four encoder layers, d_model = 256, four heads, d_ff = 1024, GELU, window = 16 |

Budgets are reference descriptions, not permission to alter canonical models.

LightweightBERT paper qualification (verified 2026-10-29): Fed-CALiBER Section
IV-A specifies four encoder layers, hidden256, four heads, FFN1024. The current
canonical backbone preserves those reduced dimensions, but uses continuous
16-frame inputs, an extra128-D benchmark projection, and supervised training
from initialization. The paper instead uses BPE-tokenized CAN messages (max32)
and MLM pretraining. Do not claim complete original-pipeline reproduction from
matching encoder dimensions alone. No backbone change is authorized by this
clarification. Evidence: reports/audits/LightweightBERT_FedCALiBER_architecture_note.md.

### Experiment tracks

- Track A: prior MLP/CNN/GRU benchmarks are already validated; run only
  LightweightBERT over the four dataset/fleet combinations.
- Track B: newly introduced method; run all four backbones over the four
  dataset/fleet combinations (16 model/dataset/fleet combinations).
- Both tracks require all three Dirichlet splits. Do not omit split coverage
  because the suite is described as "4 trials" or "16 trials".
- Determine track from evidence for the selected method; do not infer it for
  pending methods from notebook existence alone.
- For an explicitly authorized new classifier (EXLSTM on 2026-11-04;
  DAGSNet on 2026-11-11), use the
  same four-group/three-split Track A extension for that classifier; retain the
  existing classifier definitions and avoid silently rerunning prior suites.

## Paths and standalone execution

- Notebooks: federated_train_src/Src/<Method>.ipynb.
- Kaggle input audit: use the canonical recursive root /kaggle/input/.
  User-reported mount (2026-10-29):
  /kaggle/input/datasets/quangduyduy/iov-federated-benchmark-data.
  The earlier /kaggle/input/iov-federated-benchmark-data/ shorthand must not
  restrict file discovery to that fixed directory. Audit and simulator must
  recognize the same attached input layout.
- Multi-account requirement, explicitly stated 2026-10-29: follow FedPLVM's
  account-independent Kaggle workflow. Discover inputs recursively below
  /kaggle/input/ and write generated scripts/results below /kaggle/working/.
  Never hardcode a Kaggle username, account-specific mount prefix, or assume
  the dataset is directly under /kaggle/input/. The reported mount above is
  historical evidence, not a configuration to copy into notebook code.
- Use the exact user-supplied universal resolve_paths implementation from
  section 6 or its verified canonical copy; do not reconstruct it from memory.
- Required partition layout:
  .../federated_partitions/{dataset}/k{clients}/client_indices_dirichlet_alpha_{alpha}.json.
- Never invent directories such as dirichlet_alpha_0.5_k10.
- Preserve the resolver's Kaggle/local CSV, partition, and output fallback order.
  Local locations include Data_Clients/processed, data/processed,
  reports/partitions, Data_Clients/federated_partitions, data/federated_partitions,
  and reports/federated_results, as defined in the canonical function.
- Preserve the canonical partition fallback: first client_indices_{mode}.json,
  then *client_indices_{mode}*.json, otherwise raise FileNotFoundError.
- Workstation disk cleanup, 2026-12-09 (approved by the user). Thirty-three frozen package folders
  under workstation/ were deleted after verifying that each matched its release ZIP: SHA-256 sidecar,
  file names, sizes and CRC-32. The deleted folders are all FedNH, FedMRL, FedSA, FedTGP, FedKD, K500,
  CAFedCL, FedCD, FedLSA, FedPLVM, MPFedCL, TFL and HC-FedIoV V2 folders, except the ones kept below.
  - To restore a folder, unzip workstation/releases/<name>.zip. For FedMRL_mixed_3seeds use
    FedMRL_mixed_3seeds_r2.zip and rename the top folder.
  - Kept folders:
    - HCFedIoV_V3_mixed_3seeds and HCFedIoV_V3_seed{42,1042,2042}_all;
    - FedProto_mixed_3seeds and FedTGP_seed1042_all, which are V3 builder references;
    - HCFedIoV_seed42_all, which supplies the harness data and V1 core;
    - FedSA_DAGSNet_seed42, which holds 7 suite-patch and generated files that are in no ZIP.
  - Results remain in HPC_Backups.
  - The same day, the V2 mixed intermediate checkpoints in HPC_Backups were deleted; the final
    round of each run was kept.
- HC-FedIoV V3 backup cleanup, 2026-12-10 (approved by the user): 1710 intermediate round
  checkpoints (12.8 GB) were deleted from HPC_Backups/HCFedIoV_V3_mixed_3seeds and
  HPC_Backups/HCFedIoV_V3_seed42_all. The final round_XX.pt, server_state_latest.pt, results JSON
  and workbooks of every case were kept. The V3 package folders under workstation/ were kept.

## Required five-cell notebook layout

All five cells are code cells; indices are zero-based.

| Cell | Required content |
| --- | --- |
| 0 | Environment and CSV/Dirichlet partition presence audit |
| 1 | Starts exactly with %%writefile /kaggle/working/export_reports.py followed by a newline |
| 2 | Starts exactly with %%writefile /kaggle/working/<method_lowercase>.py followed by a newline; complete standalone simulator |
| 3 | Experiment runner invoking !python -u /kaggle/working/<method_lowercase>.py and the report exporter |
| 4 | Final checkpoint audit for round_{T:02d}.pt, valid state dictionaries, and final macro-F1 |

## Evaluation, checkpoints, and reporting

- Source section 1: "All reporting, JSON summaries, Excel spreadsheets, and
  conclusions must evaluate models strictly at the final communication round (T)."
- No oracle selection, peak-metric reporting, or best-model tracking. Modified
  benchmark notebook source must contain zero occurrences of the token `best_`.
  This explanatory guidance file is not benchmark code and names the forbidden
  token so it can be checked accurately.
- Preserve every round_{r:02d}.pt checkpoint for trajectory audits.
- Copy canonical evaluation tracking verbatim: mean client loss (0.0 when no
  client losses), eval_metrics augmented with round/train_loss/elapsed_s, and
  append the same dictionary to round_history. Do not filter metric keys or
  replace it with an ad-hoc schema.
- Preserve checkpoint keys: round, method, model_name, dataset, mode,
  num_clients, model_state_dict, eval_metrics, class_names. Canonical model
  tensors are CPU clones from the server model state dictionary. Do not silently
  force a different method-specific state representation without evidence.
- Preserve exact 80-character banners: "=" * 80 or "#" * 80. Copy canonical
  progress print statements rather than rewriting them.
- Modified notebook source must be ASCII-only. Terminal Greek identifiers must
  use ASCII names such as alpha, tau, lambda, mu, sigma.
- Reports use multi-sheet Excel with Segoe UI and seven metrics: Accuracy;
  Macro Precision, Recall, F1; Weighted Precision, Recall, F1.
- FedCD, CAFedCL, FedLSA, MP-FedCL, FedSA, FedPLVM, FedNH, TFL, FedTGP and FedMRL reports
  also include
  micro precision, recall, F1 and MCC
  in the final summary and trajectory. For single-label result JSON without
  separate micro scores, use the saved overall accuracy for those three metrics.
- Every completed benchmark configuration with valid result JSON must appear
  in its dataset's Excel workbook. Include every enabled classifier in the
  final-round summary, trajectory, and confusion matrix sections when the
  corresponding data is present. JSON and checkpoints are additional artifacts.

## Per-method workflow and acceptance

1. Read this file, applicable directory instructions, and the latest user task.
   Record the selected method, authorized scope, and track. If no method has
   been selected, do not inspect method implementations to choose one yourself.
2. Read the selected method's source evidence and the necessary canonical
   reference lines. Identify exact algorithm changes and any unresolved conflict.
3. Modify only authorized files. Preserve the canonical shared infrastructure.
4. Programmatically validate before delivering a modified notebook:
   - Exactly five code cells with the required writefile headers and newlines.
   - Extract Python bodies and run python -m py_compile. Strip only writefile
     headers from script cells; transform notebook magics/shell syntax in the
     audit copy using IPython before compiling other cells. Preserve the actual
     notebook's required magics. Record how compilation was performed.
   - Zero `best_` occurrences and zero non-ASCII characters in notebook source.
   - Smoke-test resolve_paths for ciciov and trustiov. Distinguish fixture-based
     tests from resolution against real data; document absent datasets honestly.
   - Check runner coverage for the selected track and all three splits.
   - Run the embedded Excel exporter against representative result JSON for
     every enabled classifier, dataset, fleet and split. Reopen the generated
     workbooks and verify that their sections include the expected rows and
     that summary metrics match the final round. A successful file write alone
     does not establish reporting coverage.
   - Compare shared notebook sections and console-output templates against the
     selected canonical reference, allowing only the stated method/classifier
     substitutions. Resolve unexplained formatting or structural differences
     before delivery; syntax and scientific checks alone are insufficient.
   - Perform relevant method-specific checks without claiming a syntax check
     proves training correctness.
5. Run authorized experiments in the available environment. Do not describe
   local smoke tests as completed Kaggle/GPU benchmark runs. Verify final-round
   checkpoints and report consistency when results are actually available.
6. Report changes, validation evidence, remaining limitations, and artifact paths.
   Update the record below. Await explicit sign-off before switching methods.

## Reported project status (not independently verified)

Source: latest user directives, section 7, received 2026-10-27.

| Method | Reported status | Suite |
| --- | --- | --- |
| FedAvg | Complete | Canonical reference |
| FedProto | Complete | Canonical reference |
| FedNH | DAGSNet integrated and locally validated 2026-11-15; inherited author-code qualifications retained; GPU benchmark pending | Canonical shared reference; four active DAGSNet groups x three splits; earlier twenty entries retained as comments |
| FedCD | User reports DAGSNet run finished 2026-11-11; final GPU artifacts pending review | Four DAGSNet groups x three splits configured; actual completed coverage remains unverified |
| CAFedCL | Prior suites user-reported finished; identical FedCD DAGSNet integrated and locally validated 2026-11-11; new GPU benchmark pending | Four active DAGSNet groups x three splits; prior twenty groups retained as comments |
| FedLSA | Prior EXLSTM runs user-reported complete; DAGSNet integrated and locally validated 2026-11-14; inherited paper qualifications retained; GPU benchmark pending | Four active DAGSNet groups x three splits; prior twenty entries retained as comments |
| FedSA | Separate DAGSNet seed42 workstation package locally validated 2026-11-20; Kaggle notebook unchanged; actual HPC/GPU run pending | Twelve seed42 configurations, individual Slurm launchers and verified laptop backup; inherited method qualifications explicit |
| FedPLVM | DAGSNet integrated and locally validated 2026-11-15; inherited fidelity qualifications retained; GPU benchmark pending | Four active DAGSNet groups x three splits; earlier twenty entries retained as comments; prior benchmark completion unverified |
| FedTGP | EXLSTM integrated and locally validated 2026-11-10; user-authorized EXLSTM/CIC rate adaptation; GPU benchmark pending | Four active EXLSTM groups x three splits; all earlier classifiers retained |
| FedMRL | DAGSNet integrated and locally validated 2026-11-16; inherited method qualifications retained; GPU benchmark pending | Four active DAGSNet groups x three splits; earlier twenty groups retained as comments |
| TFL | DAGSNet integrated and locally validated 2026-11-15 under the existing documented reconstruction; GPU benchmark pending | Four active DAGSNet groups x three splits; earlier twenty entries retained as comments |
| MP-FedCL | DAGSNet integrated and locally validated 2026-11-14; inherited benchmark qualifications retained; GPU benchmark pending | Four active DAGSNet groups x three splits; earlier twenty entries retained as comments |
| FedPCL | Pending; do not touch until instructed | Undetermined |
| FPL | Pending; do not touch until instructed | Undetermined |

Historical conflict: CONTEXT_HANDOFF.md section 3 claims nine methods were fully
benchmarked and master Excel reports audited. This differs from the latest user
status table. Do not erase that history or silently equate earlier benchmark
coverage with the current classifier suite. Use the latest user table for current
scope; reconcile artifact evidence only when the relevant method is authorized.
No notebooks, checkpoints, or benchmark reports were inspected to verify these
claims during this workflow-document task.

## Current handoff and maintenance

- **LATEST (2026-12-18): Trust-IoV improvement work.** Start with
  [TRUST_IOV_HANDOFF_2026-12-18.md](TRUST_IOV_HANDOFF_2026-12-18.md): standing rules, the switch to the EPISODE
  partition for every Trust-IoV experiment (user decision), tier 13-21 results, the FedGen-style result to verify,
  harness options and the workstation state (tier-16 grid job to cancel, unshipped 16E package).

- HC-FedIoV improvement handoff, 2026-12-06. Start with
  [HCFEDIOV_IMPROVEMENT_HANDOFF.md](HCFEDIOV_IMPROVEMENT_HANDOFF.md) for the
  current V1 evidence, open issues, and acceptance criteria for the next version.
  Use the dated entries below as historical records of package and run status.

- HC-FedIoV V4 packages, 2026-12-10. V1, V2 and V3 packages and results are
  unchanged. Development evidence is under `scratch/hcfediov_v2` (tier-4 screen:
  `tier4_jobs.json`, `tier4/`, `tier4_report.py`).
  - Fixed protocol (user rule): CIC 10 rounds, Trust 30 rounds, same data; every
    client trains a full local epoch on all its windows every round. Only the FL
    method changes.
  - V4 = V3 without the deployment EMA, plus:
    - subsampled eval-mode prototype pass after full training (per class
      max(ceil(0.25 n_c), min(n_c, 32)) windows, generator seeded by
      seed*1000003 + round*1009 + client; uploaded supports are the full counts);
    - server-side calibrated inference head per model family (CCVR-style,
      diagonal covariance; clients upload per-class mean-norm and diagonal
      variance; 1000 virtual features per class, 100 Adam steps, lr 1e-3,
      generator seed + 99991). Training keeps using the anchors.
  - Headline scope is the calibrated fused model; `diagnostic_anchor_head` (same
    models on the anchors) must be reported next to it.
  - Packages `workstation/HCFedIoV_V4_mixed_3seeds` (builder
    `hpc/prepare_hcfediov_v4_mixed_3seeds.py`, Slurm job `hcfv4_mix3`) and
    `workstation/HCFedIoV_V4_seed42_all` (builder
    `hpc/prepare_hcfediov_v4_seed_all.py --seeds 42`, templates
    `hpc/templates/hcfediov_v4_seed_all`, Slurm job `hcfv4_s<seed>`). Seeds 1042 and
    2042 were built on 2026-12-13 with the same core, simulator, settings and data as seed 42.
  - Validation was CPU-only:
    - `calibrate_head` and the prototype subset are bit-identical to the
      tier-4 harness;
    - V4 with a full prototype pass reproduces V3's `diagnostic_raw_global`,
      train loss and model bytes exactly over a 3-round mixed pilot case;
    - an interrupt-and-resume test gave identical metrics, states and heads;
    - an 18-case 3-round mixed pilot completed with both workbooks;
    - labeled homogeneous smoke cases passed for all six backbones (CIC K=10
      and Trust K=100), including `run_case.py` validation and export;
    - both release ZIPs were extracted fresh and passed `verify-package`.

    CUDA runtime is unmeasured. The user uploads and submits.

- HC-FedIoV V4W, 2026-12-15: INVALID, CANCELLED, DELETED before upload.
  - Design: each client kept its V4 rows and target rows, but read the 15
    context frames of every training window from the shared train stream, so
    it read raw features of rows assigned to other clients.
  - Why invalid: that is cross-client data leakage. A real FL client cannot
    see other clients' rows; it only ran because the simulator holds the whole
    training set in one process. It also mixed two views of the partition
    (targets local, context global).
  - The package, release ZIP, checksum and builder were deleted on the user's
    confirmation. V4 and all earlier results are unaffected (they build
    windows from `train.iloc[rows]` only).
  - The only valid route to fix the Trust window mismatch is a new partition
    where each client holds contiguous time segments, applied to every method;
    that changes the dataset protocol and needs the instructor's decision.

- Trust-IoV 4-class restore packages, 2026-12-16.
  - Context: the user deleted all Trust-IoV checkpoints in HPC_Backups and on the
    workstation (results JSON, workbooks, logs and configs remain). The
    instructor requires keeping the 4-class Trust experiments, so the 736
    deleted workstation runs are re-run with the unchanged 4-class label.
    Kaggle-run experiments are out of scope; HC-FedIoV: V4 only. Plan and case
    list: `docs/trust_binary_rerun_plan.md`.
  - Builder `hpc/prepare_trust_restore_4class.py` makes 32 packages
    `<original>_trust_restore` (22 homogeneous, 10 mixed) from the verified
    release ZIPs (FedSA_DAGSNet_seed42 from the kept workstation folder, i.e. ZIP
    plus suite patch). Each package's PACKAGE_MANIFEST matched the manifest
    recorded in its HPC_Backups runs (FedSA_DAGSNet: per-file match).
  - Only changes: an appended wrapper before the main guard of the suite
    coordinator that filters the original, unchanged case builder to
    `restore_scope.json` (derived from the Trust run folders in HPC_Backups);
    printed case counts in submit scripts; count fields of the four seed-42
    single-backbone coordinators; FedSA_DAGSNet per-case `submit.sh` disabled;
    updated manifests with the original kept under `provenance/`. Method code,
    data, partitions and settings are byte-identical (file-by-file diff).
  - Bundles: `hpc/prepare_trust_restore_bundles.py` with coordinator template
    `hpc/templates/trust_restore_bundle.py` make four one-job bundles for the
    homogeneous packages (S1, S2, S3 small 1g.18gb; N1 normal 2g.35gb, 8 CPUs,
    64G), each about 11-36 GPU hours estimated from the original runs, 72h limit.
    A bundle prepares each member exactly like the member's own submit and runs
    the members' own suite `_run` in turn, keeping each member's thread count;
    a failed member does not stop the next one. Mixed packages are submitted
    individually.
  - Validation (CPU, mocked Slurm): mock submission of all 32 packages and all 4
    bundles with real verify-package; a mock bundle execution reached each
    member's first Trust case and stopped only at the CUDA check; CPU pilots of
    all 10 mixed packages produced Trust-only workbooks. Releases in
    `workstation/releases/trust_restore_4class/`. CUDA runtime unmeasured.

- HC-FedIoV V3 mixed-fleet package, 2026-12-08. V1 and V2 packages and results
  are unchanged. Development evidence is under `scratch/hcfediov_v2`
  (`harness.py`, `compress.py`, tier-1/2 validation jobs and outputs in `tier1/`).
  - V3 = the V2 training rule unchanged, plus three changes:
    - The shared auxiliary model is on iff the registered fleet has two or more
      architecture groups. When the auxiliary model is younger than a group
      model, its logit weight ramps over 5 rounds. The ramp is unused in the
      fixed benchmark.
    - INT8 + per-tensor top-10% delta compression with client and server
      error feedback, in both directions. Round 1 is dense INT8.
    - Deployment EMA (decay 0.5) of the received global states.
  - Headline scope is the EMA-deployed fused model. `diagnostic_raw_global`
    must be reported next to it.
  - Package `workstation/HCFedIoV_V3_mixed_3seeds` (builder
    `hpc/prepare_hcfediov_v3_mixed_3seeds.py`, release
    `workstation/releases/HCFedIoV_V3_mixed_3seeds.zip`, Slurm job name
    `hcfv3_mix3`).
  - Validation was CPU-only:
    - unit checks of compression against the harness;
    - V3 with compression and EMA disabled reproduces V2 exactly over a
      2-round pilot case;
    - an interrupt-and-resume test gave identical results;
    - an 18-case 3-round pilot completed.

    CUDA runtime is unmeasured. The user uploads and submits.
  - Homogeneous V3 seed suites:
    - Packages `workstation/HCFedIoV_V3_seed{42,1042,2042}_all` (builder
      `hpc/prepare_hcfediov_v3_seed_all.py`, templates
      `hpc/templates/hcfediov_v3_seed_all`; Slurm job `hcfv3_s<seed>`).
    - `src/hcfediov_v3.py` is byte-identical to the mixed package, and the
      `hcfediov_v3` settings block is identical (the builder enforces both). The
      auxiliary model is disabled by V3's own rule, not by a setting.
    - Checkpoints hold both the raw global and the deployed EMA model.
    - Validation was CPU-only:
      - the V3 simulator with compression and EMA disabled reproduces the V2
        simulator exactly (CNN K=10 and GRU K=100, 3 rounds);
      - labeled smoke cases passed for all six backbones, including
        `run_case.py` validation and export.

- HC-FedIoV V2 candidate packages, 2026-12-06. V1 packages and results are
  unchanged. Development evidence is under `scratch/hcfediov_v2` (harness,
  Stage 1 validation on training-derived temporal splits, seed 42, sampled
  `max_train=128`; Stage 1b was stopped by the user; Stage 1c checked the shared
  auxiliary model).
  - Frozen V2: architecture-group full-state averaging, shared normalized class
    anchors with FedNH's EMA rule (s=30, rho=0.9), FedNH optimizer (SGD 0.01,
    decay 0.99, momentum 0.9, wd 1e-5, clip 10), class-balanced CE (beta 0.999).
    Mixed fleets add one StandardMLP averaged over all 100 clients, fused 0.5/0.5
    with the group logits. Replay, KD, drift control, prototype alignment and
    FedRS were dropped after ablation.
  - In homogeneous fleets V2 is the FedNH configuration plus class-balanced CE.
    FedNH does not support mixed fleets; the mixed V2 is an adaptation, not FedNH.
    Group averaging shares weights, unlike FedProto/FedTGP/FedSA.
  - Packages: `workstation/HCFedIoV_V2_mixed_3seeds` (builder
    `hpc/prepare_hcfediov_v2_mixed_3seeds.py`) and
    `workstation/HCFedIoV_V2_seed{42,1042,2042}_all` (builder
    `hpc/prepare_hcfediov_v2_seed_all.py`, templates
    `hpc/templates/hcfediov_v2_seed_all`). `src/hcfediov_v2.py` is byte-identical
    across all four. Headline scope: deployed group/global model; diagnostics:
    group-only, aux-only (mixed), and final-round local models.
  - Validation was CPU-only on sampled data: an 18-case mixed pilot, a mixed
    resume test with identical metrics, and smoke cases for all six backbones in the
    seed suite. CUDA runtime is unmeasured. The user uploads and submits.

- Approved static mixed-fleet benchmark, 2026-11-30. The five methods are
  FedProto, FedTGP, FedSA, FedMRL, and FedKD. Use CIC-IoV2024 (10 rounds) and
  Trust-IoV (30 rounds), with 100 participating clients each round and all
  three existing Dirichlet splits (alpha 0.5, 0.1, and 0.01). Reuse each
  dataset/alpha K=100 partition map for all methods and training seeds.
  Apply the same ordered assignment to numeric zero-based client IDs in
  every case: 0-15 StandardMLP, 16-31 Standard1DCNN, 32-47 StandardGRU,
  48-63 LightweightBERT, 64-79 EXLSTM, and 80-99 DAGSNet. Each client
  retains its assigned backbone and head. Preserve each method's inference
  rule and document its IoV-specific settings and paper/code differences.
  For the mixed-fleet FedSA suite, use the approved `lambda_2=1.0` and
  `alpha_ema=0.9999` for both datasets, every Dirichlet split, and every seed.
  Use one suite per method containing all three training seeds (42, 1042,
  and 2042), for 18 cases per method and 90 cases in total. Start each seed
  case with independent training state. Preserve its seed-specific results
  and checkpoints. Evaluate every client's final predictor on the common
  held-out set. Report fleet and per-backbone Macro-F1, with the mean and
  standard deviation over the three seeds for each method/dataset/alpha
  separately. Publish the three-seed summary once all three cases complete.
  Use the established workstation ZIP workflow. Validate locally, prepare
  a ZIP and checksum for each method suite, and keep staging separate from
  Slurm submission. The user uploads the ZIP, verifies and extracts it,
  runs the preflight, and submits using `sbatch` under the mandatory HPC
  procedure above.
  Produce one Excel workbook per method and dataset with three sheets:
  `Overview` contains per-seed final-round metrics and the three-seed mean
  and standard deviation by alpha, for the fleet and by backbone.
  `Round-by-Round` contains the full trajectory with alpha, seed, and round
  on each entry. Keep the previous `Confusion Matrix` layout for the final
  round, with actual classes as rows, predicted classes as columns, and a
  highlighted diagonal. Label each fleet or backbone block by alpha and seed.
  Average the clients' count matrices within that block, using all 100
  clients for the fleet block. Display counts with the previous `#,##0`
  Excel format and retain unrounded values. This count display supersedes
  the proposed row-normalized percentages. Keep the per-class diagnostics
  below each matrix. Compute fleet Macro-F1 from individual client scores.
  The supervisor's table examples define two cost outputs for the manuscript.
  Report communication by method with upload and download payload types
  and decimal KB per client per round at K=100. Report computational
  complexity by method for client work per round and server work per round.
  Proposed accounting: retain per-client/round protocol payload bytes, dtype,
  compression ranks, processed windows, local steps, and separate client and
  server timings. Summarize by dataset and Dirichlet alpha when cost varies.
  Count uplink and downlink independently and label the simulated payload
  convention. Document initialization and evaluation-only transfers. Include
  each method's extra training and coordination work in the complexity formula.
  Report inference cost separately. Use the agreed same-setting reference
  for any upload ratio. Keep the existing three-sheet result workbooks.

- FedProto mixed-fleet release, 2026-11-30. Standalone source is in
  `workstation/FedProto_mixed_3seeds`. The ZIP and checksum are under
  `workstation/releases`. It contains four canonical CSVs, six unchanged
  K=100 maps, and all 18 dataset/alpha/seed cases. The author-code training
  target uses local SGD, cross-entropy plus sample MSE, and equal averaging
  of contributing client prototypes. Inference follows Eq. (4) over the
  shared IoV label set. The package README documents the IoV settings and
  differences from the legacy Kaggle notebook.
  Laptop CPU validation completed all 18 cases for two rounds with sampled
  real windows and the full 100-client assignment. Both three-sheet reports,
  seed means and sample standard deviations, count matrices, payload records,
  and checkpoints were verified. A restart after round 1 reproduced all
  Trust-IoV client scores. Additional raw CIC EXLSTM training passed two
  six-batch updates per alpha. Mock Slurm validated staging and resume. The
  proposed allocation is small, one 1g.18gb MIG slice, four CPUs, 16 GiB host
  RAM and 48 hours by default. Full-data CUDA behavior and runtime have yet
  to be measured. The user handles upload and submission.

- FedTGP mixed-fleet release, 2026-11-30. Source is under
  `workstation/FedTGP_mixed_3seeds`. The ZIP and checksum are under
  `workstation/releases`. It covers the 18 dataset/alpha/seed cases with the
  approved 100-client assignment. Use author-code sample MSE and the capped
  maximum nearest-class gap. Round 1 uses cross-entropy alone. Extract local
  prototypes with the updated model, consistent with Algorithm 1. The README
  records the differences from the historical workstation suite and retains
  its CIC-only learning rates for EXLSTM and DAGSNet.
  The laptop CPU pilot passed all 18 cases for two rounds on sampled real
  windows, with both reports, server prototype replay, and all private fleet
  checkpoints verified. An interrupted Trust-IoV case resumed with identical
  scores and server weights. A three-round CIC stress test with one client per
  backbone and up to five configured-size batches per client also stayed
  finite. The ZIP, dependency preflight, and mocked Slurm submission passed.
  Proposed resources are small, one 1g.18gb slice, four CPUs, 16 GiB RAM,
  and a 48-hour default limit. Full-data CUDA behavior remains unmeasured.

- FedSA mixed-fleet release, 2026-12-01. Source is under
  `workstation/FedSA_mixed_3seeds`, and the ZIP and checksum are under
  `workstation/releases`. It covers all 18 cases with the fixed 100-client
  assignment and all three seeds. Use author-code anchor training and global
  prototype inference. Use fresh plain SGD at 0.01, lambda_2=1.0, and EMA
  decay 0.9999. Details and differences from the historical homogeneous
  suite are documented in the package README.
  The laptop CPU pilot passed all 18 cases for two rounds on sampled real
  windows. Both three-sheet workbooks, communication records, checkpoint
  replay, and matching metrics after a simulated restart were verified.
  The anchor losses and gradients matched the author code, and all six
  backbones stayed finite in a three-round larger-batch CIC alpha 0.01 check.
  The ZIP, Bash syntax, local preflight, and mocked Slurm workflow passed.
  The default allocation is small, one 1g.18gb slice, four CPUs, 16 GiB RAM,
  and 48 hours. Full-data CUDA runtime remains unmeasured. The 4.31 GiB CPU
  pilot evidence is under `scratch/fedsa_mixed_3seeds/local_pilot`.

- FedMRL mixed-fleet release, 2026-12-01. Source is under
  `workstation/FedMRL_mixed_3seeds`, and the ZIP and checksum are under
  `workstation/releases`. It covers all 18 cases with the approved 100-client
  assignment and three seeds. The prior IoV auxiliary MLP, fusion, nested
  two-head objective, local SGD, and sample-weighted auxiliary aggregation
  are reused verbatim. Mix-large inference uses the client's locally trained
  auxiliary extractor. The package README documents the paper/source target
  and the inherited IoV choices.
  All 18 laptop CPU cases passed for two rounds with sampled real windows.
  Both three-sheet reports, payload accounting, weighted server aggregation,
  and prediction replay from client checkpoints were verified. A restart
  reproduced metrics and all server/client tensors. A larger-batch CIC
  alpha 0.01 check passed three rounds for all six backbones. Bash syntax,
  ZIP checksums, extracted dependency preflight, and mocked Slurm workflow
  passed. The proposed allocation is small, one 1g.18gb MIG slice, four CPUs,
  16 GiB RAM and a 48-hour default limit. Mixed-fleet full-data CUDA runtime
  and memory remain unmeasured. The 5.39 GiB pilot evidence is under
  `scratch/fedmrl_mixed_3seeds/local_pilot`. The user uploads and submits.
  The workstation log for `suite_mixed_20261201T053202Z_ece083cc`
  showed CIC alpha 0.01 seed 42 completing round 1 in 323 s and then
  failing to update auxiliary BatchNorm buffers. The evaluator moved
  models across devices inside inference mode. The corrected release
  `workstation/releases/FedMRL_mixed_3seeds_r2.zip` keeps device transfers
  outside inference mode. The old code reproduced the error with forced
  CPU copies. Both patched 100-client, two-round tests passed with forced
  copies and matched the original CPU pilot scores and model tensors.
  Package verification and extracted preflight passed. The corrected
  release extracts under a separate name and awaits a workstation CUDA run.

- FedKD mixed-fleet release, 2026-12-01. Source is under
  `workstation/FedKD_mixed_3seeds`, and the ZIP and checksum are under
  `workstation/releases`. All 18 cases share the approved 100-client
  assignment and six canonical partition maps. The implementation follows
  the paper's adaptive mutual distillation and bidirectionally compressed
  student-gradient exchange. Each client takes one local minibatch per
  round, keeps its teacher and projection private, and evaluates its
  teacher on the held-out set. The README documents the selected IoV
  student, hidden-state alignment, and paper versus author-code choices.
  All 18 two-round laptop CPU cases passed with sampled real windows.
  Both Excel reports, seed statistics, confusion counts, payload bytes,
  and checkpoint prediction replay were verified. A simulated interruption
  reproduced all metrics and tensors on CPU resume. A six-client alpha
  0.01 stress check passed the full 10 CIC and 30 Trust rounds at configured
  batch sizes. Bash syntax, ZIP checks, extracted preflight, and mock Slurm
  submission passed. Default resources are small, one 1g.18gb slice, four
  CPUs, 16 GiB RAM and 48 hours. Full-data CUDA runtime and memory have yet
  to be measured. Local pilot evidence uses 4.34 GiB under
  `scratch/fedkd_mixed_3seeds/local_pilot`. The user uploads and submits.

- HC-FedIoV V1 mixed-fleet release, 2026-12-02. The user asked to test their
  proposed method on the same 18-case K=100 mixed-fleet benchmark, with the
  package structure identical to FedProto's. Source is under
  `workstation/HCFedIoV_mixed_3seeds` and is built by
  `hpc/prepare_hcfediov_mixed_3seeds.py`. The ZIP and checksum are
  `workstation/releases/HCFedIoV_mixed_3seeds.zip` (sha256 `b2739f34...ec0f`).
  Nineteen shared files are byte-identical to the FedProto package: the
  environment check, manager, backbones, benchmark, report style, requirements,
  4 CSVs and 6 maps.
  The method follows the roadmap document, Sections 2.1-3.9 and Algorithm 1,
  with one communication round as step t. The loss is class-balanced
  cross-entropy plus replay cross-entropy, KL distillation from the client's
  previous-round model, and prototype alignment. The server aggregates
  prototypes weighted by class support. Drift comes from the client's two latest
  uploads and sets epochs and the replay ratio.
  Headline predictions use the local classifier g_i. Nearest-global-prototype
  results are stored only as a diagnostic in `results.json`. The README lists
  every value the document leaves open. The user approved following the
  document as written.
  The document's squared L2 `L_proto` with lambda_P=1 diverged in a CPU stress
  test with configured batches. The largest global prototype norm went from 3
  to 1,297 to 181,600, and training was nonfinite by round 4. Disabling KD did
  not help. Disabling `L_proto` or using cosine distance stayed finite. The user
  selected cosine distance, which Section 3.4 allows. Squared L2 remains
  available as `proto_distance: "l2"`.
  Validation, all on laptop CPU:
  - 16 formula oracle checks passed.
  - All 18 cases ran for three rounds with sampled real windows and 100 clients.
    Workbooks, seed Mean and SD, checkpoints and cost records were verified.
  - A case interrupted after round 2 resumed with identical metrics, models,
    memory and prototypes.
  - With cosine distance, a full-round stress test stayed finite for 10 CIC and
    30 Trust-IoV rounds, using one client per backbone and configured batches.
  - The ZIP passed extraction to a path containing spaces, `verify-package`,
    the environment check, a Bash syntax check, a dry-run and a mock submission.
    The mock confirmed the one-hour lock.
  Evidence is under `scratch/hcfediov_mixed_3seeds`. Resources are small, one
  1g.18gb slice, four CPUs, 16 GiB RAM and 48 hours. The estimated runtime is
  13 to 16 hours. CUDA runtime and memory are unmeasured. The user uploads and
  submits.

- HC-FedIoV V1 homogeneous seed suites, 2026-12-02. The user asked to rerun the
  earlier homogeneous-fleet `<Method>_seed<seed>_all` benchmark with HC-FedIoV,
  using the seed-suite package format.
  - Packages: `workstation/HCFedIoV_seed{42,1042,2042}_all`, built by
    `hpc/prepare_hcfediov_seed_all.py` from `hpc/templates/hcfediov_seed_all`.
    The three packages differ only in seed text. ZIPs and SHA-256 sidecars are in
    `workstation/releases`:
    - seed 42: `d9e7a52c...8c2f`
    - seed 1042: `2c6b9190...aec4`
    - seed 2042: `9da501e3...3b41`
  - Scope: each suite has the 72 cases of the earlier suites (6 backbones, 2
    datasets, K=10/100, 3 alphas). CIC runs 10 rounds and Trust-IoV 30. Batch size
    is 512, or 64 for DAGSNet. The job requests small/1g.18gb, 4 CPUs, 16G RAM and
    72 h. Submit with `bash submit.sh all`, or `bash submit.sh <Backbone>` for a
    12-case job.
  - Files copied byte for byte from `FedTGP_seed1042_all`: layout, scenarios minus
    `local_lr`, coordinator flow, generic exporter, tools, environment, and the 4
    CSVs and 12 maps.
  - Method code: the validated `src/hcfediov.py`, `src/backbones.py` and
    `src/benchmark.py` are byte-identical to `HCFedIoV_mixed_3seeds`, with the same
    settings (cosine L_proto, lr 0.01, momentum 0.5). Every backbone and dataset
    uses them; FedTGP's CIC-only learning rates are not used. The new file is the
    homogeneous simulator `src/hcfediov_benchmark.py`.
  - Outputs: `hcfediov_benchmark_results_<model>_k<K>.json` in the canonical
    schema, per-round server prototype checkpoints, and the latest private fleet
    with its client states. Headline metrics use the local classifier g_i; the
    nearest-prototype diagnostic is stored in the JSON.
  Validation, all on laptop CPU:
  - The six `src/backbones.py` classes match the embedded classes of the earlier
    suites: identical parameter names and shapes, seeded initialization, and
    outputs for 8- and 7-feature inputs.
  - All 72 seed-1042 cases ran through `run_case.py --smoke` for three sampled
    rounds, and the suite reporter wrote both three-sheet workbooks.
  - One smoke case each for seeds 42 and 2042 also passed.
  - Production validation still requires a prototype for every class. All 12
    canonical maps have training windows for every class. Sampled smoke fleets can
    miss classes, so smoke validation accepts a subset.
  - Full-data stress runs stayed finite:
    - StandardMLP, CIC K=10, alpha 0.01, 10 rounds: Macro-F1 about 0.11, with test
      cross-entropy rising to 17.
    - Standard1DCNN, Trust-IoV K=10, alpha 0.1, 30 rounds: Macro-F1 rose from 0.14
      to about 0.32.
  - All three ZIPs passed extraction to a path containing spaces,
    `verify-package`, the environment check and Bash syntax checks.
  - A mock submission produced a 72 h `hcfediov_s1042` script and confirmed the
    shared one-hour lock.
  - The estimated runtime is 40 to 55 h per suite, from measured 72-case
    durations of 34 to 36 h for FedSA and 28 to 30 h for FedTGP. CUDA runtime is
    unmeasured.
  Evidence is under `scratch/hcfediov_seed_all`.

- Planned K=500 mixed-fleet experiment, recorded 2026-12-02. The supervisor
  proposed it to test scale and stronger data scarcity. It is deferred: do
  not write training code, package, or run it until the user asks. When it
  is activated, it replaces only the fleet size of the approved K=100
  mixed-fleet benchmark. Keep the five methods, datasets, rounds, 16-frame
  windows, strides, three training seeds and all 500 clients participating
  each round. Keep the evaluation and reporting rules as well.
  The user approved this backbone assignment by numeric zero-based client ID:
  0-79 StandardMLP, 80-159 Standard1DCNN, 160-239 StandardGRU, 240-319
  LightweightBERT, 320-399 EXLSTM and 400-499 DAGSNet.
  The six K=500 maps exist under `Data_Clients/federated_partitions/{ciciov,
  trustiov}/k500/` with audit CSVs and plots. They were generated with the
  unmodified original partitioner from `l-u-dataset-chia-client.ipynb`
  (client-wise Dirichlet, seed 42, window_size 16). Provenance, SHA-256
  values and the audit are in `Data_Clients/federated_partitions/provenance/`.
  The same script reproduces all six existing K=100 maps byte for byte.
  Rerunning the notebook pipelines on `Dataset_original/` reproduced the
  processed CSVs' contents. The CIC pipeline needs the Kaggle session order
  because it concatenates unsorted `glob` results.
  Audit results: every map covers each training row exactly once, and every
  client has at least 24 rows, so the window safety net never fired. Every
  candidate backbone group holds every class. Minimum and median training
  windows per client are as follows.
  - CIC: 22 and 108 at alpha 0.01, 21 and 150 at alpha 0.1, and 30 and 330
    at alpha 0.5.
  - Trust-IoV: 5 and 21 at alpha 0.01, 6 and 22 at alpha 0.1, and 7 and 104
    at alpha 0.5.
  Report the very small Trust-IoV clients as a data-scarcity condition.
  Feasibility evidence comes from the completed K=100 FedProto, FedTGP and
  FedSA workstation runs. About 90% of each round is per-client evaluation
  on the common held-out set: about 283 s (CIC) and 40 s (Trust-IoV) per
  round at K=100. That cost scales linearly with K. The extrapolated estimate
  is about 53 h per 18-case suite at K=500, within the 72-hour limit the user
  reported. Treat it as unmeasured. Mixed-fleet FedMRL and FedKD CUDA
  runtimes are also unmeasured. Peak VRAM was about 0.8 GiB at K=100. The
  private-client checkpoint is expected to grow from about 257 MB to about
  1.3 GB per case, or roughly 20-25 GB per method suite.
  Required code changes when activated, each in a separate K=500 package
  that leaves the K=100 packages untouched: the partition path `k100`, the
  client-ID check and the client loop in each method file, the
  `len(assignment) != 100` check and the `_k100_` case IDs in `suite.py`,
  and the `K=100` label in `export_reports.py`. Proposed order: one method
  first, then a two-round workstation pilot on CIC alpha 0.01 seed 42 to
  measure runtime and RAM before choosing one 72-hour job or split jobs.

- FedProto K=500 mixed-fleet release, 2026-12-03. Source is in
  `workstation/FedProto_mixed_k500_3seeds`. The ZIP and checksum are in
  `workstation/releases`. The 18-case plan uses the six audited K=500 maps,
  the approved fixed model assignment, and seeds 42, 1042, and 2042.
  It retains the K=100 FedProto training and prediction rules. Evaluation
  runs under no-grad so device copies stay writable for later training.
  Two sampled, two-round CPU pilot cases at alpha 0.01 and seed 42 passed
  with 500 clients each, one per dataset. Both reports and checkpoint
  contents were checked. Three-seed summary rows were checked with
  fixtures. All six backbones passed an evaluation-to-training test with
  forced tensor copies. Extracted preflight, Bash syntax, and mocked Slurm
  submission passed. The initial request is small, one 1g.18gb slice, four
  CPUs, 16 GiB RAM, and a 72-hour limit. K=100 FedProto logs give roughly
  52 hours when scaling evaluation alone and about 22 GiB of projected
  private checkpoints. Full K=500 CUDA runtime and memory are unmeasured.

- FedTGP K=500 mixed-fleet release, 2026-12-03. Source is in
  `workstation/FedTGP_mixed_k500_3seeds`. The ZIP and SHA-256 sidecar are in
  `workstation/releases`. The 18-case plan uses all six audited K=500 maps
  and the approved backbone mix and seeds. It retains FedTGP's K=100
  training, trainable prototype generator, adaptive margin, and inference
  rule, including the CIC learning-rate overrides. Evaluation uses
  `torch.no_grad()` so transferred model buffers remain writable.
  All six full-data splits loaded locally. Two sampled CPU rounds per
  dataset at alpha 0.01, seed 42, passed with the full 500-client fleet.
  Verified generator checkpoint replay, client checkpoint coverage, payload
  counts, and both Excel reports. An interrupted Trust-IoV pilot resumed
  with identical metrics, generator and client states, and RNG state.
  All six backbones passed three CIC
  configured-batch stress rounds with forced tensor copies. Extracted
  preflight, Bash syntax, and mocked Slurm submission and resume passed.
  The initial request is small, one 1g.18gb slice, four CPUs, 16 GiB RAM
  and 72 hours. Scaling evaluation and server training from K=100 gives
  about 53 hours. Project about 25 GiB of results plus space for an atomic
  checkpoint write. Full K=500 CUDA runtime and memory are unmeasured.

- FedSA K=500 mixed-fleet release, 2026-12-03. Source is in
  `workstation/FedSA_mixed_k500_3seeds` and the ZIP and checksum are in
  `workstation/releases`. The suite covers the approved 18 cases with
  the six audited K=500 maps, the fixed 500-client assignment, and seeds
  42, 1042, and 2042. It retains the K=100 FedSA losses, EMA, optimizer,
  and nearest-global-prototype prediction. Evaluation uses
  `torch.no_grad()` to keep transferred model buffers writable.
  All six full-data splits loaded on CPU. Both 500-client pilots at
  alpha 0.01 and seed 42 passed two sampled rounds. Verified both Excel
  reports, client and server checkpoints, payload sizes, prototype
  averaging, and EMA. Three-seed report aggregates were checked with
  fixtures. Trust-IoV checkpoint recovery reproduced metrics, anchors,
  global and local prototypes, all 500 private models, and RNG exactly.
  A configured-batch CIC check passed three rounds for all
  six backbones with forced copies. The extracted preflight, Bash
  syntax, and mock Slurm submission and resume checks passed.
  The initial request is small, one 1g.18gb slice, four CPUs, 16 GiB
  RAM, and 72 hours. Scaling evaluation only from K=100 gives about
  52 hours. Budget about 25 GiB for output plus temporary checkpoint
  space. Full K=500 CUDA runtime and memory remain unmeasured.

- FedMRL K=500 mixed-fleet release, 2026-12-03. Source is in
  `workstation/FedMRL_mixed_k500_3seeds`. The ZIP and checksum are in
  `workstation/releases`. The 18-case suite uses the six audited K=500
  maps, the fixed 500-client assignment, and seeds 42, 1042, and 2042.
  It preserves the corrected K=100 r2 training, nested two-head loss,
  sample-weighted aggregation, mix-large inference, and device-transfer
  handling. All six full-data partitions loaded locally. Both 500-client
  CPU pilots at alpha 0.01 and seed 42 passed two sampled rounds.
  Verified client and server checkpoints, aggregation replay, payload
  sizes, both Excel reports, and fixture-based three-seed aggregates.
  Trust-IoV recovery reproduced metrics, server and client model states,
  projectors, and RNG exactly. A configured-batch CIC check passed three rounds with all six
  backbones and forced model copies. Extracted package preflight, Bash
  syntax, and mocked Slurm submission and resume passed. The initial
  request is small, one 1g.18gb slice, four CPUs, 16 GiB RAM, and a
  72-hour limit. Scaling evaluation from the completed K=100 r2 logs
  gives about 53 hours. Budget about 30 GiB for outputs plus space for
  a temporary checkpoint. Full K=500 CUDA runtime and memory are unmeasured.

- FedKD K=500 mixed-fleet release, 2026-12-04. Source is in
  `workstation/FedKD_mixed_k500_3seeds` and the ZIP and checksum are in
  `workstation/releases`. The suite covers 18 cases using the six audited
  K=500 maps, the approved backbone assignment, and seeds 42, 1042, and 2042.
  It retains FedKD's K=100 teacher/student losses, one minibatch per client
  per round, bidirectional SVD compression, and private-teacher inference.
  Evaluation uses `torch.no_grad()` to keep transferred buffers writable.
  All six full-data partitions loaded locally. Both 500-client sampled CPU
  pilots passed two rounds at alpha 0.01 and seed 42. Verified both Excel
  reports, SVD payload counts, shared-student updates, and checkpoints.
  Trust-IoV checkpoint recovery reproduced metrics, SVD ranks, shared-student
  weights, all 500 teacher and projector states, and RNG exactly. Five
  configured-batch rounds per dataset passed with one client per backbone
  and simulated model transfers. Extracted preflight, Bash syntax, and
  mocked Slurm submission and resume passed. The initial request is small,
  one 1g.18gb slice, four CPUs, 16 GiB RAM, and a 72-hour limit. Scaling
  evaluation, upload compression, and server aggregation from K=100 logs
  gives about 50 hours. Budget about 25 GiB for outputs plus temporary
  checkpoint space. Full K=500 CUDA runtime and memory remain unmeasured.

- Supervisor roadmap review for HC-FedIoV V1, 2026-11-30. The current scope
  is preliminary assessment. The supervisor requires stable performance in
  both homogeneous and mixed fleets, an absolute Macro-F1 gap of at most
  0.05 from the top comparable approach, and explicit measurement of
  communication and computation costs. Use the six existing backbones:
  StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT, EXLSTM and DAGSNet.
  Preserve the single-backbone results as the static benchmark reference.
  `Huong_dan_10_thang_Federated_Continual_IoV_IDS.docx` proposes client-local
  models, shared class prototypes, class-balanced replay, historical
  distillation, and drift-aware scheduling. The later defense phase follows
  evaluation and freezing of V1.
  Proposed first checks are local continual learning and a small static
  mixed-fleet test of prototype alignment. Keep partitions, architecture
  assignments, and evaluation rules paired across methods and seeds. Report
  final Macro-F1 gaps, between-seed variation, forgetting, and performance
  by backbone. Prioritize K=100 and alpha=0.01, followed by alpha=0.1.
  Record transmitted bytes in both directions, client training and inference
  time, and peak memory. Measure the added cost of replay, distillation and
  prototype extraction. The processed CIC files support a staged class
  stream and have session IDs but no global timestamp. In the current
  Trust-IoV CSVs, all 19 test Trustors also occur in training and each of the
  22 distinct Trustors has one fixed label. Treat an ID-excluded or
  actor-disjoint evaluation as a proposed follow-up to assess generalization.

- Active workstation preparation is TFL seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `TFL_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  The verified seed-1042 archive comparison found 30 byte-identical members,
  eight seed-only updates and a regenerated manifest. The simulator, exporter,
  all 16 inputs, five-RSU context seed 4242, both context files, and the
  recorded aggregation reconstruction match. The prior workstation backup
  from job 146617 verifies all 72 configurations, contexts, source and input
  hashes, checkpoint paths and both 36-case workbooks. It ran about 5 h 40 min,
  peaked at 0.93 GiB reserved CUDA memory on a 16 GiB visible slice, and produced
  3.56 GiB of results. Retain `small`/`1g.18gb`, four CPUs, 16 GiB host RAM,
  and a 48-hour cap. Allow about 5 GiB for outputs. Full seed-2042 GPU runtime
  and memory are unmeasured. The ZIP, checksum, 37-file manifest, environment
  imports and Bash syntax passed. Mocked Slurm verified one job, both Excel
  workbooks covering 72 cases, the one-hour interval and retention of 14 cases
  after an injected failure. All 12 two-round CPU tests passed at K100 on
  sampled real rows for both datasets and all six backbones. They checked
  seed provenance, checkpoint loading, aggregation diagnostics and Excel.
  The known synthetic EXLSTM/CIC K10 stress case again produced a nonfinite
  global evaluation at seed 2042. EXLSTM completed 10 rounds with finite
  losses and final weights on sampled real rows for all six CIC conditions.
  Evidence is under `scratch/tfl_seed2042`. The user handles staging and
  submission.

- Prepared workstation campaign is FedNH seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `FedNH_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  The verified seed-1042 archive yielded 27 byte-identical members, seven
  seed-only updates and a regenerated manifest. The seed-independent source
  provenance, simulator, all six backbones, exporter, environment and all 16
  inputs match. FedNH retains per-client reseeding with base seed plus round
  index and uses 2043 in round 1. The completed seed-1042 backup from job
  113082 verifies 72 matching configurations and input/source hashes, all
  round checkpoint paths and both 36-case workbooks. The prior suite ran
  about 8 h 6 min, peaked at 0.96 GiB reserved CUDA memory on a 16 GiB visible
  slice, and produced 3.55 GiB of results. Retain `small`/`1g.18gb`, four
  CPUs, 16 GiB host RAM and a 72-hour cap. Allow about 5 GiB for outputs.
  Seed-2042 full-data GPU runtime and memory remain unmeasured. The ZIP,
  sidecar, 33-file manifest, environment imports, and Bash syntax passed.
  Mocked Slurm verified one job, all 72 cases, both workbooks, the one-hour
  interval, backup sealing, and retention of 14 cases after an injected
  failure. All 12 two-round CPU tests passed at K100 on sampled real rows
  for both datasets and all six backbones. Checkpoint replay reproduced
  final Macro-F1 and confusion matrices. Packed DAGSNet also reproduced
  the confusion matrices on both datasets. Evidence is under
  `scratch/fednh_seed2042`. The user handles staging and submission.

- Prepared workstation campaign is FedMRL seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `FedMRL_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  The verified seed-1042 ZIP yielded 28 byte-identical members, eight
  seed-only updates and a regenerated manifest. The simulator, all six
  backbones, Excel exporter, environment, four CSVs and 12 maps match. The
  saved seed-1042 Slurm submission matches all 72 candidate scenarios after
  normalizing seed, and all 28 available case configurations and source
  copies match. Both saved workbooks have complete 36-case coverage. The
  seed-1042 backup from job 139561 currently has only 29 of 72 case folders
  and is missing the coverage JSON. The user was alerted to preserve the
  workstation copy if it still exists. The package is independent of this
  incomplete result backup.
  Use the same allocation of one `small`/`1g.18gb` slice, four CPUs, 16 GiB
  host RAM, and a 72-hour cap. Allow about 15 GiB of project storage for
  output. The previous suite recorded about 27 hours and the largest
  reserved VRAM in the 28 saved records is 2.24 GiB. Full seed-2042 GPU
  runtime and memory are unmeasured. The sidecar, 35-file manifest, ZIP,
  environment imports, and three Bash syntax checks passed. Mocked Slurm
  verified one job, 72-case coverage, both Excel workbooks, the one-hour
  interval and retention of 14 cases after an injected failure. All 12
  two-round CPU tests passed at K100 on sampled real rows for both datasets
  and all six backbones. The runner reloaded the server and latest client
  checkpoints, including DAGSNet INT8. The CLI seed, JSON, and Excel metrics
  were checked. Evidence is under `scratch/fedmrl_seed2042`. The user handles
  staging and submission.

- Prepared workstation campaign is FedTGP seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `FedTGP_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  The verified seed-1042 ZIP yielded 29 byte-identical members, eight seed-only
  updates and a regenerated manifest. The simulator, classifier definitions,
  exporter, environment and all 16 inputs are identical. The same CIC-SGD
  rates apply: EXLSTM `1e-10`, DAGSNet `1e-6`, and `0.01` in all other cases.
  The completed seed-1042 backup matches all 72 source and input records and
  contains two complete workbooks. It ran for about 28 h 8 min, peaked at
  2.21 GiB reserved CUDA memory on a 16 GiB visible slice, and produced
  9.92 GiB of results. Retain `small`/`1g.18gb`, four CPUs, 16 GiB host RAM,
  and a 72-hour cap. Allow about 12 GiB for outputs with headroom. Full-data
  seed-2042 GPU runtime and memory remain unmeasured. The SHA-256 sidecar,
  36-file manifest, environment imports and Bash syntax passed. Mocked Slurm
  verified one job, all 72 cases, both workbooks, the one-hour interval and
  retention of 14 cases after an injected failure. All 12 two-round CPU
  cases from sampled real rows passed for all six backbones at K100 on both
  datasets. The case runner loaded every round checkpoint and the matching
  latest client fleet. Seed provenance and Excel metrics were verified.
  Evidence is under `scratch/fedtgp_seed2042`. The user handles staging and
  submission.

- Prepared workstation campaign is FedPLVM seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `FedPLVM_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  Comparison against the verified seed-1042 archive found 26 byte-identical
  members, eight seed-only updates, and a regenerated manifest. The simulator,
  exporter, environment, all 16 inputs, and all non-seed scenario settings
  match. The local seed-1042 backup verifies 72 completed cases with the same
  source and inputs, two 36-row final summaries, about 11 h 50 min runtime,
  3.47 GiB peak CUDA reserved memory, and 3.55 GiB of results. The requested
  allocation remains one `small`/`1g.18gb` slice with four CPUs, 32 GiB of
  host RAM for dense FINCH clustering, and up to 72 hours. Allow about 5 GiB
  for output. Seed-2042 full-data GPU runtime and memory are unmeasured.
  Archive, 33-file manifest, and Bash syntax checks passed. Mocked Slurm
  validated one 72-case job, the one-hour interval, both consolidated reports,
  and retention of 14 cases after an injected failure. All 12 two-round CPU
  cases on sampled real rows passed for all six backbones at K100 on both
  datasets. Final checkpoint replay matched Macro-F1 and confusion matrices,
  and packed DAGSNet replay matched the matrices on both datasets. Evidence
  is under `scratch/fedplvm_seed2042`. The user handles staging and submission.

- Prepared workstation campaign is FedSA seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `FedSA_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  The verified seed-1042 ZIP is the baseline. Comparison found 27 byte-identical
  members, eight seed-only updates and a regenerated manifest. The simulator,
  exporter, all 16 inputs, environment and non-seed scenario settings match.
  One `small`/`1g.18gb` job requests four CPUs, 16 GiB host RAM and a 72-hour
  cap. Allow about 5 GiB for results. The local seed-1042 backup verifies 72
  completed cases with the same source and input hashes, two 36-row final
  summaries, about 34 h 7 min suite runtime and 5.723 GiB peak CUDA reserved
  on a 16 GiB visible slice. The full seed-2042 GPU run remains unmeasured.
  The 34-file manifest and Bash syntax checks passed. Mocked Slurm verified
  one 72-case job, both consolidated workbooks, the one-hour interval, and
  retention of 14 cases after an injected failure. All 12 two-round CPU cases
  on sampled real rows passed for the six backbones at K100 on both datasets,
  including seed provenance, checkpoint checks, and Excel metrics. Evidence
  is under `scratch/fedsa_seed2042`. The user handles staging and submission.

- Prepared workstation campaign is MP-FedCL seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `MPFedCL_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  The release derives from the verified seed-1042 ZIP. Archive comparison
  confirms 28 byte-identical members, eight seed-only text changes, and a
  regenerated manifest. The simulator, Excel exporter, datasets, partition
  maps, environment, and non-seed scenario settings match exactly. Training
  uses 2042 and K-means retains `random_state=42`. Seed-2042 run IDs and
  output paths are separate. The same `small`/`1g.18gb`, four-CPU, 16-GiB,
  72-hour allocation is requested. Allow about 5 GiB for results. The archive
  checksum, 35-file manifest, and Bash syntax checks passed. Mocked Slurm
  verified one 72-case job, complete workbook coverage, the interval guard,
  and retention of 14 cases after an injected failure. Scenario validation
  rejected a stale seed-1042 entry. All 12 sampled real-data two-round CPU
  cases passed for the six backbones on both datasets at K100. Settings, seed
  in CLI and checkpoints, and Excel metrics were verified. Sampled CIC cases
  emitted duplicate-embedding K-means warnings and completed. Seed-2042
  full-data GPU runtime and peak memory are unmeasured. Evidence is under
  `scratch/mpfedcl_seed2042`.
  The user handles staging and submission.

- Prepared workstation campaign is FedLSA seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `FedLSA_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  One `small`/`1g.18gb` job requests four CPUs, 16 GiB host RAM and a 72-hour
  cap. At K100 the LightweightBERT client weights, gradients, Adam moments
  and buffers account for about 4.77 GiB before activations and other use.
  Plan about 5 GiB for outputs based on a 3.47 GiB checkpoint projection.
  Full-data GPU runtime and memory are unmeasured.
  The standalone simulator preserves the notebook's focal and hyperspherical
  losses, persistent client Adam, model averaging, anchor optimization and
  evaluator. The only simulator edits add portable paths and seed/round
  metadata for the DAGSNet packed artifact. All 16 canonical input hashes,
  the 34-file archive manifest and Bash syntax checks passed. The final-round
  DAGSNet fixture metrics replayed from both FP32 and packed INT8 states.
  All 24 two-round synthetic CPU cases and 12 two-round sampled real-data CPU
  cases passed with checkpoint and Excel validation. The sampled cases covered
  K100 on both datasets.
  Mocked Slurm verified one 72-case job, workbook coverage, the interval
  guard and retention of 14 completed cases after failure. Evidence is in
  `scratch/fedlsa_seed2042`. The user deploys and submits.

- Prepared workstation campaign is CAFedCL seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `CAFedCL_seed2042_all.zip` and SHA-256 sidecar are under
  `workstation/releases`. One `small`/`1g.18gb` job requests four CPUs,
  16 GiB host RAM, and a 72-hour cap. Plan about 6 GiB for outputs based on
  3.54 GiB of projected checkpoints and headroom for other artifacts.
  At K100 about 2.38 GiB accounts for the LightweightBERT client model
  weights, gradients and buffers, before activations and other use.
  Full-data GPU runtime and peak memory are unmeasured. The standalone
  simulator preserves the notebook's contrastive training, confidence
  calculation, prototype/model aggregation and evaluation. The package
  adds explicit paths and method metadata in each checkpoint. Four CSVs and
  12 client/holdout map pairs match the canonical files by hash. The audit
  confirmed disjoint, complete index coverage. Training selects the client
  maps under `federated_partitions_proxy`. Holdout files support the split audit.
  Outputs identify seed 2042 in JSON, checkpoints and both Excel workbooks.
  Round checkpoints keep global prototypes. DAGSNet retains its final packed
  INT8 classifier. All 24 two-round synthetic CPU cases and 12 two-round
  sampled real-data K100 CPU cases passed with checkpoint and Excel validation.
  Mocked scheduling validated one
  72-case submission, the interval guard, both workbooks, and retention of
  14 cases after failure. Archive, manifest, and Bash syntax checks passed.
  Evidence is under `scratch/cafedcl_seed2042`. On 2026-11-26 the user
  observed job 161692 running on small. Final artifacts remain unverified here.

- Prepared workstation campaign is FedCD seed 2042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `FedCD_seed2042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  One `small`/`1g.18gb` job requests four CPUs, 16 GiB host RAM, and a 72-hour
  cap, with about 6 GiB planned for output based on a 4.77 GiB checkpoint
  projection. These are resource and storage estimates. The separate simulator
  preserves the notebook's local CE,
  aggregation, proxy distillation and fusion/GMM, six backbones, and rates.
  Its changes add portable paths and consistent checkpoint method metadata.
  All four CSVs and all 12 pairs of disjoint client/proxy indices are exact
  copies of the canonical inputs. The proxy audit checked complete,
  duplicate-free coverage for every pair. Seed 2042 is explicit in run IDs,
  result JSON, round checkpoints, DAGSNet packed checkpoints, and workbooks.
  All 24 two-round synthetic cases and 12 two-round sampled real-row CPU cases
  passed, including proxy distillation, checkpoint and Excel checks. The sampled
  cases covered all six backbones on both datasets at K100. The local
  historical Trust-IoV CSVs also matched the packaged rows after applying
  the notebook's existing label reconstruction.
  Mocked orchestration wrote both workbooks for all 72 cases, blocked a
  duplicate submission during the interval, and retained 14 cases after
  an injected failure. Package integrity and Bash syntax checks passed.
  The user controls workstation deployment and submission. Evidence is
  under `scratch/fedcd_seed2042`. Full-data GPU runtime and memory are unmeasured.

- Prepared workstation campaign is MP-FedCL seed 1042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  `MPFedCL_seed1042_all.zip` and SHA-256 sidecar are under `workstation/releases`.
  One `small`/`1g.18gb` job requests four CPUs, 16 GiB host RAM, and up to
  72 hours. Allow about 5 GiB for results, based on a 4.39 GiB checkpoint
  projection from sampled runs. Resource limits are planning estimates.
  The notebook, training and evaluation logic, and exporter are
  preserved. The training seed is 1042, and K-means retains `random_state=42`.
  Seed metadata is recorded in the run configuration, JSON and round
  checkpoints. Each round retains the global model and full prototype pool.
  The final DAGSNet checkpoint has a matching packed INT8 classifier.
  All 16 canonical input hashes and the Bash syntax checks passed. All 24
  two-round synthetic cases and 12 two-round sampled real-row CPU cases
  passed at alpha 0.01, including round checkpoints and canonical Excel checks.
  Sampled CIC cases emitted duplicate-embedding K-means warnings and completed.
  Mocked scheduling covered one job, all 72 cases, the two Excel workbooks, the
  one-hour interval, and retention of 14 cases after an injected failure.
  FP32 and packed DAGSNet reload reproduced the same final confusion matrix
  and macro-F1 with the saved pool. Evidence is under
  `scratch/mpfedcl_seed1042`. The user deploys and submits. No full-data GPU
  runtime or peak memory has been measured.

- Previous workstation campaign is TFL seed 1042 for all six backbones,
  both datasets and fleets, and all three Dirichlet splits. The 72-case
  ZIP and SHA-256 sidecar are under `workstation/releases`. The combined
  job requests small/1g.18gb, four CPUs, 16 GiB RAM, and a 48-hour planning
  cap. About 3.50 GiB of checkpoint tensors were estimated before overhead.
  The guide allows 5 GiB of output headroom. The package retains the
  notebook's signed aggregation, canonical data, report exporter, and fixed
  five-RSU context seed 4242. Seed 1042 is explicit in benchmark outputs.
  All 12 sampled K100 two-round CPU cases passed. There were 23 passes
  and one nonfinite EXLSTM/CIC/K10 stress failure in 24 synthetic cases.
  The unchanged notebook reproduced that failure. EXLSTM finished 10
  rounds on sampled real rows across all six CIC-IoV2024 cases at the
  original learning rate. BERT/CIC and DAGSNet/Trust also passed their
  full round counts on sampled rows with final checkpoint replay.
  Simulated Slurm covered all 72 cases and both workbooks. Its failure
  path preserved completed outputs. Shared interval, input, ZIP and Bash
  checks passed. Evidence is under `scratch/tfl_seed1042`. The user reported
  the workstation run finished on 2026-11-25. Final scheduler state, run
  coverage and artifact backup were not independently checked here.

- Prepared workstation campaign is FedMRL seed 1042 for all six private
  backbones, both datasets and fleets, and all three Dirichlet splits.
  The 72-case ZIP and SHA-256 sidecar are in `workstation/releases`.
  One job requests small/1g.18gb, four CPUs, 16 GiB RAM, and a 72-hour limit.
  Output storage is estimated at 13.16 GiB of checkpoint payload before
  overhead, with a 15 GiB planning allowance. The prior seed-42 DAGSNet
  suite ran on small in 9.64 hours with 0.32 GiB peak reserved VRAM.
  Full seed-1042 GPU runtime and memory are unmeasured.
  The portable release preserves the notebook, FedMRL calculations,
  canonical inputs, and matching latest private/auxiliary/projector fleet
  state. Seed 1042 is saved in JSON and checkpoints. The extracted ZIP
  passed 24 fixture and 12 sampled real-row two-round CPU cases with Excel
  and checkpoint checks. A DAGSNet fixture reproduced the final macro-F1
  and confusion matrix from each of its FP32 and packed INT8 bundles.
  Mocked Slurm saved all 72 cases and preserved 14 after an injected
  failure. The shared interval guard and Bash syntax passed. Evidence
  is in `scratch/fedmrl_seed1042`. The user controls workstation operations.

- Prepared workstation campaign is FedSA seed 1042 for all six classifiers,
  both datasets and fleet sizes, and all three Dirichlet splits. The 72-case
  `FedSA_seed1042_all.zip` and SHA-256 sidecar are in `workstation/releases`.
  The launcher requests one small/1g.18gb slice, four CPUs, 16 GiB RAM, and
  a 72-hour cap. The prior seed-42 BERT and DAGSNet jobs on normal peaked
  at about 5.74 and 0.53 GiB of reserved GPU memory. The full small suite
  remains unmeasured on GPU. The standalone release preserves notebook
  computations, all 16 canonical inputs, and DAGSNet's batch size 64.
  Result JSON and checkpoints record seed 1042. An older seed is rejected
  on cache lookup. The extracted ZIP passed 24 synthetic and 12 sampled
  real-row two-round CPU cases with checkpoint and workbook checks.
  Mocked orchestration saved all 72 cases and preserved 14 on injected
  failure. Bash syntax and the shared one-hour guard passed. Evidence
  is under `scratch/fedsa_seed1042`. The user handles deployment and
  submission after reviewing the workload and resource request.

- Prepared workstation campaign is FedTGP seed 1042. The separate
  `FedTGP_seed1042_all.zip` and SHA-256 sidecar are in `workstation/releases`.
  One 72-case job runs the three baselines, LightweightBERT, EXLSTM, and
  DAGSNet on both datasets, both fleets, and all three splits. The proposed
  allocation is small/1g.18gb, four CPUs, 16 GiB host RAM, and a 72-hour cap.
  The final private fleet tensors account for about 9.63 GiB before checkpoint
  overhead. The original notebook and seed-42 package were preserved.
  Native FedTGP calculations and all 16 canonical inputs were verified.
  The local SGD rates are the existing `1e-10` for EXLSTM/CIC, `1e-6` for
  DAGSNet/CIC, and `0.01` elsewhere. The extracted ZIP passed 24 two-round
  synthetic CPU cases and 12 two-round cases on sampled real rows at K100,
  covering checkpoint reload and Excel. Simulated Slurm verified one
  submission, 72-case Excel coverage, and retention after a mid-suite
  failure. All three Bash syntax checks passed. Evidence is under
  `scratch/fedtgp_seed1042`. The user handles deployment. Full GPU runtime
  and full-data numerical stability have not been measured for this suite.

- Active Kaggle task: FedLSA seed 1042. User selected all six backbones,
  both datasets, both fleets and all three splits. FedLSA.ipynb retains five
  cells and the original paths, training logic, hyperparameters and workbook
  templates. The runner explicitly passes seed 1042 for 24 groups x 3 splits
  with DAGSNet batch 64 and the other backbones batch 512. JSON, checkpoints
  and Excel use federated_results/seed_1042; cache and export validate seed
  metadata. The final checkpoint inspection retains its original checks.
  Validation compiled every cell after IPython transformation, verified four
  canonical CSV/partition path pairs with all 12 actual maps, and ran 24
  two-round CPU fixture cases on both schemas and fleet sizes. Both Excel
  fixture workbooks reopened with 36 final configurations each, full round
  trajectories and labeled matrices. No GPU benchmark ran.
  Evidence: scratch/fedlsa_seed1042/validation.json and real_paths.json.
  Separate workstation job 122832 for FedPLVM was user-observed running;
  a second launcher invocation was interrupted during its preflight.

- Active workstation campaign: FedPLVM seed 1042, 2026-11-23.
  User selected all six backbones on both datasets, both fleets and all
  three Dirichlet splits. Separate FedPLVM_seed1042_all ZIP and SHA-256
  sidecar are in workstation/releases. One 72-case job on small/1g.18gb
  requests 4 CPUs, 32 GiB host RAM and a 72h cap. The partition-map bound
  for one initial dense float32 FINCH matrix is about 8.5 GiB. Total
  workload RAM, VRAM and runtime remain estimates before the GPU run.
  Kaggle notebook and FedPLVM computation are unchanged; portable paths
  and seed metadata are the simulator edits. All 16 canonical data files
  match by checksum. Actual ZIP: 24 two-round CPU smoke runs, covering
  all models, datasets and fleets; four K100 two-round sampled-real-row
  runs cover LightweightBERT and DAGSNet. Checkpoint reload and Excel
  checks pass. Mocked Slurm completion covers 72 unique cases; failure
  retains 14 completed cases. Bash syntax and package checksums pass.
  Evidence: scratch/fedplvm_workstation. User controls remote operations.
  The user observed FedNH job 113082 COMPLETED in 08:06:18 on small with
  3.17 GiB MaxRSS. FedNH suite and VRAM records were not independently
  checked here.

- Previous workstation campaign: FedNH seed 1042, 2026-11-23.
  User approved preparing all six backbones, both datasets, both fleet sizes
  and all three Dirichlet alphas. ZIP and SHA-256 sidecar are under
  workstation/releases. The Kaggle notebook is unchanged. The package adds
  explicit paths, seed metadata and per-backbone suite orchestration.
  Six independently submitted jobs of 12 cases use small/1g.18gb, 4 CPUs,
  16 GiB host RAM and estimated limits of 36h for the baselines, 48h for
  EXLSTM and 72h for LightweightBERT and DAGSNet. The user handles upload
  and submission. The full 72-case matrix and 16 canonical data hashes pass.
  Actual ZIP: 24 one-round CPU fixtures cover all models/datasets/fleets
  and check the checkpoints and Excel. Six mocked complete job suites and
  one mocked failure preserve and verify the expected outputs. Bash syntax
  passes. Evidence: scratch/fednh_workstation. GPU peaks and wall time
  remain unmeasured; no remote operation or full GPU run performed.
  Follow-up against the exact published ZIP: four two-round CPU CLI checks
  with seed 1042 use sampled real rows on both datasets at K100/alpha0.01
  for LightweightBERT and DAGSNet. Final checkpoints reproduce the confusion
  matrices and macro-F1 after reload, and Excel agrees on final round/F1.
  DAGSNet packed checkpoints reproduce the same confusion matrices.
  Evidence: scratch/fednh_workstation/actual_rows_acceptance.json.
  The same real-row CLI check adds eight passing K100/alpha0.01 cases:
  StandardMLP, Standard1DCNN, StandardGRU and EXLSTM on both datasets,
  using seed 1042, two rounds and batch 512. Reloaded checkpoints reproduce
  evaluation; Excel matches final round/F1. The release hash is unchanged.
  Evidence: scratch/fednh_workstation/actual_rows_baselines_exlstm.json.
  Method audit of the same release confirms exact notebook parity apart
  from portable paths and seed metadata, the frozen scaled cosine head
  on all six backbones, uniform body averaging, and separate class-count
  weighted normalized prototype EMA. The target remains the authors'
  standard branch with fixed scale 30 under the IoV benchmark protocol.
  Evidence: scratch/fednh_workstation/method_audit.json.
  The user subsequently selected a single combined job for all six backbones
  and 72 seed-1042 cases. Separate FedNH_seed1042_all release preserves the
  original package. The combined launcher uses small/1g.18gb, 4 CPUs,
  16 GiB RAM, and one 72h cap. Model-prefixed case IDs isolate outputs.
  Simulator, native case runner, scenarios, exporter and data match the
  verified release byte for byte. A mocked Slurm run completed 72 cases
  with both workbooks and a backup manifest; injected failure preserved 14
  completed cases. The new ZIP passed two actual-CLI CPU checks on sampled
  CIC-IoV2024 rows (StandardMLP and DAGSNet, K100, two rounds). Bash syntax
  passes. Evidence: scratch/fednh_workstation/suite_all_validation.json
  and actual_rows_combined_acceptance.json. User controls upload/submission.

- Previous workstation package: FedMRL+DAGSNet seed 42, 2026-11-22.
  Package and SHA-256 sidecar are in workstation/releases. The user handles
  upload and submission. One small/1g.18gb job has 4 CPUs, 16 GB host RAM and
  a 72h ceiling. This is an estimate; no GPU resource or runtime measurement
  was made. Twelve cases use both datasets, both fleets, all three alphas,
  10/30 rounds, batch 64 and the original SGD rate 0.01. The standalone code
  comes from the unchanged notebook. It adds explicit paths, a DAGSNet-only
  selector and seed metadata. All 16 input hashes match the canonical files.
  The actual ZIP passes twelve two-round CPU fixtures, including all 100
  clients active in the K100 fixtures, and notebook checkpoint/metric parity
  on both datasets except timing and the extra seed field. Two bounded
  actual-row CPU cases also pass. Mocked suite success and failure validate
  consolidated Excel and backup manifests. Bash syntax checks pass.
  Evidence: scratch/fedmrl_workstation. Each case keeps the shared auxiliary
  per round, the latest FP32 fleet and a final INT8 private fleet with auxiliary
  and projector states. No Slurm or full GPU run performed.

- CAFedCL Kaggle seed 1042, 2026-11-21. Cell 4 selects one seed and routes
  checkpoints, JSON and Excel to federated_results/seed_<seed> for 42, 1042
  or 2042, matching FedCD's seed workflow. Checkpoint and JSON metadata
  record the seed; the Excel exporter rejects mismatched and unseeded results.
  The classifier selection and training, aggregation and evaluation are
  unchanged. Local two-round DAGSNet, StandardMLP and LightweightBERT
  fixtures on both datasets verify seed-42 parity except timing and the
  seed-1042/2042 artifact workflow. All five cells compile. Synthetic Excel
  coverage includes all six classifiers, both datasets, both fleets and all
  splits for each seed. The user handles the Kaggle run.

- FedCD Kaggle seed 1042, 2026-11-21. The user authorized changing the
  training seed and isolating output for 42, 1042 and 2042. Select one seed
  in cell 4. Checkpoints, JSON and Excel go under federated_results/seed_<seed>.
  Cell 5 and Excel export use the selected seed. Legacy results without seed
  metadata are excluded. The enabled DAGSNet suite and training, data and
  evaluation code are preserved. IPython-transformed notebook cells compile.
  Local two-round DAGSNet fixtures pass on both datasets for all three seeds.
  Seed-42 model and fusion states and metrics match before and after, excluding
  timing. Wrong-seed results fail the cache check and are excluded from Excel.
  Six synthetic Kaggle workbooks reopen with 216 final-round rows, full
  trajectories and labeled confusion matrices. No full Kaggle run performed.

- Previous workstation package: FedTGP+DAGSNet seed 42, 2026-11-21.
  The user handles upload and submission. Deliver the separate ZIP, SHA-256
  sidecar and five-step README. The original FedTGP notebook and shared
  DAGSNet source are unchanged. Package scope is all 12 configurations with
  batch 64. The FedTGP notebook's server and client computations are retained.
  A raw-byte fixture exposed a nonfinite server loss at the standard local
  rate. Use local SGD 1e-6 on CIC-IoV2024 as an explicit DAGSNet-specific
  adaptation and retain 0.01 on Trust-IoV and for server SGD. Record the actual
  rate in case metadata and checkpoints. Keep each round's server state and
  the matching latest full client fleet. Normal/2g.35gb, 4 CPUs, 16 GB RAM and
  36h are estimates. Local validation and logs: scratch/fedtgp_workstation.
  No remote operation, GPU timing or full-data benchmark has been performed.

- Previous workstation package: FedSA+LightweightBERT seed42,2026-11-20.
  The user requests packaging/local validation only and controls every HPC
  operation. Package workstation/FedSA_LightweightBERT_seed42 contains only
  selected BERT/FedSA code, the exact exporter, four original CSVs,12maps,
  prepared private.env.sh for the already confirmed venv, dependencies, Slurm
  orchestration, checks and WSL backup helper. Original notebook and DAGS
  package/archive are unchanged.12native CPU fixtures pass at batch512/seed42:
  sixK10T2 and sixK100T1 cases, all100clients nonempty at K100. Four original
  dataset/fleet comparisons match all metrics and six checkpoint pairs except
  timing.17checks plus a separate full/failure suite orchestration simulation
  and3Bash syntax checks pass. Real data/partition hashes are audited read-only.
  Full T10/T30 Excel histories are reporting fixtures, not training evidence.
  Resource proposal: normal/uit/one2g.35gb/4CPU/16G/36h, estimated rather than
  measured. All scientific definitions are preserved verbatim; only unused
  classifier branches, selector and portable paths differ. Original client0
  checkpoint scope remains explicit; no full-fleet resume was added. Evidence:
  scratch/fedsa_workstation/bert_validation/validation.json and suite_validation.json.
  Report: reports/audits/FedSA_LightweightBERT_workstation_seed42.md. No remote
  access, submission, GPU/full-data benchmark or intervention in job78319.
  Hand off archive/checksum and concise validation boundaries; do not give an
  immediate submission instruction during this package-only request.
  Subsequent read-only dataset-import review: extracted the actual release to
  a relocated directory with spaces and used an unrelated current directory.
  All12explicit CSV/partition paths resolve; pandas reads the expected headers
  and all maps contain their expected client IDs. A failing fallback stub proves
  the Kaggle/legacy resolver is bypassed. Partial explicit paths fail safely.
  Evidence: scratch/fedsa_workstation/bert_validation/dataset_import_check.json.
  Release/source files and archive SHA256 remain unchanged; no training/job ran.

- Previous workstation package: FedSA+DAGSNet seed42,2026-11-20.
  The user supplied confirmation of actual submission job78319, suite ID
  suite_seed42_20261120T093830Z_e240197b. It was pending for Priority at the
  last supplied status. This is user-provided scheduler evidence, not assistant
  access or proof of benchmark completion. No cancellation was reported.
  Latest user direction: run all12configurations sequentially in ONE normal
  Slurm job. An additive suite_seed42.py/submit_suite.sh extension now uses
  the unchanged native case runner and resource prefix. All55original hashes
  and the original uploaded ZIP remain unchanged. Consolidated dataset Excel
  reports update after every completed case; a failure stops the suite while
  preserving completed outputs. The outer suite directory retains the existing
  verified-backup/receipt cleanup protocol.8local orchestration/reporting
  checks and Bash syntax pass; child training and scheduler behavior use mocks
  in these new tests. Earlier native CPU validation still covers run_case.py.
  Evidence: scratch/fedsa_workstation/suite_validation.json; report:
  reports/audits/FedSA_workstation_seed42_suite.md. Transfer the small additive
  workstation/releases/FedSA_DAGSNet_seed42_suite_patch.zip, then the user
  submits bash submit_suite.sh. No assistant SSH or actual Slurm job occurred.
  User supplied successful Python3.12.13 imports with torch2.12.1+cu126/CUDA12.6
  after dependency installation. Authorized root is /datastore/quyennh/VanQuy;
  private.env.sh points to its venv/bin/python and the observed Slurm account
  uit. Other-project logs show driver580.126.20 on h200node01; they do not
  establish our suite's GPU completion. No further exploratory jobs are needed.
  Latest local recheck: the actual uploaded ZIP (SHA256
  5dac553162efeae879779b61f1e295826165115633b3570f3b139acf365cb9c7)
  was extracted and executed on CPU for both datasets at K10/K100, seed42,
  one round each on small fixtures. All four cases complete training, JSON,
  Excel and checkpoint export and reproduce all fleet metrics exactly after
  loading every packed client model. Evidence:
  scratch/fedsa_workstation/latest_local_acceptance.json. Disposable weights
  and extracted copies are removed. The archive/notebooks are unchanged.
  A test-only exact Excel float comparison was corrected to1e-12 tolerance;
  workbook handles now close on failed assertions. No training code changed.
  No extra Slurm probe is requested; user controls subsequent real job execution.
  User explicitly selected FedSA first and authorized preparing code/data/.sh
  files for private upload. Package: workstation/FedSA_DAGSNet_seed42, released
  as workstation/releases/FedSA_DAGSNet_seed42.zip with a checksum sidecar.
  Original FedSA.ipynb and all other notebooks are unchanged. Every numerical
  definition and canonical exporter is copied verbatim; only generated CLI path
  overrides and isolated run/report orchestration differ. Twelve scenarios use
  original T10/T30, K10/K100, all three splits, batch64 and seed42. Twenty-one
  grouped local checks pass:12native T2 CPU cases,12original DAGS round-state
  pairs,10older-classifier T1 checkpoint pairs, both-schema batch64 identity,
  actual standalone CPU pilots, canonical Excel values/labels, mocked Slurm
  guards and actual PowerShell transfer/verify/receipt/cleanup with local mocks.
  Consolidation T10/T30 coverage uses reporting fixtures only. Real CSVs and
  all12maps pass read-only taxonomy/row/coverage/window/hash audits; no real
  data was used for training. Bash syntax passes outside the sandbox because
  sandboxed MSYS/WSL startup is blocked. The private user-configured Slurm
  normal allocation uses one2g.35gb slice,8CPU,64G and72h; one-hour submission
  spacing, serial unbacked runs and10GiB free-space guards remain. Laptop
  backups default to DACN/HPC_Backups; explicit cleanup requires terminal
  scheduler state and a matching fully verified receipt. Evidence:
  scratch/fedsa_workstation/validation.json and delivery_validation.json.
  Report: reports/audits/FedSA_workstation_seed42.md. The user configures the
  actual CUDA environment privately; local checks cannot establish GPU wheel
  availability, memory, full-data runtime or convergence. No SSH connection,
  actual Slurm submission or full benchmark ran. Next: user's single intended
  12case suite job, verified backup and final artifact review. No next method/seed
  is selected by this delivery.

- Previous method: FedMRL with compact DAGSNet v2, locally validated 2026-11-16.
  User explicitly selected this integration after FedSA. Shared DAGSNet source
  and configuration are embedded verbatim as private F, with raw128 and its
  trainable head. Auxiliary G100, affine projector228to128, dual CE, separate
  gradient clipping50, SGD and sample-weighted G aggregation retain their
  source. Current-round mix-large inference uses each client's trained G/F/P;
  aggregated G is broadcast at the next training call. All five older classifier
  definitions and the entire previous executable method AST remain unchanged.
  Four active DAGS groups cover both datasets/fleets/all splits at batch64;
  twenty old entries remain comments at512. Thirty-four main checks pass,
  including full-batch64 shared classifier/dual-CE gradient/two-SGD-update
  identity on both schemas, independent aggregation/mean-client-metric oracles
  and twelve native T2 CPU cases with100 nonempty clients at K100. All final
  FP32 and packed three-component fleet reloads reproduce metrics exactly.
  Sixty legacy server checkpoint pairs and1800 private-branch/client/round
  state-digest pairs match except timing. Reopened workbooks cover72fixture
  records with full metrics, per-class diagnostics and labeled fractional mean
  matrices; thirty old-model K100records are reporting fixtures only. Mean
  client F1/MCC remain separate from metrics derived from the diagnostic mean
  matrix. DAGS-only metadata/versioned outputs and final self-contained packed
  inference bundles use dagsnet_compact_v2. Ordinary checkpoints retain the
  actual shared auxiliary; pair latest private states with an equal-round
  server checkpoint. No cache or automatic training resume was added. Existing
  auxiliary/independent-head/optimizer/evaluation and classifier reconstruction
  qualifications remain explicit. Evidence:
  scratch/fedmrl_dagsnet_integration/validation.json and classifier_checks.json.
  Report: reports/audits/FedMRL_DAGSNet_implementation.md. No real-data or
  Kaggle/GPU benchmark ran; temporary training weights are removed. Next:
  user's selected Kaggle suite and final-round artifact review. Finalizing
  experiments does not establish their completion or select another FL method.

- Previous method: FedSA with compact DAGSNet v2, locally validated 2026-11-15.
  User explicitly selected DAGSNet after TFL; the earlier EXLSTM run deferral
  is not silently revoked. Shared DAGSNet source/configuration is embedded
  verbatim, with raw128 and its trainable calibrated head. FedSA losses,
  private persistent Adam models, post-step prototype collection, count-weighted
  prototype/EMA updates, averaged-fleet-matrix evaluation and all five prior
  classifier definitions retain their source. Four active DAGS groups cover
  both datasets/fleets/all splits at batch64; twenty prior entries remain
  comments at512. Thirty-eight checks pass: full-batch64 shared objective/
  gradient/two-Adam-update identity on both schemas, independent EMA/fractional
  matrix oracles and twelve native T2 CPU cases with100 active clients at K100.
  Final packed fleets reproduce evaluation exactly; ordinary round checkpoints
  retain named client0 representative states, anchors and evaluation scope.
  Sixty legacy checkpoint comparisons and600private-client/round state digests
  preserve weights, anchors, matrices, scores and losses. Timing and corrected
  Support metadata are the only exceptions. A pre-existing int truncation bug
  is corrected by rounding common-test class support; the exporter also repairs
  Support from available saved FedSA matrices without changing matrix cells
  or scores. Reopened workbooks cover72fixture records and full metrics with
  labeled fractional matrices; thirty old-model K100records are reporting
  fixtures only. DAGS-only cache guards validate configuration/settings/final
  histories/matrices/support and outputs use dagsnet_compact_v2. Legacy cache
  behavior remains; old missing matrices are not reconstructed. Existing
  minibatch regularization/prototype, fixed anchor embedding, Eq3 and focal/
  optimizer qualifications remain explicit. Evidence:
  scratch/fedsa_dagsnet_integration/validation.json, classifier_checks.json and
  support_recovery_checks.json. Report:
  reports/audits/FedSA_DAGSNet_implementation.md. No real-data or Kaggle/GPU
  benchmark ran. Next: user's selected Kaggle suite and final-round artifact
  review; await explicit instruction before another method.

- Previous method: TFL with compact DAGSNet v2, locally validated 2026-11-15.
  User explicitly selected this integration after FedNH. Shared DAGSNet source
  and configuration are embedded verbatim, including its original trainable
  head/raw128 interface. All189 parameter tensors use unchanged signed
  vehicle/RSU/cloud aggregation; all108 BN buffers retain the separate positive
  window-count rules and per-tier integer casts. Original SGD/lr0.005, CE,
  eligibility, frozen D01-D12/context/hash, single-global-model evaluation and
  all five previous classifier paths preserve their executable source. Four
  active DAGS groups cover both datasets/fleets/all splits at batch64; twenty
  prior groups remain comments at512. Thirty-seven main checks pass, including
  full-batch64 classifier identity on both schemas and an independent signed
  parameter/positive-buffer aggregation oracle. Twelve native T2 CPU cases
  verify100 eligible clients and five active RSUs at K100, finite states and
  exact FP32/packed evaluation reload. Sixty legacy checkpoint pairs match
  except timing and90context/configuration/aggregation sidecars match bytewise.
  Both reopened Excel reports match72fixture records, complete metrics and
  labeled raw matrices; thirty legacy K100records are reporting fixtures only.
  DAGS-only extension/configuration metadata and final packed artifacts use
  dagsnet_compact_v2; ordinary round checkpoints, simple fifth-cell audit,
  account-independent paths and TFL labels remain. The existing cloud rule
  is a documented gap completion, not recovered author code; no new mechanism
  or performance retuning was added. Evidence:
  scratch/tfl_dagsnet_integration/validation.json and classifier_checks.json.
  Report: reports/audits/TFL_DAGSNet_implementation.md. No real-data or
  Kaggle/GPU benchmark ran. Next: user's selected Kaggle suite and final-round
  artifact review; await explicit instruction before another method.

- Previous method: FedNH with compact DAGSNet v2, locally validated 2026-11-15.
  User explicitly selected this integration after the four-method Excel check.
  The shared DAGSNet source/configuration is embedded verbatim. The unchanged
  FedNH wrapper removes its ordinary head, L2-normalizes raw128 and applies the
  frozen prototype head at scale30. Original SGD, CE, uniform body aggregation,
  count-weighted unit class means, normalized rho0.9 EMA and all five previous
  classifier paths retain their executable source. Four active DAGS groups
  cover both datasets/fleets/all splits at batch64; twenty old entries remain
  comments at512. Thirty-six main checks and two full-batch64 identity cases
  pass. Twelve native T2 CPU cases cover100 nonempty clients at K100, finite
  states and exact FP32/packed checkpoint evaluation. Sixty legacy checkpoint
  pairs, including prototypes/configuration/metrics, match except timing. Both
  reopened workbooks cover72fixture records, full metrics and labeled raw
  matrices; thirty legacy K100records are reporting fixtures only. DAGS-only
  configuration/adapter metadata and final packed backbone plus FP32 prototype
  and scale artifacts use dagsnet_compact_v2. Canonical checkpoint semantics,
  simple fifth-cell inspection and account-independent resolver remain. Both
  real local CSV pairs/partition directories resolve without training on them.
  Orthogonal initialization and normalized author-branch qualifications remain
  explicit; this is not an exact reproduction of every printed paper equation
  or the complete EDL-CMSO pipeline. Evidence:
  scratch/fednh_dagsnet_integration/validation.json and classifier_checks.json.
  Report: reports/audits/FedNH_DAGSNet_implementation.md. No real-data or
  Kaggle/GPU benchmark ran. Next: user's selected Kaggle suite and final-round
  artifact review; await explicit instruction before another method.

- Previous method: FedPLVM with compact DAGSNet v2, locally validated 2026-11-15.
  User explicitly selected this integration after MP-FedCL. The shared DAGSNet
  source/configuration is embedded verbatim. Its original post-ReLU raw128
  features are nonnegative, matching the paper's feature-domain assumption
  without an extra activation or wrapper. Dual FINCH, CE/alpha/correction
  losses, model aggregation, classifier inference and all five older classifier
  paths retain their executable source. Four active DAGS groups cover both
  datasets/fleets/all splits at batch64; prior twenty entries remain comments
  at512. Forty-one main checks and two full-batch64 schema cases pass. Twelve
  native T2 CPU cases verify100active clients at K100, finite model/cluster/mean
  states and exact FP32/packed classifier reload. All60legacy checkpoint pairs
  and60prototype-aggregation snapshots match except timing. Positive-domain
  loss values/gradients match isolated methods from the local author snapshot.
  Both reopened workbooks cover72fixture records with full metrics and labeled
  raw matrices; thirty old K100records are reporting fixtures only. DAGS-only
  configuration/packed artifacts use dagsnet_compact_v2; canonical model/metric
  checkpoint semantics remain, without training-resume or result-cache additions.
  Existing clamp, correction paper/code difference,1500/class cap,E=1 limit,
  optimizer/preprocessing and local-resolver qualifications remain explicit.
  Kaggle recursive paths pass; actual local resolver failures due to omitted
  Data_Clients fallbacks are recorded honestly. Worker limits apply only to
  isolated CPU validation copies, not the production notebook. Evidence:
  scratch/fedplvm_dagsnet_integration/validation.json and classifier_checks.json.
  Report: reports/audits/FedPLVM_DAGSNet_implementation.md. No real-data or
  Kaggle/GPU benchmark ran. Next: user's selected Kaggle suite and final-round
  artifact review; await explicit instruction before selecting another method.

- Previous method: MP-FedCL with compact DAGSNet v2, locally validated 2026-11-14.
  User explicitly selected this integration after FedLSA. The shared DAGSNet
  backbone/configuration is copied verbatim, with original raw128/logit output.
  No feature normalization or wrapper was added. MP-FedCL clustering, padding,
  contrastive loss, parameter aggregation and nearest-prototype inference retain
  their original executable source; all five earlier classifiers are unchanged.
  Four active DAGS groups cover both datasets/fleets/all splits at batch64;
  earlier twenty entries remain comments at512. Forty-one main checks, two
  full-batch64 classifier/method cases and a padding oracle pass. Twelve native
  T2 CPU cases cover100active clients at K100, complete three-centroid slots,
  finite states and exact model/pool/packed inference reload. All60legacy
  checkpoint/model/pool pairs match except timing. Both reopened Excel reports
  cover72records with full metrics and labeled matrices; thirty old K100records
  are reporting fixtures only. Report-only key-name assertions were corrected
  and rerun from saved CPU JSON, without source changes or repeated training.
  Outputs use dagsnet_compact_v2; ordinary checkpoints retain the full pool and
  DAGS-only configuration plus final packed weights. No result cache or resume
  mechanism was introduced. Inherited focal loss, same-class notation resolution
  and aggregated-server test protocol remain explicit qualifications. Evidence:
  scratch/mpfedcl_dagsnet_integration/validation.json and classifier_checks.json.
  Report: reports/audits/MP-FedCL_DAGSNet_implementation.md. No real-data or
  Kaggle/GPU benchmark ran. Next: user's selected Kaggle suite and final-round
  artifact review; await explicit instruction before selecting another method.

- Previous method: FedLSA with compact DAGSNet v2, locally validated 2026-11-14.
  User explicitly selected this integration after the GPU quota reset. The
  canonical DAGSNet source/configuration remain identical to models/dagsnet.py.
  A parameter-free FedLSA wrapper normalizes raw128 features and exposes the
  unchanged classifier head for server anchors. Original FedLSA calculations
  and all five earlier classifiers remain unchanged. Four active DAGS groups
  cover both datasets/fleets and three splits, with DAGS batch64 and earlier512.
  Forty-two main checks, two full-batch64 classifier/method oracle cases and
  five cache probes passed. Twelve native T2 CPU cases cover100eligible clients
  at K100, exact FP32/packed evaluation reload and finite model/anchor states.
  All60old/new legacy checkpoint pairs and metrics match except timing. Both
  reopened workbooks cover72fixture records with full metrics and labeled raw
  matrices; thirty legacy K100records are reporting fixtures only. DAGS-only
  cache guards reject missing matrices and mismatched configuration/adapter/T.
  Artifacts use dagsnet_compact_v2 and retain ordinary round checkpoints,
  configuration/adapter metadata and final packed weights. The five-cell layout
  and simple final audit remain. Existing focal-vs-CE, separation-temperature
  placement and Trust ID-scale qualifications are preserved explicitly; this
  integration does not claim exact agreement with every printed equation.
  Evidence: scratch/fedlsa_dagsnet_integration/validation.json,
  classifier_checks.json and cache_checks.json. Report:
  reports/audits/FedLSA_DAGSNet_implementation.md. No real-data or Kaggle/GPU
  benchmark ran here. Next: user's selected Kaggle suite and final-round
  artifact review; await explicit instruction before selecting another method.

- Previous method: CAFedCL with compact DAGSNet v2, locally validated 2026-11-11.
  User explicitly selected this method after reporting FedCD finished. The
  standalone inline classifier and configuration match current FedCD and
  models/dagsnet.py exactly, including compression/cache behavior. Full batch64
  identity probes on both schemas match initialization, outputs, gradients and
  two Adam updates. CAFedCL's original loss, confidence aggregation, optimizer,
  evaluation and all five previous classifier paths are unchanged. Four active
  DAGSNet groups cover both datasets/fleets and three splits; prior twenty
  entries are comments. DAGS batch64 and prior512 are preserved. Artifacts use
  dagsnet_compact_v2 with ordinary per-round states, configuration metadata and
  final packed INT8 export. The fifth cell retains simple canonical inspection.
  Forty-two main checks plus two full-batch identity cases passed: twelve
  standalone native T2 CPU configurations, all100clients at K100, strict and
  packed reload parity, sixty identical legacy checkpoint/prototype pairs and
  full Excel values/styles/diagnostics for72fixture records. Thirty old-model
  K100records are reporting fixtures only. Evidence:
  scratch/cafedcl_dagsnet_integration/validation.json and classifier_identity.json.
  Report: reports/audits/CAFedCL_DAGSNet_implementation.md. No real-data or
  Kaggle/GPU experiment ran here. Next: user runs this revised notebook and
  reviews final-round JSON/checkpoints and both Excel files. Await explicit
  instruction before switching methods.

- Previous method: FedCD with compact DAGSNet v2, locally validated2026-11-11.
  User reports its run finished 2026-11-11; final GPU artifacts are unreviewed.
  Latest clarification: correctness takes priority; slow execution is acceptable.
  A completed derived-weight cache preserves exact outputs/gradients/checkpoints;
  current-source evidence: scratch/fedcd_dagsnet_cache/validation.json. No further
  performance changes are requested.
  Latest user instruction supersedes standard full-variant assumptions: preserve
  every stated classifier operation and use resource-efficient assumptions for
  missing details. Four compact Dense/Inception/Alex/Fire branches, native16frame
  single-channel input, per-branch attention, BN/dropout, flatten/concat864 and
  latent128/head are retained. Explicit assumptions include widths/depths,
  dropout0.2,10percent magnitude pruning and per-output INT8 weight grids/STE.
  Compute remains FP32 dense; packed export stores actual INT8 weights. No
  hardware quantization speedup is claimed. Parameter counts187286CIC/187028Trust
  replace the earlier16.49M reconstruction, not an author-reported size.
  FedCD math and all five previous classifier paths are unchanged; DAGS batch64,
  previous512. Forty-four distinct checks passed:12nativeT2CPU cases, K100,
  60identical legacy checkpoint pairs, exact packed reload, full Excel coverage.
  Full batch64 CPU gradients and compression/version-reporting checks pass.
  v2 artifacts use a separate dagsnet_compact_v2 output directory; earlier
  DAGSNet JSON remains visible as DAGSNet-previous in Excel. Original source
  and configuration are archived. Report:
  reports/audits/FedCD_DAGSNet_compact_implementation.md. Evidence:
  scratch/fedcd_dagsnet_compact/validation.json and classifier_checks.json.
  No real-data/Kaggle/GPU benchmark ran during local validation. Uploaded notebooks retain
  their earlier revision; upload the revised file for compact-v2 experiments.
  The user's later CAFedCL selection supersedes this earlier pending handoff.

- Latest user priority: FedSA EXLSTM work/runs remain deferred.
  FedMRL's earlier deferral was superseded by its explicit selection. The user
  subsequently selected DAGSNet with FedCD, then CAFedCL as recorded above. Existing FedSA
  integration is retained. This
  deferral does not report completed GPU experiments or authorize deletion.

- Previous FL method: FedMRL, EXLSTM integration locally validated 2026-11-10.
  Shared raw128/trainable-head classifier feeds the unchanged auxiliary100,
  affine228-to-128 fusion, nested prefix and independent dual CE. Only the
  auxiliary model is averaged; private models/projectors and local auxiliary
  branches remain available for native mix-large inference. Existing SGD
  lr0.01, momentum0.9, decay0.001 and separate clip50 remain unchanged.
  Four active EX groups cover both datasets/fleets and all three splits;
  sixteen earlier entries remain comments. Twelve standalone T2 CPU EX cases
  reload all personalized components and exactly reproduce fleet evaluation.
  Twenty-four legacy cases match 48 server checkpoint pairs and 1,440 private
  branch/client/round state-digest pairs. Excel covers 60 fixture records,
  all five classifiers, full metrics and fractional mean confusion matrices.
  Independent two-client T10 probes remained finite for both input schemas
  and seeds42/7. Source, syntax, canonical workflow and reporting checks pass.
  Evidence: scratch/fedmrl_exlstm_integration/validation.json. Report:
  reports/audits/FedMRL_EXLSTM_implementation.md. Inherited reconstruction,
  participation and latest-only private-checkpoint qualifications remain.
  No real-data/Kaggle/GPU benchmark ran. Next: selected Kaggle suite and
  review of final-round JSON, Excel and matching private/server artifacts.

- Previous method: FedTGP, EXLSTM integration locally validated 2026-11-10.
  Shared raw128/trainable-head backbone feeds unchanged private-model CE/MSE,
  post-training full prototype extraction and trainable server prototypes.
  Native nearest-prototype inference and per-client metric averaging remain.
  Default local lr 0.01 caused nonfinite EXLSTM prototypes on raw CAN fixtures;
  the user authorized a CIC-specific learning-rate investigation. Selected
  runner override: EXLSTM+CIC local lr 1e-10 only; other 18 selectable groups
  retain 0.01, with server lr 0.01 everywhere. No architecture, preprocessing,
  loss or clipping change. Actual rates are saved in checkpoint method_config.
  Cell 4 has four active EX groups/three splits; earlier 16 entries are comments.
  Fifty-seven distinct checks passed: CIC EX full T10/Trust T2 CPU fixtures across
  both fleets/all splits, 100 active clients at K=100, matching generator/private
  bundle reload, 48 identical legacy server checkpoints, 480 matching private
  state digests and 60 Excel records. Earlier candidate 1e-9 failed longer tests
  and was rejected. Independent seed7/K10/T10 stress passed at 1e-10. Full Excel
  metrics and fractional fleet matrices are preserved. Evidence:
  scratch/fedtgp_exlstm_integration/validation.json. Report:
  reports/audits/FedTGP_EXLSTM_implementation.md. No real-data/Kaggle/GPU run;
  next is the user's selected Kaggle execution and final-artifact review.

- Previous method: TFL, selected and locally validated on 2026-11-09.
  The user renamed the notebook to federated_train_src/Src/TFL.ipynb.
  Visible labels and new JSON/checkpoint method tags now use TFL. Existing
  tfl_cnn script/result prefixes and frozen context/configuration references
  are retained; the exporter normalizes legacy method tags to TFL. Compilation
  and mixed old/new JSON exports passed without training. Rename evidence:
  scratch/tfl_label_rename/validation.json.
  Shared EXLSTM retains raw128 and a trainable head. All sixteen parameter
  tensors receive the unchanged signed vehicle/RSU/cloud aggregation; its
  buffer tuple is empty. Original D01-D12 reconstruction choices, historical
  configuration hash, exact context bytes, SGD and global-model evaluation
  are retained. Only EX runs add separate classifier_extension metadata.
  Cell 4 groups twenty entries with four EXLSTM groups active and three
  splits each. Excel covers all five classifiers and full metrics/diagnostics.
  Sixty-two checks passed: twelve standalone T2 EXLSTM CPU configurations
  with 100 eligible clients at K=100, exact reloaded evaluation, 48 identical
  prior-classifier checkpoint pairs, 72 identical method sidecars and 60
  Excel records. Signed aggregation/empty-buffer oracles and independent
  source review passed. Evidence:
  scratch/tfl_exlstm_integration/validation.json. Report:
  reports/audits/TFL_CNN_EXLSTM_implementation.md. No live Kaggle/GPU or
  real-data benchmark was run. Next: selected Kaggle suite and final-round
  artifact review; await the user's next-method instruction.

- Previous method: FedNH, selected on 2026-11-08 and locally validated
  2026-11-09. Shared EXLSTM extractor uses the unchanged FedNH wrapper:
  normalized raw128, frozen orthogonal prototype head and fixed scale30.
  Existing SGD, uniform body averaging, count-weighted normalized prototype
  EMA, single-global-model inference and checkpoint schema are retained.
  Cell 4 groups all twenty entries, four EXLSTM groups active with three
  splits each. Excel covers all five classifiers and full metrics/diagnostics.
  Sixty local checks passed: twelve standalone T2 CPU EXLSTM configurations
  with 100 eligible clients at K=100, exact checkpoint evaluation reproduction,
  48 identical legacy checkpoint pairs and 60 Excel records. Both real CSV
  paths resolve locally; no real-data or Kaggle/GPU benchmark was run.
  Independent read-only source review found no new defect. Evidence:
  scratch/fednh_exlstm_integration/validation.json. Report:
  reports/audits/FedNH_EXLSTM_implementation.md. Next: selected Kaggle runs
  and final-round artifact review; the user subsequently selected TFL.

- Previous method: FedPLVM, explicitly selected on 2026-11-08. The shared
  EXLSTM supplies logits/raw128 features to the existing CE, alpha-sparsity
  contrastive and author-code correction objectives. Original executable
  training, dual FINCH, model aggregation, inference, preprocessing, metrics
  and checkpoint calculations are retained. Cell 4 groups all twenty entries
  with four EXLSTM groups active and all three splits. Excel includes all
  five classifiers and full summary/trajectory/per-class/matrix coverage.
  Sixty-seven checks passed: twelve standalone T2 EXLSTM CPU configurations,
  48 identical prior-classifier checkpoint pairs, 48 identical aggregation/
  prototype snapshots, strict reload/evaluation, paths and 60 Excel records.
  Shared summary formatting/values match the canonical FedNH reference.
  Independent source review found no new defect. The existing signed-cosine
  clamp, correction paper/code difference, 1500/class cap, E=1 limitation and
  inherited processing/resolver differences remain documented. Evidence:
  scratch/fedplvm_exlstm_integration/validation.json. Report:
  reports/audits/FedPLVM_EXLSTM_implementation.md. Next: selected Kaggle runs
  and final-round artifact review. No live Kaggle/GPU benchmark was performed.

- Previous method: FedSA, explicitly selected on 2026-11-08. The shared EXLSTM
  backbone supplies raw128 features, logits and a linear head for anchor
  calibration. Original FedSA executable training/evaluation and the four
  previous classifier definitions are retained. Cell 4 uses the grouped
  twenty-entry layout with four EXLSTM groups active, all three splits.
  Excel includes all five classifiers, full metric columns, per-class
  diagnostics and unrounded fractional fleet confusion matrices.
  Fifty-four local checks passed: twelve standalone T2 EXLSTM CPU cases,
  48 original/new legacy checkpoint pairs, 240 identical private model pairs,
  account-independent paths and 60 Excel records. Checkpoints now add a named
  client-0 model state alongside anchors; they are not full fleet/resume
  bundles. Inherited paper/benchmark qualifications are documented. Evidence:
  scratch/fedsa_exlstm_integration/validation.json. Report:
  reports/audits/FedSA_EXLSTM_implementation.md. Next: selected Kaggle runs
  and final-round artifact review. No live GPU benchmark was performed.

- Previous method: MP-FedCL, explicitly selected on 2026-11-08. EXLSTM is
  integrated using the shared logits/raw-feature interface. The original
  KMeans, prototype padding/pooling, contrastive loss, parameter aggregation
  and nearest-prototype inference retain their prior source. Cell 4 uses the
  grouped twenty-entry layout with four EXLSTM entries active and all three
  splits. Excel includes all five classifiers and the agreed metric columns.
  Twelve standalone two-round CPU EXLSTM cases and 48 legacy checkpoint pairs
  passed. Both Excel files matched their JSON records. Evidence:
  scratch/mpfedcl_exlstm_integration/validation_results.json. Report:
  reports/audits/MP-FedCL_EXLSTM_implementation.md. Next: user runs the selected
  Kaggle suite and reviews final artifacts. The user reports this Kaggle
  benchmark is running; final GPU artifacts remain unreviewed.

- Previous method: FedLSA. EXLSTM is integrated in FedLSA.ipynb using the shared
  backbone, identity projection, L2-normalized features and classify(h) for
  server anchor optimization. All four prior classifier definitions remain
  available. The notebook runner defaults to EXLSTM only, with four dataset/
  fleet groups and all three splits. All five classifier entries are grouped
  together in one experiments list for each dataset/fleet combination, matching
  the user's screenshot. The other sixteen entries are commented for manual
  selection. Both Excel reports include every enabled
  classifier and the agreed full metric columns. New metrics also retain raw
  confusion matrices for final diagnostics.
  Validation passed for 12 standalone two-round CPU cases with 100 active
  clients in the K=100 fixtures, strict reload/prediction checks, four-classifier
  regression comparisons, nested paths and Excel value checks. Evidence:
  scratch/fedlsa_exlstm_integration/validation_results.json. The report at
  reports/audits/FedLSA_EXLSTM_implementation.md documents inherited paper and
  preprocessing differences. The user reports the runs complete on 2026-11-08;
  final artifacts await review.
  FedCD and CAFedCL runs are user-reported finished; artifacts await review.

- Previous task: FedCD Excel reporting. The final summary and trajectory use
  the same metric columns as CAFedCL. Verified the added fields for both datasets
  using saved synthetic-run JSON and fixtures. Existing JSON can be re-exported.
  A cross-check with all eight requested reference exporters confirmed common
  metric parity on identical inputs. See the latest audit entry for differences.

- Previous method: CAFedCL. The user explicitly authorized adding the existing
  EXLSTM backbone and exporting results to Excel. CAFedCL receives the same
  logits and 128-dimensional latent features used by its other classifiers.
  The runner retains all 16 previous entries and adds four EXLSTM entries.
  Both dataset workbooks include all five classifiers in the final summary,
  trajectory and confusion matrix sheets. The summary and trajectory include
  overall accuracy, micro/macro/weighted precision, recall and F1, and MCC.
  Local synthetic checks passed for all 60 combinations with two rounds each.
  Next: user selects the desired
  entries in Kaggle and runs the real benchmark. Full GPU results are pending.

- FedCD classifier integration. User explicitly
  authorized integration on 2026-11-04 and selected recurrent-attention backbone
  only, no VAE.
- Deliverables: federated_train_src/Src/FedCD.ipynb and reusable classifier
  federated_train_src/models/ex_lstm.py. Report:
  reports/audits/FedCD_EXLSTM_implementation.md. Frozen choices:
  reports/audits/EXLSTM_selected_configuration.json.
- Reconstruction: two bidirectional layers64/32 per direction; ReLU candidate
  and cell-output, sigmoid gates, additive missing-operator interpretation;
  raw hidden carries recur, interpolatedHIS emits. Directional dot attention
  across canonical16frames, weighted concatenated context, dropout.3, Linear64
  to latent128 and trainable class head. Canonical windows/strides/labels and
  existing FedCD CE/distillation retained. This is a declared reconstruction,
  not exact SIoV-IDS author-code recovery or the full VAE-based detector.
- Existing FedCD pooled-vector fusion/GMM/consolidated-loss source unchanged;
  preserved math was numerically compared. Source-paper discrepancies remain
  qualified: sigmoid gate versus spatial softmax, expected-mean similarity
  versus unspecified distribution/MMD distance, covariance clamp, shared GMM,
  notebook server lr.001 versus paper.01. No new exact-FedCD-fidelity claim.
- On 2026-11-05 the user restored their own FedCD version and requested an
  additive integration. The current notebook uses that version's simulator,
  resolver, preprocessing, exporter, cache and checkpoint audit. EXLSTM was
  added to the model factory, CLI, runner, exporter and audit sample paths.
  Existing display strings use escapes where needed for ASCII source.
- Runner: all 16 restored entries and four new EXLSTM entries are active.
  EXLSTM spans both datasets and fleets with all three Dirichlet splits.
  The user selects EXLSTM by commenting out the other entries in Kaggle.
- FedCD's Excel exporter now includes LightweightBERT and EXLSTM in all three
  workbook sections. Verified against saved synthetic run JSON and fixtures
  covering all configured combinations.
- Validation of the current file: five-cell IPython-aware compilation,
  source comparison against the user's restored base, one-round synthetic
  CPU CLI runs in all 12 EXLSTM configurations, strict checkpoint reload in
  each group and both Excel exports. The restored resolver found synthetic
  inputs for both datasets. Real local inputs at its expected paths and
  live Kaggle/GPU execution remain unverified.
- Evidence: scratch/fedcd_exlstm_integration/additive_integration/validation.json.
  The prior 17 main and 7 workflow records refer to the 2026-11-04 revision.
  Inherited cache behavior can skip runs when a matching summary exists.
- Next: user uploads updated notebook, enablesGPU, runs cells0-2 then selected
  EXLSTMrunnergroups and final audit. Review actual final artifacts before
  upgrading benchmark status. Await user sign-off before another method.

After meaningful authorized work, update this handoff and append a concise log
entry with date, scope, changed paths, checks and results, unresolved issues, next
action, and any explicit method-switch sign-off. Keep reported claims separate
from verified results. Do not upgrade status without artifact evidence. Do not
use memory updates as permission to inspect unrelated methods. Keep this file
concise; link larger experiment evidence rather than duplicating raw output.

### Progress log

- 2026-10-27: Created AGENT.md and the AGENTS.md discovery entry point at the
  user's request. Captured the latest directives and noted historical status
  conflicts. Only workflow documentation was created; no method files changed
  and no experiments were run. Validation: both documents read back successfully;
  ASCII content and the AGENTS.md target were checked.

- 2026-10-27: Consolidated all workflow guidance into AGENTS.md after the user's
  filename correction; removed the redundant AGENT.md. Verified the consolidated
  content and ASCII encoding. No method files changed.

- 2026-10-27: Audited only MP-FedCL against the supplied journal paper; inspected
  relevant rendered equations and algorithms. Exact LightweightBERT CPU
  forward/backward passed for 8-feature/6-class and 7-feature/4-class inputs.
  Reproduced server prototype compression, contrastive underflow, singleton batch
  failure, Trust scaling mismatch, actual CSV setup failures, and local resolver
  failures. Found omitted splits, incorrect strides, and static CUDA placement
  defects. Report: reports/audits/MP-FedCL_LightweightBERT_review.md. Notebook
  SHA-256 remained dbfebc4ad3e4a9a00c8aa6375cc8b8189c977b1b391601b272a8d238849db2b0.
  No production code or notebook changed, no benchmark training ran, no method
  switch sign-off received. Next step is the user's follow-up on this audit.

- 2026-10-27: Following the user's Kaggle/workflow clarification, corrected only
  MP-FedCL.ipynb. Preserved all four classifiers and cells 0/1. Restored canonical
  data schemas, preprocessing, path handling, strides, metrics, and final-only
  summaries; corrected prototype collection/padding, stable per-slot class-wise
  contrastive loss, device placement, local epochs, and singleton handling.
  Runner now covers all three splits; final audit validates every configured
  checkpoint and the method's prototype pool. 31 validation records passed,
  including two-round BERT CPU fixtures for both datasets, checkpoint reload/audit,
  and embedded Excel export. Full Kaggle/GPU benchmarks remain pending. Notebook
  SHA-256: b3977e53220f9fcf501eeab78b0a4f8f43068289114a0881ca0e9cf8e528f8d1.
  Reference notebook hashes remained unchanged. No method switch sign-off received.

- 2026-10-28: User explicitly selected FedPLVM for objective method/classifier
  comparison and requested three critique passes. Completed a read-only review
  of the supplied paper, official author code, and selected notebook. Confirmed
  native classifier-head inference, two-stage FINCH, and weighted full-model
  exchange. Found signed-feature/clamped-cosine domain mismatch and a 1,500/class
  prototype extraction cap; local_epochs is ineffective beyond its default E=1.
  Qualified the correction discrepancy as paper-versus-author-code, since the
  notebook follows released code. Verified coarse FINCH selection is correct.
  Saved reports/audits/FedPLVM_method_classifier_review.md and probe evidence.
  No notebook changed; SHA-256 remained
  66942346a2af3f179ea1c281f2e3ea32a09ac5dc970a1b547757296abf55df4f.
  No accuracy-based judgment, benchmark training, or GPU execution was performed.

- 2026-10-29: User explicitly selected FedTGP and its author-source directory.
  Completed a read-only paper/source analysis. Confirmed private client models,
  trainable server prototypes, valid local classifier training, and native
  nearest-prototype inference. Reproduced stale pre-update prototype uploads;
  documented Eq. (9) margin and Eq. (11) regularizer paper/code differences.
  Checked Eq. (10) values/gradients, signed 128-D generator operation, 15-file
  compilation, serialization and distance edge cases, and unchanged 23-file
  hashes/clean Git state. Saved reports/audits/FedTGP_method_source_review.md
  and scratch/fedtgp_audit evidence. No notebook or production code changed;
  no GPU, Kaggle, or full benchmark execution. Track remains undetermined.
  Next step is the user's follow-up on this method; no further switch inferred.

- 2026-10-29: User explicitly requested the FedTGP Kaggle notebook with MLP,
  CNN, GRU, and LightweightBERT, then chose author-code sample-MSE local training.
  Created only federated_train_src/Src/FedTGP.ipynb plus implementation evidence.
  Preserved canonical models/infrastructure, implemented private client models,
  post-update full prototype extraction, printed Eq. (9), Eq. (10), and native
  nearest-prototype inference. Runner covers 48 Track B configurations. Added
  every-round server checkpoints and latest-only private state bundles with
  strict final audit; no historical client-state reconstruction or auto-resume.
  Passed 51 root checks and 17 independent shared checks, including actual
  two-round CPU runs for all backbones/both schemas, fresh BERT CLI processes,
  all-split fixtures, full state reloads, rejection and Excel export. Canonical
  notebook hashes unchanged. No Kaggle/GPU/full benchmark execution. Report:
  reports/audits/FedTGP_notebook_implementation.md. Next: Kaggle smoke and full
  dataset-specific rounds; no further method switch authorized.

- 2026-10-29: User reported an experiment-output formatting discrepancy and
  explicitly accepted leaving the current run unchanged. Reinforced uniform
  notebook structure and shared console/report templates; added a canonical
  comparison to pre-delivery checks. Only AGENTS.md changed. No notebook edits,
  cross-method inspection, or experiments were performed for this clarification.

- 2026-10-29: User supplied a fifth-cell prototype-comparison AssertionError,
  requested explanation only, and reaffirmed consistency as MANDATORY. Recorded
  the canonical checkpoint-cell boundary and separate-script location for deep
  validation, at the user's request to retain the rule. Only AGENTS.md changed;
  no notebook correction, experiment, or checkpoint inspection was performed.
  Error cause remains unverified; await the user's follow-up on FedTGP.

- 2026-10-29: User explicitly requested the fifth-cell correction. Replaced only
  FedTGP.ipynb cell 4 with the inspected FedAvg checkpoint template, retaining
  canonical banners and PASS/MISSING lines, final-only paths/metrics, method
  title/classifier substitutions, and basic state/final-round checks. Removed
  prototype regeneration, full-model reconstruction, client-bundle, trajectory,
  and JSON comparisons from this cell. Thirteen focused checks passed; cells
  0-3, metadata, and canonical reference remained unchanged. No training rerun,
  GPU/Kaggle execution, or benchmark result inspection. Evidence:
  scratch/fedtgp_checkpoint_cell_fix/validation_results.json. Next: inspect
  existing Kaggle checkpoints using the corrected cell; no method switch.

- 2026-10-29: User supplied the nested Kaggle dataset mount; restored first-cell
  recursive /kaggle/input/ discovery in an interrupted turn. Eight focused checks
  passed, including a matching nested fixture; no live Kaggle files inspected.
  The user then explicitly requested comparison with FedPLVM and other shared
  references. Standardized only FedTGP's audit, exporter, runner, progress and
  final-inspection presentation; all non-print simulator AST remained unchanged.
  Twenty-four focused checks passed, including nested resolver/audit discovery,
  standalone BERT CPU fixtures on both schemas, runner dispatch and workbook
  checks. Reference hashes unchanged. No GPU/full benchmark verified.
  Noted existing FedPLVM /100 ID scaling differs from required maxima 94/95;
  reference remained untouched and cross-method equivalence is not certified.
  Report: reports/audits/FedTGP_shared_workflow_standardization.md. Next: update the
  Kaggle notebook copy and inspect its actual output; no method switch.

- 2026-10-29: User confirmed experiments will run on several Kaggle accounts and
  directed following FedPLVM. Verified the current FedTGP recursive input search,
  standard working paths, shared runner shape and absence of account-specific
  paths in seven source checks. Recorded multi-account portability as a standing
  rule. Only workflow documentation/evidence changed; notebook hash unchanged,
  no account access or experiment execution. Next: use the same updated notebook
  with the benchmark dataset attached on each account; no method switch.

- 2026-10-29: User questioned whether the BERT author already simplified the
  architecture. Read Fed-CALiBER Section IV-A, visually checked pages6-7/Table2,
  and compared the current embedded canonical classifier. Confirmed reduced
  encoder4/256/4/1024 and 3,200,390 current CIC parameters; paper reports ~3.4M.
  Distinguished matching encoder dimensions from the adapted numeric-input,
  128-D, non-MLM benchmark pipeline. Saved architecture clarification/evidence;
  no notebook or model source changed, no training performed, no method switch.

- 2026-10-29: User clarified the research objective: validate existing approaches
  in the project's own context, allowing minor justified adaptations while
  requiring correct architectures, processing and core algorithms. Recorded
  this acceptance standard and its boundary with full original-pipeline
  reproduction. Only AGENTS.md changed; no method code, notebook, experiment,
  or active-method selection changed.

- 2026-10-29: User explicitly switched from FedTGP to FedMRL and requested its
  paper/source analysis and four-backbone Kaggle notebook. Created only the new
  federated_train_src/Src/FedMRL.ipynb plus supporting evidence/report; updated
  AGENTS.md. Implemented independent-head dual CE, nested fusion, shared-small-
  model-only averaging and native mix-large inference, retaining private states.
  Documented the IoV auxiliary MLP100/private128 adaptation and source defects.
  Preserved canonical five cells, inputs, backbones, metrics, final-only reports
  and simple fifth-cell audit. All 48 configurations are enabled. Passed 71 root
  records, 23 independent shared checks and independent method probes; all four
  references, centralized BERT and original author source hashes are unchanged.
  Only synthetic CPU training ran; full Kaggle/GPU benchmarks remain pending.
  Removed generated synthetic checkpoint weights after verification, retaining
  reproducible scripts/logs/results. Report:
  reports/audits/FedMRL_method_and_implementation.md. Next: selected Kaggle runs,
  actual final-round artifact inspection; no further method switch authorized.

- 2026-10-29: User requested FedMRL certainty clarification and selected TFL-CNN
  (Two-Layer FL for 6G IoV) for paper explanation; user will find source code.
  Reconfirmed unchanged FedMRL hash and its 71/23 validation records, rereading
  core source paths without new training. Read new paper and visually inspected
  full pp3-6/Figs1-3; independent review agreed. Identified common architecture,
  two context-weighted aggregation stages and unresolved cloud-update/weight
  details. Added reports/audits/TFL_CNN_paper_review.md and scratch evidence;
  only documentation/evidence changed. No notebooks, original source, GPU runs
  or benchmarks changed. Next: review user-supplied author code; no TFL notebook
  implementation or further method switch inferred.

- 2026-10-29: User could not find TFL-CNN source and asked about the paper.
  Checked all ten PDF pages and URI annotations: no code/repository URL,
  availability or supplementary-code statement identified. This is paper-only
  evidence, not proof that no public repository exists. Recorded corresponding
  author Wei Liang's listed contact, weiliang@csu.edu.cn; nobody was contacted.
  Updated TFL_CNN_paper_review.md and code_availability_check.json. No notebook,
  implementation or experiment changed; aggregation ambiguities remain open.

- 2026-10-29: User asked whether TFL-CNN can be reconstructed from its paper.
  Rechecked Eqs4-9/Fig3 with independent critique: runnable reconstruction is
  feasible with declared assumptions, but no unique cloud update is specified.
  Code absence alone is not the obstacle; choosing normalization or a server
  gradient/interpolation rule changes the core algorithm. Updated paper review
  to distinguish routine defaults from core assumptions and a paper-guided
  reconstruction from verified exact fidelity. No implementation was requested,
  no notebook/source changed and no experiment ran. Author clarification/code
  remains needed to establish the intended cloud update.

- 2026-10-29: User relayed instructor's paper-as-written reconstruction rule
  and requested unclear parts plus handling proposals. Rechecked local paper
  and Aalto accepted manuscript Eqs4-9/Fig3 with independent critique. Clarified
  unusual explicit Eq4/Eq8 rules must be preserved. Documented Eq7 index/CE
  interpretations, context-domain/topology/local-default/stopping/security
  assumptions and a possible /M signed cloud parameter aggregation with
  aggregate-minus-current update. Cloud completion remains explicitly added,
  not a paper equation or implemented choice. Updated TFL_CNN_paper_review.md
  and current handoff only; no notebook/source edits or training. Next: user's
  methodological decision and explicit implementation request.

- 2026-10-29: User requested a TFL-CNN implementation plan with selected gap
  alternatives and documentation. Created TFL_CNN_implementation_plan.md,
  selected_configuration.json and two authoritative context manifests under
  reports/audits; updated paper review and AGENTS.md. Selected fivefixedRSUs,
  signed cloud-mean completion, Eq7/CE interpretations, unregularized localSGD
  .005, positive buffer aggregation separated from signed trainable parameters,
  canonical batching/eligibility and fixed48-configuration benchmark plan.
  Completed33 planning checks plus independent core/context reviews; resolved
  direct-load precision and exact-byte manifest hashing. Inspected canonical
  reference hashes unchanged. No notebook implementation or FL/GPU training
  performed. Next: explicit notebook implementation request using selectedplan;
  no further method switch inferred.

- 2026-10-29: User authorized writing the TFL-CNN notebook using the selected
  paper-based plan. Created only federated_train_src/Src/TFL-CNN.ipynb plus
  supporting implementation report/evidence; updated AGENTS.md. Preserved four
  canonical backbones and five-cell workflow, implemented shared-model localSGD/
  CE, literal signed Eq4/Eq8 parameters, selected Eq7/cloud completion, positive
  buffers with per-tier casts, embedded frozen contexts and nativeglobal eval.
  Configured48cases. Passed46root/29shared/60method/77context records, including
  actual two-round all-backbone CPU fixtures on bothschemas and fresh all-split
  BERT processes atK10/K100. Reference/plan/context hashes unchanged. Removed
  only generated synthetic weights after verification, retaining evidence.
  Report: reports/audits/TFL_CNN_notebook_implementation.md. No real-data/GPU/
  Kaggle/full benchmark or subsequent method switch; next is actualKaggle run
  and final-round artifact inspection.


- 2026-11-03: User explicitly returned to FedNH and requested source review,
  Lightweight BERT integration and three self-critique passes. Updated only
  FedNH.ipynb plus supporting report/evidence and this handoff. Corrected body
  weights/optimizer, added canonical BERT with the frozen normalized FedNH head,
  restored universal resolver/train-reference preprocessing/final-only artifacts
  and simple fifth cell; Track A12cases. Passed26main and8workflow records,
  including actual author-function numerical parity, all-backbone both-schema
  T2CPU learning, fresh BERT all-split K10/K100 fixtures, reloads and Excel.
  K100 had10active/90empty clients. Papers/source/other notebooks unchanged.
  Prior baseline fidelity and full real-data/Kaggle/GPU benchmarking remain
  unverified; documented original BERT BPE/MLM pipeline differences. Next:
  user's selected Kaggle runs and actual final-artifact review; no next switch.


- 2026-11-03: User selected SIoV-IDS paper for understanding the next classifier
  and checking source-code availability. Extracted all14pages, scanned the full
  text and URI annotations, and rendered relevant pages4-7/13. Explained
  VAE + EX-LSTM + attention, centralized training and per-packet processing;
  recorded conflicting activation/shape/attention/loss/training specifications.
  Fifteen targeted public queries found no verified author implementation;
  PDF gives data-on-request only. Created classifier review and scratch evidence,
  updated this handoff. No notebook/source edits, training, author contact, new
  FL method or classifier implementation authorized. Next: user's follow-up.


- 2026-11-03: User requested reconstruction-feasibility assessment for SIoV-IDS
  EX-LSTM after finding no author source. Rechecked original equations and
  implementation/table details; ranked core structural/objective gaps versus
  routine defaults. Appended the feasibility follow-up to the existing classifier
  review and saved three conditional algebra probes. Runnable declared variants
  are feasible; exact original-method reproduction remains unverified. No
  classifier/FL code, notebooks, training, assumption selection or author contact.
  Next: user's methodological decision or additional author evidence.


- 2026-11-04: User authorized implementing EX-LSTM with FedCD first, then
  explicitly selected backbone-only without VAE. Added reusable EXLSTM source,
  embedded it in FedCD.ipynb, added two-level distillation taps/CLI/runner/export
  and documented all reconstruction decisions. Retained existing FedCD math
  with explicit paper-fidelity boundaries. Restored canonical shared workflow,
  preprocessing/metrics/resolver/final-only artifacts, preserving the separate
  FedCD proxy-map extension. Three sequential root reviews passed17main and
  7workflow records, including actual two-round/all-split CPU CLI runs on both
  schemas/K values and reload/export. K100=10active/90empty fixture. No other
  notebook/source paper changes, GPU/full-data benchmark or next method switch.
  Report: reports/audits/FedCD_EXLSTM_implementation.md. Next: selected Kaggle
  runs and actual final-round artifact inspection.

- 2026-11-05: User restored FedCD.ipynb and requested an additive EXLSTM
  integration with manual experiment selection. Added the classifier and
  its CLI, runner, exporter and audit entries to the user-restored base.
  All 20 runner groups are active. Five cells compiled and all 12 EXLSTM
  synthetic one-round CPU runs, checkpoint reloads and both exports passed.
  Evidence: scratch/fedcd_exlstm_integration/additive_integration/validation.json.
  Next: user selects and runs EXLSTM in Kaggle. GPU benchmark pending.

- 2026-11-05: Rechecked FedCD + EXLSTM against the SIoV-IDS paper and the
  user-restored notebook. The equations and Table 2 conflict on activation,
  and the sequence and attention details require the documented reconstruction
  choices. Independent NumPy parity and finite-gradient checks passed for both
  schemas. All eight paired synthetic legacy runs produced identical model and
  GMM tensors and final metrics apart from duration. Legacy Excel output matched
  apart from duration and omits LightweightBERT in both versions. Notebook and
  model source were unchanged. Evidence:
  scratch/fedcd_exlstm_integration/additive_integration/recheck/results.json.
  Real-data Kaggle/GPU verification remains pending. No method switch.

- 2026-11-05: User authorized a cross-notebook LightweightBERT export audit.
  Identified ten current benchmark notebooks with active BERT runner entries.
  Ran their embedded JSON serialization and Excel exporters with synthetic
  metrics for both datasets, both fleets and three splits. FedCD and CAFedCL
  discovered the JSON and omitted BERT from summary, trajectory and confusion
  sheets. FedLSA, FedMRL, FedNH, FedPLVM, FedSA, FedTGP, MP-FedCL and TFL-CNN
  included BERT in all three sections. No notebook or benchmark artifact was
  changed. Export fixes and historical Kaggle artifact checks remain open.

- 2026-11-05: Fixed the FedCD Excel omission by adding LightweightBERT to the
  three workbook model lists in federated_train_src/Src/FedCD.ipynb. All other
  notebook bytes matched the prior revision after reversing those insertions.
  Five-cell IPython-aware compilation and both fixture resolvers passed.
  Reopened Excel exports and matched final macro-F1, trajectories, and confusion
  matrices against 20 saved synthetic-run records and 60 generated configuration
  records across both datasets. Recorded Excel coverage as a standing acceptance
  check. Next: use the corrected exporter on existing FedCD JSON or new results.
  Full Kaggle benchmark verification remains pending. No method switch.

- 2026-11-05: User explicitly selected CAFedCL and requested EXLSTM and Excel
  output. Added the shared EXLSTM reconstruction to the CAFedCL simulator,
  CLI, runner and checkpoint samples. Added EXLSTM and LightweightBERT to all
  workbook sections. Simulator source matches its prior version after removing
  the classifier additions. Passed IPython-aware five-cell compilation, nested
  Kaggle path fixtures, 60 synthetic CPU configurations at two rounds each,
  strict EXLSTM checkpoint reloads, and both Excel workbooks against JSON.
  CAFedCL.ipynb SHA-256: 687eb1d7006e4c2168b5526c99ed8cbb84c60ff44c980ee31549978965e90086.
  Next: select the desired trial rows and run in Kaggle. GPU benchmark pending.

- 2026-11-05: Expanded CAFedCL's Excel summary and trajectory with micro
  precision, recall, F1 and MCC. Appended columns to preserve the established
  worksheet positions. Older single-label JSON can use saved accuracy for
  micro metrics. Verified final and trajectory values from 60 two-round
  synthetic CPU configurations, plus explicit and missing-metric fixtures.
  Cross-checked averaging and MCC with scikit-learn on imbalanced and
  zero-support examples. The simulator, runner and checkpoint audit retain
  their prior source. Next: re-export existing results or run the selected
  Kaggle groups. No method switch.

- 2026-11-05: User asked about FedCD after the CAFedCL report expansion.
  Applied the same Excel-only change to FedCD.ipynb. Verified identical summary
  and trajectory headers across the two notebooks, both dataset workbooks,
  metric values from 20 saved synthetic-run entries and 60 fixture entries,
  five-cell compilation and both fixture resolvers. Next: re-export available
  FedCD JSON in Kaggle. Full GPU benchmark verification remains pending.

- 2026-11-05: Read-only cross-check of FedCD and CAFedCL Excel output against
  FedLSA, FedMRL, FedNH, FedPLVM, FedSA, FedTGP, MP-FedCL and TFL-CNN. Generated
  and reopened 20 fixture workbooks. FedCD and CAFedCL matched cell values on
  identical data, including the EXLSTM rows. All eight references matched the
  shared metric data for the four common backbones and used different header
  labels. FedCD and CAFedCL add micro scores and MCC. FedCD saves distillation
  loss in JSON. Native FedLSA and FedSA records omit the raw confusion matrix
  while their own exporters still show per-class scores. Importing those records
  into FedCD or CAFedCL skips the per-class section. Both cross-importers also
  expect the native FedCD/CAFedCL F1, FPR and FNR key spelling. Notebook hashes
  matched before and after. Real Kaggle artifacts were outside the audit scope.

- 2026-11-05: Read the two dataset workbooks under federated_train_src/Report
  supplied by the user as reporting-format references. Both use an Overall
  final-round summary, method trajectory sheets, and a Confusion Matrix sheet.
  The examples show macro and weighted metrics. Dedicated micro and MCC columns
  are extensions in current FedCD/CAFedCL output. The two examples vary in
  header labels and trajectory timing coverage. Observed 17 FedPLVM matrix
  blocks in the CIC workbook with a numeric first class header. Recorded the
  reference layout without changing either workbook or any exporter.

- 2026-11-05: Reconfirmed that the current FedCD and CAFedCL workbooks follow
  the supplied three-part layout with some different headers and extra metric
  columns. Verified both exporters independently on saved synthetic result
  JSON in a nested Kaggle-style input directory. To re-export in Kaggle, run
  cell 2 and then the standalone export_reports.py command. Cell 4 launches
  training. Completed benchmark JSON is required for export-only recovery.

- 2026-11-05: Kaggle readiness check for the current FedCD and CAFedCL notebooks.
  All five cells compiled for each notebook. Tested the Kaggle resolver against
  the local Data_Clients mirror and verified in-range client and proxy indices
  for both datasets, both fleet sizes and all splits. Both runners retain 20
  active groups. Live Kaggle GPU execution remains pending.

- 2026-11-08: User reported FedCD and CAFedCL runs finished and explicitly
  selected FedLSA next. Refreshed the shared EXLSTM source and frozen
  configuration, including the documented paper reconstruction choices.
  Updated the handoff and reported statuses. No method implementation changed
  and no experiment artifacts were inspected. Next: FedLSA integration after
  the configuration confirmation.

- 2026-11-08: Compared the selected FedLSA model interface with the shared
  EXLSTM backbone. Confirmed identity projection, L2-normalized embeddings,
  classify(h), local classification plus semantic-anchor alignment, and
  server anchor optimization in the current notebook. Documented the required
  wrapper adaptation. No implementation or experiment was performed.

- 2026-11-08: User authorized FedLSA + EXLSTM integration. Updated only
  FedLSA.ipynb plus its implementation report, validation evidence and handoff.
  Reused the shared recurrent/attention backbone and added the normalized
  FedLSA interface, factory/CLI registration, EXLSTM-only runner and canonical
  checkpoint audit. Added complete Excel metric coverage and raw confusion
  matrices. Passed 12 standalone T2 CPU configurations, all-four-classifier
  forward regression checks, actual local/anchor updates, checkpoint reload
  predictions, path/runner/compilation checks and 60 Excel fixture records.
  Existing FL training and preprocessing source is retained and its fidelity
  qualifications are documented. No real Kaggle/GPU benchmark was executed.
  Next: user runs the selected EXLSTM suite and reviews final-round artifacts.

- 2026-11-08: User requested FedCD/CAFedCL-style grouped experiment entries
  in FedLSA cell 4. Put all five classifiers in each dataset/fleet group with
  only EXLSTM active. Only that cell changed. IPython compilation and runner
  dispatch passed for four active entries and twenty manually enabled entries.
  Paired the pre-integration and current code for four original classifiers,
  both schemas, three splits, K=10 and two rounds. All 48 checkpoint pairs had
  identical model tensors, anchors and original metrics apart from duration.
  Evidence: scratch/fedlsa_exlstm_integration/runner_recheck/results.json.
  Actual Kaggle rerun scores remain dependent on data, seed and environment.

- 2026-11-08: User reported FedLSA complete and selected MP-FedCL for EXLSTM
  integration. Added the shared classifier, factory/CLI entries, grouped
  EXLSTM-only runner and canonical checkpoint audit. Added EXLSTM and the
  agreed extra metrics to all workbook sections. Passed source preservation,
  gradient/inference checks, 12 standalone T2 CPU cases, wildcard/nested
  input paths, strict checkpoint/pool reloads, 48 identical legacy checkpoint
  pairs and 60 Excel records across both datasets. Evidence and inherited
  qualifications are in the implementation report. No GPU benchmark was run.
  Next: selected Kaggle execution and final-round artifact review.

- 2026-11-08: User explicitly switched to FedSA for EXLSTM integration.
  Updated only FedSA.ipynb plus its report, supporting evidence and handoff.
  Reused the frozen raw128 recurrent-attention backbone and existing FedSA
  losses, prototype communication and EMA. Added factory/CLI registration,
  grouped EXLSTM-only runner, canonical fifth-cell audit, named client-0
  checkpoint weights, full Excel metrics and fractional confusion matrices.
  Fifty-four checks passed, including twelve actual T2 CPU EXLSTM cases,
  48 identical legacy anchor/metric checkpoint pairs, 240 identical final
  private models, source-preservation checks and 60 Excel records across
  both datasets. Paper/reconstruction qualifications and representative-only
  checkpoint scope are documented. Real CSV paths resolve locally; no real
  dataset benchmark or Kaggle/GPU execution was performed. Next: user runs
  selected EXLSTM groups and reviews final artifacts. No further method
  switch is inferred.

- 2026-11-08: User explicitly switched from FedSA to FedPLVM for EXLSTM
  integration. Updated only FedPLVM.ipynb plus its report, evidence and handoff.
  Reused the frozen raw128 recurrent-attention backbone, added inline model/
  CLI registration, grouped EXLSTM-only runner, full Excel metric columns and
  canonical checkpoint audit. Original simulator calculations remain intact.
  Sixty-seven checks passed, including twelve actual T2 CPU EXLSTM cases,
  48 identical legacy checkpoint pairs and 48 identical aggregation/prototype
  snapshots, exact reloaded evaluations, canonical summary parity and 60 Excel
  records. Independent read-only review found no new defect. Inherited paper/
  implementation and local resolver qualifications are recorded in the report;
  their presence does not authorize a silent redesign. No real dataset or
  Kaggle/GPU benchmark was run. Next: user runs selected EXLSTM groups and
  reviews final-round artifacts. No further method switch is inferred.

- 2026-11-09: User deferred EXLSTM work/runs on FedSA/FedTGP/FedMRL and
  selected FedNH before TFL. Integrated the shared EXLSTM extractor through
  FedNH's existing normalized frozen-prototype wrapper. Added factory/CLI,
  grouped EXLSTM-only runner, full Excel metric coverage and checkpoint paths.
  Original FedNH executable calculations and four classifiers are preserved.
  Sixty checks passed, including 12 actual T2 EXLSTM CPU configurations with
  all 100 clients eligible at K=100, strict checkpoint/evaluation reproduction,
  head-freezing/aggregation oracles, 48 identical legacy checkpoint pairs and
  60 Excel records. Source/author hashes and independent review are retained.
  Only FedNH.ipynb, its report, evidence and this handoff changed. No live
  Kaggle/GPU or real-data benchmark ran. Existing FedSA integration remains;
  TFL was not inspected or changed. Next: selected FedNH Kaggle runs and
  final-round artifact review, then the user's next-method instruction.

- 2026-11-09: User explicitly selected TFL for EXLSTM integration. Updated
  only TFL-CNN.ipynb, its report/evidence and this handoff. Reused the shared
  trainable recurrent-attention classifier, generic two-tier aggregation,
  frozen reconstruction/context payloads and canonical workflow. Added EX
  registration/metadata, grouped EX-only runner and full Excel metric coverage.
  Sixty-two checks passed, including twelve T2 EXLSTM CPU configurations with
  all 100 clients eligible at K=100, strict reload/evaluation reproduction,
  48 identical legacy checkpoint pairs, 72 byte-identical method sidecars,
  independent signed-aggregation checks and 60 Excel records. No live GPU
  or real-data benchmark ran. Existing reconstruction qualifications remain
  documented. Next: user executes selected Kaggle groups and reviews final
  artifacts. No further method switch is inferred.

- 2026-11-09: User renamed the notebook to TFL.ipynb and requested TFL labels.
  Replaced the 17 TFL-CNN source-label occurrences with TFL and normalized
  legacy result method tags in the exporter. Internal script/result names,
  frozen context bytes/hashes and numerical algorithm remain unchanged.
  Five-cell compilation and both Excel exports passed with 60 mixed legacy/
  current fixture records. Updated active handoff and implementation report.
  Evidence: scratch/tfl_label_rename/validation.json. No training was run.

- 2026-11-10: User selected FedTGP+EXLSTM and authorized investigation of a
  CIC-specific local learning rate after native raw-CAN probes produced
  nonfinite prototypes at 0.01. Added shared classifier/factory/CLI, grouped
  EX-only runner, full Excel metrics and fractional matrices, keeping FedTGP
  formulas and prior classifiers unchanged. Rejected 1e-9 after a T10 failure;
  selected 1e-10 for EX+CIC after all six fleet/split T10 fixtures passed.
  EXTrust and all earlier classifiers retain 0.01; server lr stays 0.01. Fifty-seven
  checks passed, including native bundle reload/evaluation,48 legacy server
  checkpoint pairs, 480 private payload hash pairs and 60 Excel records. Source
  hashes and independent review are retained. Only FedTGP.ipynb, its report,
  evidence and this handoff changed. No real dataset or Kaggle/GPU benchmark
  ran; finiteness on full real data remains unverified. Next: selected Kaggle
  suite and final-round artifact review; no further method switch is inferred.

- 2026-11-10: User explicitly selected FedMRL+EXLSTM after FedTGP, superseding
  its earlier deferral. Added the shared classifier, factory/CLI registration,
  grouped EX-only runner, canonical audit paths and complete Excel coverage.
  Original simulator calculations and four earlier classifiers are unchanged.
  Local checks cover twelve native T2 EXLSTM configurations with all 100 clients
  eligible at K=100, exact final personalized reload/evaluation, 48 identical
  legacy server checkpoint pairs and 1,440 private branch state-digest pairs.
  Both reopened workbooks match 60 fixture records and preserve fractional
  matrices and every agreed metric. Independent source review and two-client
  T10 numerical probes passed without optimizer changes. Updated only
  FedMRL.ipynb, its report/evidence and this handoff. No real-data or Kaggle/GPU
  benchmark was run. Next: user selects/runs Kaggle experiments and reviews
  final-round artifacts; no further method switch is inferred.

- 2026-11-10: User selected the Khan et al. DAGSNet paper as the next classifier
  reference and requested understanding/source-code availability only. Reviewed
  the classifier equations, rendered Figure 3/Table 1 and related pipeline
  descriptions; checked publisher availability statements and targeted indexed
  code searches. Recorded four-branch feature fusion, training settings and
  unresolved architecture/input/optimizer details in the classifier review.
  No author implementation was located; data-on-request is not code availability.
  Changed only the review/evidence and this handoff. No notebook, classifier
  source or FL implementation changed. No experiments ran. Next: user's
  reconstruction/scope decision; no integration or FL-method switch is inferred.

- 2026-11-11: Assessed DAGSNet integration feasibility against the shared
  numeric-window/latent128 classifier contract. Documented input-size issues,
  unresolved architecture fidelity, logits/head requirements and conditional
  CMSO/pruning aggregation concerns. Checked official AlexNet and cross-entropy
  documentation; runtime remains unmeasured. Updated only the classifier review
  and this handoff. No method implementation, notebook or experiment changed.
  Next: explicit reconstruction decisions and selection of one FL method.

- 2026-11-11: User authorized DAGSNet with FedCD while preserving the previous
  five classifiers. Selected standard named feature branches/input adapter and
  then explicitly approved DAGS-only batch64 after an analytical memory review;
  all previous model commands retain512. Added the pure-Torch four-branch
  reconstruction, frozen configuration, two-vector FedCD interface, guarded
  CPU teacher storage, new-class metadata/cache checks, grouped runner and
  complete six-model Excel coverage. Source/metadata preservation, independent
  reviews and44local checks passed. Twelve native T2 DAGS cases cover both
  fleets/schemas and all three split names;60legacy model/GMM checkpoint pairs
  and metrics match exactly except elapsed time. Both reopened workbooks match
  seventy-two fixture records;30old K100records are reporting fixtures only.
  Two additional fresh CLI cases verify the approved64setting. Evidence:
  scratch/fedcd_dagsnet_integration/validation.json and batch64_validation.json.
  Report: reports/audits/FedCD_DAGSNet_implementation.md. Changed only FedCD,
  its new reusable classifier/configuration, reports/evidence and this handoff.
  No real-data/Kaggle/GPU benchmark ran; actual batch64 capacity remains
  unmeasured. Next: user's selected Kaggle runs and final-round artifact review;
  no further FL-method switch is inferred.

- 2026-11-11: User replaced the standard-variant preference with faithful
  paper operations plus resource-efficient assumptions for missing details.
  Revised only DAGSNet within FedCD: compact four-family branches, native input,
  attention/BN/dropout, magnitude pruning and INT8 weight-grid training/packed
  export. Recorded assumptions and FP32-compute limits.44distinct checks passed,
  including12nativeT2cases,60identical previous-classifier checkpoint pairs,
  packed prediction parity and complete Excel coverage. Batch64CPU gradients
  are finite. Kept v1 source/config and results separate; prior DAGSNet JSON
  remains reportable under a version label. Updated the classifier, FedCD,
  configuration, report/evidence and this handoff. No real-data/GPU experiment
  ran; no runtime improvement is asserted. Next: selected compact-v2 Kaggle
  runs and final artifact review; no next-method authorization is inferred.

- 2026-11-11: Reported runtime prompted a DAGS-only cache of unchanged effective
  weights; completed exact output/gradient/state/reload comparisons and native
  FedCD checkpoint equivalence on both schemas. Other classifier and method
  source stayed byte-identical. Evidence: scratch/fedcd_dagsnet_cache/validation.json.
  User then clarified that slow runtime is acceptable and correctness is the
  priority. Recorded the finished cache change; stopped further performance work.
  Existing Kaggle sessions are unaffected by local edits. No GPU timing claim.

- 2026-11-11: User reports FedCD finished and explicitly selected CAFedCL with
  the identical DAGSNet while preserving every previous classifier. Embedded
  the current compact-v2 classifier/configuration verbatim, including its
  compression cache, and added only guarded factory/CLI/artifact registration,
  the grouped DAGS-only runner, simple audit paths and Excel model lists.
  Forty-two main checks and two full-batch64 identity cases passed. Twelve
  native T2 CPU DAGS cases cover both datasets/fleets and all split names;
  sixty previous-classifier checkpoint/prototype pairs and metrics match
  exactly except elapsed time. Reopened Excel workbooks cover72fixture records
  with all agreed metrics, trajectories and diagnostics. FedCD, reusable DAGSNet,
  existing reports and all prior classifier training paths remain unchanged.
  Evidence: scratch/cafedcl_dagsnet_integration/validation.json and
  classifier_identity.json. Report: reports/audits/CAFedCL_DAGSNet_implementation.md.
  No real-data or Kaggle/GPU benchmark ran here. Next: user runs the revised
  notebook and reviews final-round artifacts; no further method is selected.

- 2026-11-14: User selected FedLSA+DAGSNet after the Kaggle GPU reset, requiring
  correct classifier/method integration without affecting earlier classifiers.
  Added the unchanged compact-v2 classifier with FedLSA identity/L2-normalized
  feature and classify(anchor) interface, additive registration/metadata/packed
  export, DAGS-only cache validation, grouped runner and complete Excel coverage.
  Original executable FedLSA calculations and five classifier paths are retained.
  Forty-two main checks plus two full-batch64 method/classifier oracle cases and
  five cache probes pass. Twelve native T2 CPU DAGS configurations, sixty exact
  legacy checkpoint/anchor pairs, and72fixture Excel records were checked.
  Paper pages3-5 were rendered and reviewed; inherited classification-loss,
  separation-temperature and Trust ID-scaling differences remain documented.
  Changed only FedLSA.ipynb, its new audit/evidence and this handoff. No real-data
  or Kaggle/GPU benchmark ran. Next: user runs the revised notebook and reviews
  final-round artifacts. No next-method integration is authorized.

- 2026-11-14: User selected DAGSNet with MP-FedCL after FedLSA. Added the exact
  shared compact-v2 backbone and additive registration/configuration/packed
  export, grouped DAGS-only runner, simple audit paths and Excel coverage.
  All previous classifier and MP-FedCL executable calculations remain unchanged.
  Forty-one main checks plus two full-batch64 schema cases and an independent
  prototype-padding oracle passed. Twelve native T2 CPU cases verify K100
  participation, three-centroid slots, model/pool reload and packed inference;
  sixty legacy checkpoint/model/pool pairs match exactly except elapsed time.
  Reopened Excel reports match72fixture records including labeled raw matrices
  and full metrics. A report-test schema mismatch was corrected and rechecked
  from saved JSON without rerunning training. Source pages7-9 were rendered
  and reviewed; inherited focal-loss, notation and evaluation qualifications
  remain documented. Evidence: scratch/mpfedcl_dagsnet_integration/validation.json
  and classifier_checks.json. Report: reports/audits/MP-FedCL_DAGSNet_implementation.md.
  No real-data or Kaggle/GPU benchmark ran. Next: selected Kaggle runs and
  final-round artifact review. No further method was selected.

- 2026-11-15: User selected DAGSNet with FedPLVM after MP-FedCL. Added the exact
  shared compact-v2 classifier and additive registration/configuration/packed
  export, grouped DAGS-only runner, simple audit paths and Excel coverage.
  All earlier classifier and FedPLVM executable calculations are preserved.
  Forty-one main checks and two full-batch64 schema cases pass. Twelve native
  T2 CPU cases verify K100 participation, finite clustered/mean prototypes and
  exact checkpoint/packed inference. Sixty legacy checkpoint pairs and sixty
  prototype snapshots match except timing. Loss values/gradients match the local
  author snapshot on positive-domain fixtures. Both reopened workbooks match
  seventy-two reporting records, including all six classifiers and labeled raw
  matrices. Source pages5-6/14 were rendered and reviewed; inherited recipe and
  resolver qualifications remain explicit. Worker limits affected test copies
  only. Evidence: scratch/fedplvm_dagsnet_integration/validation.json and
  classifier_checks.json. Report: reports/audits/FedPLVM_DAGSNet_implementation.md.
  No real-data or Kaggle/GPU benchmark ran. Next: selected Kaggle runs and
  final-round artifact review. No further method has been selected.

- 2026-11-15: User explicitly selected DAGSNet with FedNH after the Excel
  confirmation. Embedded the identical compact-v2 classifier and used the
  existing normalized frozen-prototype wrapper. Original method calculations,
  SGD settings, shared pipeline and all five previous classifier definitions
  are unchanged. Four active DAGS groups cover both datasets/fleets/all splits
  at batch64; earlier twenty entries remain comments at512. Thirty-six checks
  pass, including two full-batch64 identity cases, twelve native T2 CPU cases
  with100 nonempty clients at K100, exact FP32/packed checkpoint evaluation,
  sixty identical legacy checkpoint pairs except timing and complete Excel
  values/labels/diagnostics for72fixture records. Thirty old-model K100records
  are reporting fixtures only. Nested versioned DAGS report discovery and
  historical micro-score fallback also pass without repeating training. Both
  real local CSV pairs and partition directories resolve without using them
  for training. Reviewed rendered FedNH pages4-5 and the pinned author code;
  inherited orthogonal/normalized-mean qualifications remain explicit.
  Evidence: scratch/fednh_dagsnet_integration/validation.json and
  classifier_checks.json. Report: reports/audits/FedNH_DAGSNet_implementation.md.
  Changed only FedNH.ipynb, its audit/evidence and this handoff. No real-data or
  Kaggle/GPU benchmark ran. Next: user's selected Kaggle suite and final-round
  artifact review. Await explicit instruction before another method.

- 2026-11-15: User selected DAGSNet with TFL after FedNH. Added the exact
  shared compact-v2 classifier with its trainable head, factory/CLI selection,
  DAGS-only metadata and packed export, grouped runner and complete Excel
  coverage. Preserved all previous classifier and TFL executable calculations,
  frozen D01-D12 specification and context bytes/hashes. Thirty-seven checks
  pass: full-batch64 identity on both schemas, independent signed parameter
  and positive/integer-buffer oracle, twelve native T2 CPU cases with100
  eligible clients/five RSUs at K100, exact checkpoint/packed evaluation,
  sixty unchanged legacy checkpoint pairs except timing and90byte-identical
  sidecars. Both reopened workbooks cover72fixture records with complete metrics
  and labeled raw matrices; thirty old-model K100records are reporting fixtures
  only. A test-helper return-type error was corrected before the passing suite;
  the production source did not change. Source pages4-6 were rendered/reviewed;
  missing cloud-rule and other inherited reconstruction assumptions remain
  explicit. Evidence: scratch/tfl_dagsnet_integration/validation.json and
  classifier_checks.json. Report: reports/audits/TFL_DAGSNet_implementation.md.
  Changed only TFL.ipynb, its audit/evidence and this handoff. No real-data or
  Kaggle/GPU benchmark ran. Next: user's selected Kaggle suite and final-round
  artifact review; await explicit selection before another FL method.

- 2026-11-15: User explicitly selected DAGSNet with FedSA after TFL. Embedded
  the identical compact-v2 classifier and calibrated trainable head, registered
  factory/CLI/reporting, added guarded configuration/cache/final packed-fleet
  artifacts and four DAGS-only runner groups at64. Twenty prior entries remain
  comments at512. Original loss/client/server and five earlier classifier
  definitions retain their source. Thirty-eight checks pass, including full
  batch64 shared loss/gradient/two-Adam-update identity, independent EMA and
  fractional-fleet-matrix oracles, twelve native T2 CPU cases with100active
  clients at K100, representative reload and exact final packed-fleet inference.
  Sixty legacy checkpoint comparisons and600private-client/round digests verify
  unchanged states, anchors, matrices, scores and losses. A pre-existing Support
  count truncation was found and fixed: round integer class totals rather than
  flooring float32 mean-matrix sums. The Excel exporter also recovers Support
  from saved FedSA matrices without changing cells/scores or retraining; missing
  matrices cannot be recreated. Full affected tests were rerun; only timing
  and corrected Support metadata differ. Both reopened workbooks cover72fixture
  records with full metrics and labeled fractional matrices; thirty old-model
  K100records are reporting fixtures only. Historical export recovery uses
  derived fixtures and recorded pre-fix observations, not actual Kaggle outputs.
  DAGS cache guards reject incomplete/mismatched histories, matrices and support;
  legacy cache behavior remains. Rendered FedSA pages3-5 were reviewed and all
  inherited methodology qualifications remain explicit. Evidence:
  scratch/fedsa_dagsnet_integration/validation.json, classifier_checks.json and
  support_recovery_checks.json. Report:
  reports/audits/FedSA_DAGSNet_implementation.md. Changed only FedSA.ipynb,
  its audit/evidence and this handoff. Temporary validation weights are removed.
  No real-data or Kaggle/GPU benchmark ran. Next: user's selected DAGS suite and
  final-round artifact review; await explicit instruction before another method.

- 2026-11-16: User explicitly selected DAGSNet with FedMRL to finish the planned
  experiment set. Embedded the identical shared compact-v2 classifier as private
  F and registered factory/CLI/reporting, guarded metadata/versioned outputs and
  final packed inference bundles. Four active groups cover both datasets/fleets
  and all three splits at64; twenty earlier entries remain comments at512.
  Auxiliary G, private projector, dual CE, SGD, separate clipping, G-only
  aggregation, mix-large inference and all five earlier classifiers preserve
  their executable source. Thirty-four main checks pass: full-batch64 shared
  classifier and independent loss/gradient/two-update identity on both schemas,
  aggregation and mean-client-metric oracles, twelve native T2 CPU DAGS cases
  with100 active clients at K100 and exact FP32/packed fleet reload. Sixty
  legacy server checkpoint pairs and1800 private G/F/P client/round digests
  match except timing. Both reopened Excel reports cover72fixture records with
  full final/trajectory metrics, class diagnostics and labeled fractional mean
  matrices; thirty old K100records are reporting fixtures only. The unchanged
  simple fifth-cell body also passes explicitly labeled audit-only fixtures.
  Both real local CSV pairs and partition directories resolve without training.
  FedMRL paper pages4-5,14,17 and selected clean author-repository source were
  reviewed; inherited method/classifier qualifications remain explicit. Evidence:
  scratch/fedmrl_dagsnet_integration/validation.json and classifier_checks.json.
  Report: reports/audits/FedMRL_DAGSNet_implementation.md. Changed only
  FedMRL.ipynb, its supporting audit/evidence and this handoff. Temporary weights
  are removed; only two small fixture workbooks remain. No real-data or
  Kaggle/GPU benchmark ran. Next: user's Kaggle run and final-round artifact
  review; no other method is authorized by this task.

- 2026-11-20: User selected FedSA+DAGSNet seed42 for workstation execution.
  Prepared a separate portable package, four unchanged processed CSVs,12existing
  partition maps,12scenario launchers, Slurm wrapper, private configuration
  template, environment pins, per-run Excel exporter, verified laptop backup/
  explicit cleanup helper and strict12-case consolidator. Kaggle notebooks and
  original method/classifier/evaluation definitions are unchanged.21grouped
  checks pass plus real read-only input audits. Native execution evidence is
  synthetic T2 CPU only; final-round consolidation histories are reporting-only
  fixtures. Transfer and scheduler checks use local mocks; no school access,
  credentials, actual jobs or GPU benchmarks were used. Documentation and
  source/manifest hashes distinguish local readiness from remote validation.
  Scope is only FedSA seed42; the user runs the private CUDA pilot and suite.

- 2026-11-20: User reiterated local testing before any Slurm submission. Ran
  the actual delivered ZIP locally, not just syntax checks: four one-round CPU
  fixture cases covering both datasets and K10/K100 at seed42. All passed
  training/output export, Excel reopening and exact full packed-fleet metric
  reproduction. The initial test-only Excel equality assertion was too strict
  for serialization and was corrected to a numeric tolerance; production code
  stayed unchanged. Evidence: scratch/fedsa_workstation/latest_local_acceptance.json.
  No SSH, scheduler or GPU execution occurred. Keep subsequent HPC preflight
  within the intended experiment rather than proposing repeated queue probes.

- 2026-12-18: Tier-16 Trust-IoV grid package (research harness, validation split only),
  built by `hpc/prepare_trust_grid16.py` (templates `hpc/templates/trust_grid16/`) into
  `workstation/HCFedIoV_TrustGrid16`, ZIP in `workstation/releases/trust_grid16/`.
  180 runs, seed 42, K=100, 30 rounds, train stride 1: local batch {64, 32} x
  Consensus_Discrepancy {off, on} x (V4 calibrated with all 8 combinations of server
  momentum 1.0/0.9, FedRS 0.5, FedProx 0.01, plus plain FedNH) x 5 cells (MLP a0.01/0.1/0.5,
  GRU a0.1, mixed a0.1 with 256 windows per client). Pre-set selection rules:
  `scratch/hcfediov_v2/tier16_CRITERIA.md` (copied as grid/CRITERIA.md). The harness gained
  a `--device` flag (models stay on CPU and visit the GPU only inside compute helpers; CPU
  output verified identical to the previous harness) and `prox_mu` (FedProx). The workstation
  guide does not serve CPU-only jobs, so the job uses one normal 2g.35gb slice (8 CPUs, 32G,
  72h) with 4 worker processes; `check_gpu.py` stops the job without CUDA and records a
  CPU-GPU pilot difference. Laptop checks: CPU smoke of the package runner (6 runs covering
  every option) and fresh-extraction SHA256SUMS; no GPU execution has been validated locally.

- 2026-12-18 (later): Tiers 17-21 run locally (`scratch/hcfediov_v2`). User decided every Trust-IoV
  experiment uses the EPISODE partition from now on. Tier 21 (episode, MLP seed 42): FedGen-style shared
  class generators reached 0.749 / 0.711 / 0.679 (alpha 0.01 / 0.1 / 0.5; unverified, single seed,
  privacy caveat). Grid package `workstation/HCFedIoV_TrustGrid16E` built (episode) but not smoke-tested or
  zipped; tier-16 row-partition job 464059 cancelled by the user. Full state and next steps:
  `TRUST_IOV_HANDOFF_2026-12-18.md`.

- 2026-12-18 (workstation preparation approved): staged and released
  `workstation/releases/HCFedIoV_V4Gen_3seeds.zip` and its checksum using
  `hpc/prepare_hcfediov_v4_gen.py`. Four independent dataset/fleet campaigns,
  18 cases each. Each pairs V4 calibrated with and without the input-space
  generator at K=100, three alphas, and seeds 42/1042/2042. The homogeneous
  campaign uses StandardMLP; the mixed campaign uses all six benchmark backbones.
  Trust-IoV uses four labels, five behavior features, batch 64, train/test
  stride 1, and seed-42 length-3 episode maps. Trustor and Trustee are absent
  from model and generator inputs. Consensus_Discrepancy is disabled. CIC uses
  the existing V4 windows, maps and batch sizes. One full local epoch is retained.
  See the package CRITERIA.md for predeclared evaluation and privacy limitations.
  Verified eight two-round CPU cases on sampled official inputs, workbook and
  checkpoint presence, exact CIC mixed control parity with frozen V4, and
  checksums after a fresh extraction. CPU dry-run and Bash syntax checks passed.
  The normal partition requests one 2g.35gb slice, eight CPUs, 32 GiB RAM and
  72 hours per campaign. CUDA runtime and formal benchmark scores are unmeasured.
  The user controls upload and submission.

- Prepared the CIC-IoV2024-only Kaggle port of HC-FedIoV V4Gen in
  `federated_train_src/Src/HCFedIoV_V4Gen_CICIoV2024.ipynb`. See
  `federated_train_src/kaggle_v4gen/README.md` and its predeclared `CRITERIA.md`.
  The port retains the official split, canonical row maps, model definitions,
  training round, and paired control/generator setup. It covers 252 cases:
  six homogeneous backbones at K=10/100 and mixed fleets at K=100/500,
  crossed with three alphas, three seeds and both arms. A notebook session
  selects one case and can pause at a completed round without changing the
  ten-round benchmark horizon. The supplied notebook defaults to input audit.
  Local checks verified all nine row maps, all 36 matching frozen CIC
  configurations, two-round CPU smoke cases for both homogeneous arms and
  the mixed generator at K=100/500, exact resumed weights and fleet metrics
  for the homogeneous generator, and report parity. The collector was tested
  with a synthetic three-seed result fixture. No Kaggle upload, accelerator
  run, or formal result has been observed.

- 2026-12-19: Fixed `federated_train_src/kaggle_v4gen_trust/automate.py`. The segment
  commit cell expected COMPLETE at round 10 (CIC value), so every Trust-IoV final
  segment (round 30) would have failed. The check now uses the embedded
  `SEGMENT_FINAL_ROUND`. A running Trust-IoV controller must be restarted to load it.

- 2026-12-19: Prepared the FedCD baseline rerun on Trust-IoV with the episode partition:
  `federated_train_src/kaggle_fedcd_trust` (predeclared `CRITERIA.md`, `README.md`) and
  notebook `federated_train_src/Src/FedCD_TrustIoV_Episode.ipynb`. Scope is 108 cases:
  6 homogeneous backbones, K=10/100, alpha 0.01/0.1/0.5, seeds 42/1042/2042, 30 rounds.
  The protocol matches V4Gen Trust-IoV: five behavior features, batch 64, stride 1.
  K=100 maps were rebuilt byte-identical to the V4Gen release. K=10 maps are new, from
  the same builder. The FedCD proxy is a contiguous 5% block of each client's windows,
  so clients keep about 95% of their V4Gen windows. Server distillation keeps its
  frozen settings (15 steps, proxy batch 512, DAGSNet 64). The runner is the frozen
  FedCD script verbatim up to its orchestrator, plus `episode_core.py`.
  Laptop checks passed:
  - features and labels equal the V4Gen loader;
  - CPU pilots ran for all 6 backbones at both client counts;
  - resume parity for StandardMLP and LightweightBERT;
  - a mocked-Kaggle run executing the real notebook, with quota exhaustion and a
    handoff, matched uninterrupted 30-round runs.
  Kaggle GPU runtime and formal scores are unmeasured.

- Added the browser notebook `federated_train_src/Src/FedCD_TrustIoV_Episode_Browser.ipynb`
  and the upload archive `kaggle_upload/fedcd-trustiov-browser-inputs.zip`.
  It preserves five code cells, the experiment list in cell 4, and the exact
  FedCD episode runner. It runs 30 rounds for the user's selected three
  baseline backbones, both client counts, all alphas and all three seeds by
  default. Verified
  syntax, both input layouts, CPU smoke cases on the three seeds, and round-30
  workbook coverage and labeled matrices using 108 fixture cases. The user
  creates the dataset and submits the notebook through the Kaggle browser.
