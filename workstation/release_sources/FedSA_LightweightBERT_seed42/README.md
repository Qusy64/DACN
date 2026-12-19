# FedSA + LightweightBERT, seed 42

Prepared for the user's own upload, operation and submission. Nothing in this
package automatically submits a job, installs packages, connects over SSH, or
deletes workstation data. Do not run backup_to_laptop.sh on the workstation;
that explicitly invoked helper is for the laptop's WSL session only.

## 1. Choose resources

This single job runs twelve configurations sequentially: CIC-IoV2024 and
Trust-IoV, K10 and K100, each at alpha0.5/0.1/0.01. Seed42 only; LightweightBERT
only. CIC uses T10 and train stride4; Trust uses T30 and train stride2. Both use
window16, test stride1, batch512, E1, lr0.001 and the original FedSA losses,
private persistent Adam models, prototype aggregation and fleet evaluation.

Prepared request: partition normal, account uit, one gpu:2g.35gb:1 MIG slice,
4 CPUs, 16G host RAM and maximum36h. These are planning estimates, not measured
HPC requirements. Normal follows the manual's starting recommendation. Host RAM
allows headroom for data/client overhead; private model/Adam tensors move to the
GPU in the unchanged training implementation. The user reports about15h on
Kaggle;36h allows margin but does not guarantee completion. VRAM and actual
resource use must be checked from this intended job's logs/accounting afterward.
No architecture, batch, precision, loss or evaluation-frequency tuning is added.

## 2. Prepare code, data and environment

Keep the extracted package at:
`/datastore/quyennh/VanQuy/FedSA_LightweightBERT_seed42`.

The four CSVs and twelve canonical partition maps are included under data/.
Their original content is unchanged. src/fedsa.py contains only the selected
LightweightBERT and FedSA implementation; src/export_reports.py is the exact
canonical exporter. Other classifiers and their unreachable branches are omitted.
No original notebook is modified or required on the workstation.

private.env.sh is already configured with the user-supplied non-secret account
uit and interpreter `/datastore/quyennh/VanQuy/venv/bin/python`. It contains no
password, SSH key or VPN configuration. It is intentionally excluded from the
immutable file manifest so local configuration can be changed without breaking
the scientific source/data checksum checks. All other shipped files are hashed.

The existing environment is reused. Its reported PyTorch2.12.1+cu126 build and
the full requirement pins match this package. Requirements are included for
provenance; there is no automatic installer and no second venv is created.
Python>=3.12 is required. The manual does not state where provisioning must be
performed; no new provisioning action is required for the reported environment.

These preparation checks are read-only and do not submit a job:

```bash
source private.env.sh
"$DACN_PYTHON" tools/manage.py verify-package --root .
"$DACN_PYTHON" check_environment.py
```

Do not edit a manifested script in place. Rebuild the package with corresponding
validation and updated checksums if source changes are needed.

## 3. Submit the intended job (REAL SUBMISSION)

Only after reviewing Step1 and Step2, and when the user chooses to submit, the
submission entry point is `bash submit.sh`. It creates exactly one Slurm job
with the scope/resources above. This documentation is not a request to run it.
The user is responsible for account-wide limits, including the one-hour spacing
between submissions and concurrency limits when the same account is used by
other projects. The launcher also checks a shared FedSA submission record and
the earlier DAGS package's last-submission record when present. That guard
cannot know all submissions by other users/projects. Existing suite outputs
must have verified backup receipts before another run in this package starts.

No separate pilot/resource-probe job is required. GPU availability, a small CUDA
operation and actual pinned imports are checked within the intended allocation
before training. Unavailable CUDA fails explicitly; there is no CPU fallback.

## 4. Monitor

Use `squeue -u $USER` or `scontrol show job JOB_ID`. Pending is not training.
The submission prints a unique suite ID and output directory. Slurm .out/.err
files are at runs/SUITE_ID/slurm.out and slurm.err. Each case also has case.log
under runs/SUITE_ID/runs/CASE_ID/. Nothing is submitted by monitoring commands.

## 5. Read results and back up

Every completed case contains native JSON, all round checkpoints and a per-case
Excel report. Two consolidated workbooks under runs/SUITE_ID/reports/ refresh
after every completed case. A complete suite gives six final configurations in
each dataset's workbook, full trajectories, micro/macro/weighted precision,
recall and F1, accuracy, MCC, and labeled confusion matrices/per-class metrics.
FedSA matrices are mean client count matrices and can contain fractions.

The suite stops on the first failure. Completed artifacts survive a later
failure. At timeout/hard kill the suite may still say RUNNING: inspect sacct and
the .err file. No automatic training resume or automatic resubmission is added.

IMPORTANT CHECKPOINT SCOPE: original FedSA round files contain client0, anchors
and fleet metrics. They are not complete private-fleet inference/training-resume
bundles. This package preserves that original behavior and makes no full-fleet
reload claim. Evaluate reports strictly at the final configured round.

After the job ends, on the laptop in WSL, backup_to_laptop.sh SUITE_ID uses the
user's existing SSH authentication, seals the outer suite after sacct confirms
termination, downloads all nested artifacts, verifies file coverage/size/SHA256,
and uploads a verification receipt. It never removes remote files. Backups go
to `C:/Users/vanqu/Hoc_tap/DACN/HPC_Backups/FedSA_LightweightBERT_seed42`.
WSL Python>=3.9 is required for the standard-library verifier. Failed transfers
retain both remote files and the partial local copy. Cleanup is separate and
requires the exact verified receipt; it is never performed automatically.

## Scientific and validation boundaries

The reduced four-layer BERT dimensions follow the existing canonical benchmark.
The benchmark uses numeric16-frame inputs, a128-D projection and supervised
initialization. It does not recreate CAN BPE tokenization/MLM pretraining from
the entire Fed-CALiBER pipeline. See provenance/classifier_qualification.md.
Existing FedSA paper/code qualifications are retained in method_qualifications.md.

See provenance/validation.json for actual local checks and their limitations.
Local CPU fixtures do not establish real-data GPU success or full-suite runtime.
