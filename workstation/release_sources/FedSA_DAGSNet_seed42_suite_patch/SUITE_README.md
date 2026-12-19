# One-job FedSA/DAGSNet seed42 suite

This additive extension runs the existing twelve scenarios sequentially inside
one normal-partition Slurm allocation. It changes none of the original 55
manifested package files, input data, methods, classifiers, hyperparameters,
native per-case validation, checkpoint formats, or Kaggle notebooks.

Use the existing `private.env.sh` and already installed environment. No package
installation, GPU probe job, or direct SSH access is performed by this extension.

## Install and submit

Extract `FedSA_DAGSNet_seed42_suite_patch.zip` into the existing package root.
Then run `bash submit_suite.sh`. This command **submits one real production job**.
It checks the extension and original package hashes before submission and shares
the individual launcher's one-hour spacing, atomic submission lock, 10 GiB
minimum-free-space check and verified-backup guard. Account-wide limits still
apply, including submissions made through other projects using the same account.

The existing resource prefix is reused verbatim: normal, one GPU `2g.35gb` slice,
8 CPUs, 64 GiB requested RAM, and maximum 72 hours. Slurm controls visible GPUs.
The job runs all CIC cases first, followed by Trust cases, in scenarios.json order.
Each of the twelve cases starts the unchanged `run_case.py` in a fresh process,
with the original production settings. Output nesting is the only additional
argument: `--runs-root` points to the containing suite directory. CPU pilot mode
is never enabled. No concurrent training cases or automatic resubmissions run.

## Outputs, failure and backup

The submission prints both job ID and a unique suite ID. Outputs are under:

```
runs/SUITE_ID/
  submission.json
  status.json
  slurm.out
  slurm.err
  source/suite_seed42.py
  source/suite.sbatch
  runs/CASE_ID/
    case.log
    status.json
    results/...
    reports/...
  reports/CIC-IoV2024_Federated_Report.xlsx
  reports/Trust-IoV_Federated_Report.xlsx
  coverage_seed42.json
```

The consolidated reports refresh after every successfully validated case, using
the original Excel exporter. When all twelve finish, each dataset workbook has
six final configurations and their complete trajectories and labeled matrices.
Native per-case Excel, JSON, checkpoints and final inference fleets are retained.
Slurm output also contains the child progress lines; each child has its own log.

The coordinator stops on the first failure. Completed cases and their reports
remain. A 72-hour scheduler timeout can interrupt the active case; completed
case files survive, but this extension does not add automatic training resume.
`status.json` may remain RUNNING after a hard scheduler kill: consult sacct for
the final scheduler state. Never interpret that status alone as job completion.

Back up the **outer suite ID** after the scheduler job ends. The original
tools/manage.py seal/verify/clean and backup helper support the entire nested
directory, including Slurm logs, as a single execution. Backup still requires
the user's working laptop SSH authentication; the extension does not initiate
transfers to the laptop. Cleanup remains gated on a verified laptop receipt.
Retain remote files until the complete backup has passed verification.

The existing twelve-individual-backups consolidator is not needed for a suite:
use the two consolidated workbooks already included in the outer reports folder.

## Validation boundary

Local validation executed the actual coordinator with twelve sequential
synthetic child processes and canonical reporting fixtures, checked failure on
case three, one mocked submission, spacing/backup guards, original file hashes,
and nested seal/cleanup compatibility. This establishes orchestration and report
coverage, not an HPC/GPU benchmark. The unchanged per-case runner's earlier
native CPU training validation remains in the original package provenance.
