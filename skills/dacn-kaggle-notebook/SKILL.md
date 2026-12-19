---
name: dacn-kaggle-notebook
description: Prepare, validate, launch with authorization, monitor, or resume a DACN federated-learning experiment on Kaggle. Use for DACN notebook preparation, Kaggle sources and metadata, run versions, or checkpoint continuation.
---

# DACN Kaggle notebook workflow

Work from the DACN root. Read `skills/DACN-PROTOCOL.md` and the exact method's
approved configuration, criteria, and source. Start at the step requested by the
user or identified in `skills/RUN-HANDOFF.md`. If the task is to assess downloaded
results, use `skills/dacn-run-audit/SKILL.md`.

## 1. Freeze the experiment

Identify the method, dataset, official splits, feature and target order, partition
maps, fleet, seeds, stopping round, evaluation scope, and expected artifacts.
Match the runner and data audit to the same attached dataset versions. Verify
Trust-IoV episode maps before running a current Trust-IoV case. Keep the
comparison protocol and its predeclared criteria attached to the run. Use the
selected method's approved notebook or prepare a separate Kaggle port when
requested. Preserve frozen originals and other methods' notebooks.

## 2. Prepare the notebook and validate locally

Preserve the five code cells and shared notebook behavior described in
`AGENTS.md`: environment and input audit, report exporter, simulator, runner,
and final checkpoint inspection. Reuse the verified canonical resolver.
Discover attached sources recursively under `/kaggle/input/` and stage generated
scripts and outputs under `/kaggle/working/`. A port of a standalone release must
validate the selected episode or row map, label order, and feature count before
training through the normal entry point.

Validate the actual delivered code on the CPU before proposing a Kaggle run.
Check notebook structure and syntax, case coverage, real input resolution,
training and evaluation on a labeled smoke case, final checkpoint loading, and
Excel/JSON parity. For a continuation path, test recovery and the next round.
Keep deeper assertions outside the canonical final checkpoint cell.

## 3. Stage, start, and monitor the authorized run

Read `skills/dacn-kaggle-notebook/references/kaggle-operations.md` for packaging,
version tracking, monitoring, and continuation. For work shared among several
Kaggle contributors, read
`skills/dacn-kaggle-notebook/references/team-operations.md` for ownership,
authentication boundaries, and the assignment ledger. Use the approved
account and requested hardware; establish actual quota and queue state before launch.
Prepare expected output paths and the exact-version collection procedure before
starting a long run. Use an approved collector or give the user version-specific
collection commands when they control the Kaggle account.
An existing authorization applies to the identified run and action. Preparing
files, checking metadata, or cloning a reference alone grants no remote-write
permission.

Record the exact notebook version and separate queued, running, failed, and
locally verified completion. Resume only from an audited checkpoint from the
intended experiment, using the same data and settings. Record the continuation's
parent and round range in the run handoff.
