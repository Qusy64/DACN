# Kaggle team operations for DACN

Use this workflow when several collaborators share DACN experiment work. A
coordinator can prepare notebooks, assign cases, review status, and collect
results for shared resources. Each contributor authenticates and submits their
own assigned Kaggle runs. Keep authentication under the account holder's
control. Use the holder's normal Kaggle sign-in and authorized collaboration
permissions. Keep keys out of the repository, assignment ledger, notebook,
logs, and handoff. Treat any previously posted key as exposed and have its
owner revoke it before using the account for new work.

[Kaggle account terms](https://www.kaggle.com/terms) ·
[Notebook collaboration](https://www.kaggle.com/docs/notebooks) ·
[Dataset collaboration](https://www.kaggle.com/docs/datasets)

## Assign and submit

1. Record one assignment per planned experiment cell. Agree on the owner and
   keep the scientific identity stable: method, dataset, partition version,
   alpha, fleet, seed, and treatment. Search the ledger and existing Slurm and
   Kaggle run records before assigning a cell. Keep intentional reproductions
   identifiable and separate.
2. Share private notebooks and private input datasets through their respective
   permissions. Confirm the assigned contributor can access the pinned source
   and the exact split and checkpoint inputs, when applicable.
3. Have the contributor check and report their current quota and active
   sessions. Record the check time. If quota is unknown, keep it unknown. If
   the available time is too short, wait, plan a verified checkpoint-based
   continuation, or move the remaining work to an authorized workstation run.
   A quota shortage does not authorize switching credentials.
4. The assigned contributor submits the intended run and records its exact
   `owner/slug/version`. On an ambiguous response, check that version before
   retrying. Distinguish an assigned, queued, active, failed, or verified run.

## Collect and hand off

- Assign a collector who has access to the exact notebook version. Save the
  results, configurations, logs, and checkpoints to the run's destination and
  apply `skills/dacn-run-audit/SKILL.md`. Keep the last completed round and
  verified artifact identity in the ledger.
- When a different contributor takes over, share the verified checkpoint and
  its configuration with them through approved project storage. The new
  contributor submits with their own identity and records the new notebook
  version, predecessor, and intended round range. Keep one scientific run
  identity for a validated continuation. Use `skills/RUN-HANDOFF.md` for details.

## Assignment ledger template

Copy this header into the active campaign record. Use one row per case or
continuation segment. Keep the credential values out of all fields.

| Case ID | Contributor | Dataset / fleet / alpha / seed / arm | Exact notebook version | Status and check time | Last verified round | Checkpoint / result path | Next action |
| --- | --- | --- | --- | --- | --- | --- | --- |
