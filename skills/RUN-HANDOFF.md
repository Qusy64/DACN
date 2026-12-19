# DACN run handoff

Use one record per run or campaign. Give the next agent its exact path and run
identity. Update the record at a meaningful state change. Keep credentials out
of the record and link to evidence instead of copying large outputs.

| Field | Record |
| --- | --- |
| Authorized scope | Method, task, next allowed action, environment, and who controls each remote action. |
| Run identity | Platform, unique experiment ID, Kaggle owner/slug/version or Slurm job ID, plus the exact output or backup path. |
| Provenance | Notebook or package version and digest, criteria path, effective configuration, data versions, partition map identities, and checkpoint origin for a continuation. |
| Experiment cell | Dataset, target, window and stride, partition type and seed, K, alpha, fleet/model, treatment, training seed, and required final round. |
| Last observation | Time and source of the observation, platform state, last verified round, and any observed errors. |
| Evidence | Results and Excel paths, expected versus verified checkpoints, verification outcome, and backup path or receipt when applicable. |
| Open work | Missing or conflicting evidence, relevant limitations, and the next concrete authorized step. |

Suggested prompt for a new agent:

> Read this DACN handoff, resolve its paths from the project root, read the named
> skill and the selected experiment criteria, then perform the next authorized
> task. Verify the exact run and its artifacts before updating its status.
