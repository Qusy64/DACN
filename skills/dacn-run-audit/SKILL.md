---
name: dacn-run-audit
description: Collect, verify, compare, or hand off an exact DACN run from Kaggle, the workstation, or a local experiment. Use for files, checkpoints, final-round results, backup completeness, or resuming a prior agent's work.
---

# DACN run audit and handoff

Read `skills/DACN-PROTOCOL.md` and `skills/RUN-HANDOFF.md`. Begin with the exact
run identity, selected configuration, expected experiment cells, required final
round, and artifact locations. Read the existing runner, exporter, and
verification commands for that run instead of imposing a new file layout.

1. **Locate and collect.** On Kaggle use the exact notebook version and the
   collection guidance in
   `skills/dacn-kaggle-notebook/references/kaggle-operations.md`. For the
   workstation, the user performs remote operations. Use the user-provided
   scheduler result and the local backup at `HPC_Backups/`. Keep incomplete
   downloads separate from verified backups. Report the last verified
   progress and its evidence source.
2. **Verify coverage and state.** Compare the collected cases to the immutable
   campaign plan and the recorded completed cases. Check dataset, method,
   fleet/model, alpha, seed, and treatment. Match trajectory entries and
   checkpoint round identities to expected rounds. Distinguish a sampled local
   pilot, partial run, historical retention of only final weights, and a fully
   verified run with all required artifacts.
3. **Verify reports and checkpoints.** Match final-round Macro-F1 and metric
   scope across the result JSON, checkpoint, and workbook. Check confusion
   matrix label order and required sheets and cases. Load trusted checkpoints
   with the existing verification path and safe weights-only loading where
   supported. Verify resume metadata separately when the user asks to
   continue training. For V4Gen, use the two report arms and the paired
   summary; compare like-for-like dataset, fleet, alpha, and seed and report
   the prescribed means and sample standard deviations.
4. **Verify the backup and hand off.** Where supported, use the package's
   manifest verifier to check file coverage, sizes, and SHA-256. Keep manifest
   verification separate from confirming that training reached its target.
   Record verified results, partial evidence, and the next authorized action
   in the handoff. Cleanup is a separately authorized user operation after
   verified backup.

For a current V4Gen suite, start with `status.json`, `coverage.json`,
`suite_configuration.json`, per-case `configuration.json` and `results.json`,
`checkpoints/round_XX.pt`, `checkpoints/server_state_latest.pt`, and
`reports/control/`, `reports/generator/`, and `reports/paired_final.json`.
Use the suite status and the final artifacts together. For another method or
frozen run, inspect its own layout before selecting checks.
