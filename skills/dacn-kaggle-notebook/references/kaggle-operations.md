# Kaggle operations for DACN

Start with the corresponding stage in `skills/dacn-kaggle-notebook/SKILL.md`.
For multiple contributors, use the ownership and assignment workflow in
[Team operations](team-operations.md).
Check the installed command-line tool's help when flags differ from the current
[Kaggle kernel commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
or [metadata schema](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).

## Stage and launch

1. Bind the notebook and metadata to the approved owner, code file, private
   visibility, attached dataset sources, and accelerator. Use dataset sources
   for versioned datasets and kernel sources for a preceding notebook's output
   when the selected continuation uses that route. Confirm the training runtime
   reports the libraries, actual devices, and input paths expected by the plan.
2. Check the selected account's live quota, queue and active runs where visible.
   Size the work from observed round time and the time needed to write
   checkpoints or export results. Unverified quota or status stays unknown.
   Source or environment differences are recorded before comparing results.
3. Describe the intended operation, notebook, exact experiment cells, runtime,
   and accelerator before a remote write. A Kaggle push normally creates a
   version and starts it. Saving with `--no-run` is still a remote write.
   Check whether the intended version already exists after a timeout before
   retrying. Track each accepted version and its local destination.
4. Keep account credentials and optional monitoring keys in the platform's
   credential store. If Weights & Biases is requested, use Kaggle Secrets at
   runtime and avoid source, configuration, logs, notebook outputs, and handoff
   records containing credentials. Monitoring changes and external reporting
   integrations follow the user's scope.

## Status and outputs

- Use the exact `owner/slug/version` for versioned reads that support it.
  Record the last known round, timestamp and source, and preserve errors if
  the platform and logs disagree. An account-wide quota check is corroborating
  evidence only. Correlate a fresh training heartbeat with the intended run
  before using it as evidence of progress. When the runner logs loss, elapsed
  round time, and non-finite values, include those in a health check.
- Collect the version's complete results, Excel files, logs, configurations,
  and checkpoints before judging the run. Keep distinct destinations for
  distinct notebook versions and verify every expected file against the plan.
  A terminal platform state or a successful download alone establishes neither
  full planned coverage nor metric-to-checkpoint parity. An authorized
  collector may retrieve artifacts, but a new or resumed run is a separate
  remote operation.

## Resume

- Use the exact predecessor identified in the handoff. Check its checkpoint
  round, method, architecture/fleet, seed, data and partition, effective
  configuration, and method-specific training state. Confirm expected
  completed-round artifacts agree and use the last complete round.
- Import the state from the read-only previous source into the writable run
  directory as needed by the runner. Preserve the scientific configuration,
  round numbers, and outcome definition. A new Kaggle output version is one
  continuation of the same scientific run only after provenance and non-overlap
  are verified.
- Run the actual resume path locally before launch if adding or changing that
  path. When implementing commit logic, publish a round as complete only after
  its result and required state are durable. Estimate room for the last
  checkpoint and report within the intended Kaggle session. Obtain
  authorization for the identified continuation before any remote mutation.
