# FedProto mixed-fleet workstation suite

This package runs the 18 approved FedProto cases. The fleet has 100 clients,
with the same ordered architecture assignment across datasets, Dirichlet splits,
and seeds 42, 1042, and 2042. CIC-IoV2024 uses 10 rounds and Trust-IoV uses 30.
Every seed case starts with fresh weights and its own output directory.

## Method and benchmark choices

- The author repository (`97e42e2741e1ae2e2fce2465e80f38f6997f8836`),
  `lib/update.py`, `lib/utils.py`, and `exps/federated_main.py` define the
  model-heterogeneous training target. It uses cross-entropy plus
  sample-level prototype MSE, one mean embedding per observed class and client,
  and an unweighted average of contributing client means per class. The client
  keeps its own model. Local prototypes use the training forward-pass embeddings
  from the final local epoch. The SGD optimizer is fresh each round, with
  learning rate 0.01, momentum 0.5, and prototype-loss weight 1.0.
- Predictions use the paper's nearest-global-prototype rule over the common
  dataset taxonomy. The supplied image repository applies per-client class
  filters in its few-shot evaluator. The IoV protocol evaluates the full common
  held-out set. The old Kaggle implementation also used different loss and
  aggregation choices. This package uses the author training target described above.
- Reuse the canonical 16-frame windows and fixed K=100 index maps. Use one training
  epoch per round, 512 windows per batch for the five existing backbone groups,
  and 64 for DAGSNet. Retain incomplete batches because some local shards are
  smaller than 512 windows. BatchNorm uses its running statistics for singleton
  batches. Evaluation uses batches of 512 windows for all backbones.
- `results.json` stores all client scores and cost records by round and all
  final client confusion matrices. Protocol byte counts use raw FP32 vectors
  and four bytes per class ID. Each post-aggregation broadcast serves that
  round's evaluation and the following round's training. The final broadcast
  serves evaluation. Transport framing and network timing are outside the
  simulator. Keep every server round checkpoint and one current private-fleet
  bundle per case. The private bundle includes the model states and Torch RNG
  state needed to resume from the last completed round.

## Stage on the workstation

From the project parent directory, verify `FedProto_mixed_3seeds.zip.sha256`
with `sha256sum -c` and unpack the ZIP into a fresh directory. Use the existing
Python environment in `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/FedProto_mixed_3seeds
bash submit.sh --dry-run
```

The preflight checks the 18-case plan, file hashes and pinned environment.
The intended job performs the CUDA preflight. The script requests one `small`
`1g.18gb` MIG slice, four CPUs, 16 GiB host RAM and 48 hours by default. A
backbone-weighted estimate from the earlier K=100 FedTGP logs gives roughly
12 hours across the planned cases. FedProto's runtime is unmeasured. Leave
room for about 6 GiB of output and check the project usage against the 60 GB
limit before submitting.

**REAL SUBMISSION**, after approving resources and respecting the one-hour
interval and account limits. Run `bash submit.sh` to queue one 18-case job.
Use the returned job ID with `squeue` and `sacct` and inspect the run directory's
`slurm.out`, `slurm.err`, `status.json` and `coverage.json`.

If a previous job ended early, `bash submit.sh --resume <run_id>` is a **REAL
SUBMISSION** for the same suite. It skips completed cases and restores the latest
round checkpoint of the interrupted case. Use the original package. Copy the
finished suite directory, including both workbooks and checkpoints, to the
laptop and verify the backup before cleanup.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory>
```

The CPU pilot uses up to four real training windows per client and up to four
held-out windows per class for two rounds in all 18 cases. Its files are
separate from workstation results and labeled as a pilot.
