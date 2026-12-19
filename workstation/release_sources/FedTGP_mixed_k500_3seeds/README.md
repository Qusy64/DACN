# FedTGP K=500 mixed-fleet workstation suite

One suite runs 18 cases across CIC-IoV2024 (10 rounds), Trust-IoV (30 rounds),
three Dirichlet splits, and seeds 42, 1042, and 2042. Every case uses the same
ordered 500-client backbone assignment and the audited K=500 split for its
dataset and alpha. Client IDs 0–79 use StandardMLP, 80–159 Standard1DCNN,
160–239 StandardGRU, 240–319 LightweightBERT, 320–399 EXLSTM, and
400–499 DAGSNet. All 500 clients participate every round. Each case
initializes its own models and random state.

## Method and benchmark choices

- The author repository at `c77cbbb31eb30d13066cd11f7f4a2e732aeaae24`
  defines the training target in `system/flcore/clients/clienttgp.py` and
  `system/flcore/servers/servertgp.py`. Each client keeps its private backbone
  and classification head. It trains with cross-entropy and, after the first
  round, sample-to-global-prototype MSE. The server trains an embedding and a
  shared linear-ReLU-linear generator using individual client prototypes and
  margin-enhanced contrastive cross-entropy. This release uses the author
  code's maximum nearest-class gap capped at 100, which differs from the
  prior workstation suite's maximum pairwise distance (printed Eq. 9).
  The first round uses cross-entropy alone, as in the released code.
- Class means use a separate evaluation-mode pass over the client's training
  windows **after** the optimizer update. The source's disk-based collection can
  read the pre-update model. Using the current client model follows Algorithm 1.
  The direct Euclidean norm avoids cancellation in the source's squared-distance
  expansion. If fewer than two classes upload prototypes, use a zero margin.
  Clients classify common test windows by nearest global prototype across the
  full benchmark label set.
- Retain the existing IoV settings: one local epoch, plain fresh SGD, learning
  rate 0.01, MSE weight 10, 100 server epochs, server learning rate 0.01, and
  server batch size 10. CIC-IoV2024 retains the prior numerical-stability rates
  of 1e-10 for EXLSTM and 1e-6 for DAGSNet. These are IoV settings, distinct
  from the author's image experiment presets. Use 512 windows per training
  batch, or 64 for DAGSNet. Retain partial batches and use running BatchNorm
  statistics for singleton batches so every configured client can take part.
- `results.json` records seed-specific client and fleet metrics, communication
  sizes, client training and prototype extraction work, and server training
  steps and time. Protocol bytes include FP32 vectors and a four-byte class ID
  per vector. Each post-update download serves evaluation and the next training
  round. Round 1 starts without global prototypes. The final broadcast serves
  evaluation. Keep every server round checkpoint and the latest private fleet
  bundle for each case. The bundle supports restart from a completed round.
- There are two Excel workbooks per suite, each with `Overview`,
  `Round-by-Round`, and `Confusion Matrix` sheets. Fleet Macro-F1 averages the
  client Macro-F1 scores. Matrices show mean client counts with integer display
  formatting and retain their fractional values. Three-seed means and sample
  standard deviations are published after all three cases finish for a split.

## Stage on the workstation

From the project parent directory, verify `FedTGP_mixed_k500_3seeds.zip.sha256`
with `sha256sum -c` and unpack the ZIP into a fresh directory. The supplied
`private.env.sh` points to the existing workstation environment.

```bash
cd /datastore/quyennh/VanQuy/FedTGP_mixed_k500_3seeds
bash submit.sh --dry-run
```

The preflight verifies the package and dependencies. The intended Slurm job
checks CUDA on the compute node. The proposed allocation is `small`, one
`1g.18gb` MIG slice, four CPUs, 16 GiB host RAM, and a 72-hour limit. The completed K=100 mixed-fleet FedTGP suite recorded
12.08 hours of round time. Scaling its client evaluation and server training
times by five leaves an estimate of about 53 hours for the 18 K=500 cases,
with other round costs held fixed. Full K=500 CUDA runtime, peak GPU memory,
and host RAM remain unmeasured. Allow about 25 GiB for output plus room for
a temporary checkpoint during atomic save. Check the 60 GB project limit.

**REAL SUBMISSION.** After reviewing the allocation, the one-hour interval,
and account limits, run `bash submit.sh` to queue one job covering all 18 cases.
Monitor the returned job ID with `squeue` and `sacct`. Check `slurm.out`,
`slurm.err`, `status.json`, and `coverage.json` in the suite output directory.

**REAL SUBMISSION FOR RESUME.** After a job ends early, use
`bash submit.sh --resume <run_id>` with the same verified package. This skips
completed cases and resumes the interrupted case from its latest saved round.
Copy the finished suite directory to the laptop and verify the backup before
cleanup.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory>
```

The local command runs all 18 cases for two rounds by default, with up to
four real training windows per client and four test windows per class.
Its reports are labeled as pilot output. Evaluation uses torch.no_grad()
so models moved between CPU and GPU retain writable buffers for training.
