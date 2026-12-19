# FedMRL K=500 mixed-fleet workstation suite

One job runs all 18 cases across CIC-IoV2024 (10 rounds), Trust-IoV (30
rounds), Dirichlet alpha 0.01, 0.1, and 0.5, and seeds 42, 1042, and 2042.
Each case starts with fresh models. All 500 clients participate every round
using the audited K=500 map for the dataset and alpha. Client IDs 0–79 use
StandardMLP, 80–159 Standard1DCNN, 160–239 StandardGRU, 240–319 LightweightBERT,
320–399 EXLSTM, and 400–499 DAGSNet.

## Method and benchmark settings

- The [paper](https://arxiv.org/pdf/2406.00488), Sections 3.1–3.2 and Appendix
  C.3, and author repository commit `8b90f41e973ef0977f185510c8f0b7a2c778647a`
  define the reference. This suite retains the existing IoV FedMRL client,
  shared MLP, linear feature fusion, and sample-weighted aggregation.
  The shared head consumes the first 100 coordinates of the fused vector.
  The private head consumes all 128. The training loss sums both
  cross-entropy terms. Private models and projectors persist on each client.
- Only the shared auxiliary state is federated. The server broadcasts that
  state at the start of each round. Mix-large inference uses each client's
  just-trained auxiliary extractor, private extractor, projector, and
  private head. The globally aggregated state starts the next training round.
- The earlier IoV implementation specifies the 100-D auxiliary MLP, one
  local epoch, SGD at 0.01 with momentum 0.9, weight decay 0.001, and clipping
  at 50 per module. This release retains its fresh client-local optimizer and
  clones uploads to keep client updates independent. It computes each
  embedding once before applying both heads. The original image repository
  reuses some optimizer state and repeats extractor calls. The paper does
  not prescribe an IoV auxiliary architecture.
- The benchmark retains 16-frame windows and batches of 512 windows, or 64
  for DAGSNet. Partial batches are retained. BatchNorm uses running statistics
  in singleton batches. The common held-out set uses batches of 512.

## Outputs and workstation resources

Each dataset has a workbook with Overview, Round-by-Round, and Confusion
Matrix. Overview reports each seed's final scores and three-seed mean and
sample standard deviation. Fleet Macro-F1 averages the individual client
scores. Matrices retain fractional average client counts and display them
as whole numbers. Case JSON includes client training windows, steps, and
separate training, evaluation, and server timings. Communication accounting
uses raw auxiliary-state tensor bytes plus an eight-byte sample count on
upload. It includes the initial training broadcast. Evaluation uses local
copies and adds zero communication. Workstation VRAM is recorded per case.

Keep each round's server checkpoint and the latest private-fleet bundle.
The bundle contains the private backbone and head, the locally trained
auxiliary model, the projector, and RNG state. Completed cases are retained
and skipped on resume. Budget about 30 GiB of project storage for one suite,
plus space for a temporary checkpoint during an atomic write. Verify the
laptop backup of results, reports, logs, and checkpoints before cleanup.

Default allocation is `small`, one `1g.18gb` MIG slice, four CPUs, 16 GiB
host RAM, and a 72-hour limit. The completed K=100 r2 suite recorded about
11.97 hours of round time and reserved up to 0.84 GiB of CUDA memory. Scaling
its evaluation time by five and holding other costs fixed gives about 53
hours. Full K=500 CUDA runtime, peak VRAM, and host RAM remain unmeasured.
Check the 60 GB project limit before submission.
This package retains the r2 behavior that moves models outside the inference-only context so
BatchNorm buffers remain writable across rounds on CUDA. Verify the
`FedMRL_mixed_k500_3seeds.zip` checksum and extract it under
`/datastore/quyennh/VanQuy`. Use the configured existing Python environment.

```bash
cd /datastore/quyennh/VanQuy/FedMRL_mixed_k500_3seeds
bash submit.sh --dry-run
```

**REAL SUBMISSION.** After reviewing resources and observing the one-hour
submission interval and account limits, `bash submit.sh` queues the one
18-case job. `bash submit.sh --resume <run_id>` queues a continuation of an
interrupted run from its latest completed round. Monitor the returned job ID
with `squeue` and `sacct`, and inspect `slurm.out`, `slurm.err`, `status.json`,
and `coverage.json` in its suite directory.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory>
```

The local command runs all 18 cases for two rounds by default using up to four real training
windows per client and four test windows per class. Its Excel files are
labeled as pilot output.
