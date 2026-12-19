# FedSA K=500 mixed-fleet workstation suite

One job runs all 18 cases from CIC-IoV2024 (10 rounds), Trust-IoV (30 rounds),
Dirichlet alpha 0.01, 0.1, and 0.5, and seeds 42, 1042, and 2042. Each case
starts with fresh models and seed state. All 500 clients participate every
round using the audited K=500 map for the dataset and alpha. Client IDs
0–79 use StandardMLP, 80–159 Standard1DCNN, 160–239 StandardGRU,
240–319 LightweightBERT, 320–399 EXLSTM, and 400–499 DAGSNet.

## Method and benchmark settings

- The [FedSA paper](https://arxiv.org/html/2501.05496v1) and author repository
  commit `75bf1067fb96d759d9fa6e9d2c6f1b5bd53ee2a6` define the target.
  `clientsa.py` trains private models with task cross-entropy, sample-to-anchor
  MSE, margin-enhanced contrastive cross-entropy, and classifier calibration
  on the class anchors. FedSA uses the larger mean nearest-class gap from its
  current anchors and the client's previous local prototypes. In round 1 and
  for single-class clients, the global gap is used. The distance uses a direct
  Euclidean norm to avoid cancellation in the squared-distance expansion.
- The server initializes class anchors via Linear, BatchNorm, and ReLU twice
  with Gaussian inputs, equivalent to the author's SyncBatchNorm on one
  process. Clients average the embeddings observed in the local training
  forward pass by class. The server averages contributing client prototypes
  equally by class and applies EMA to the anchors. Seeded class anchors are
  shared before each training round. Prediction uses nearest global prototype,
  as in the author test path. Global prototypes and EMA anchors are distinct.
- Mixed-fleet settings are `lambda_1=0.1`, `lambda_2=1.0`, `lambda_3=1.0`, and
  `alpha_ema=0.9999`. Use fresh plain SGD with learning rate 0.01 and one local
  epoch, matching the paper's optimizer setup and learning rate. The prior
  homogeneous IoV suite used Adam with learning rate 0.001. Retain the
  canonical IoV preprocessing and use batches of 512
  windows, or 64 for DAGSNet. Retain partial batches and use running BatchNorm
  statistics for singleton batches so each configured client can train.
- Each case saves every server round checkpoint and a latest private-fleet
  bundle with client models, previous local prototypes, anchors and RNG state
  for resume. Both reports use Overview, Round-by-Round, and Confusion Matrix.
  The fleet averages individual client metrics. The matrices display average
  counts per client as whole numbers and retain unrounded values.
- `results.json` records training windows, optimizer steps and separate
  training, evaluation and server timings. Communication sizes count FP32
  vectors and a four-byte class ID per vector. Uploads contain local class
  prototypes. Downloads account separately for training anchors (including
  initialization) and evaluation prototypes used that round. These are
  simulated payloads. Per-client training costs include the anchor loss and
  in-pass prototype sums. There is no second prototype-extraction forward pass.

## Workstation staging

Verify `FedSA_mixed_k500_3seeds.zip` against its SHA-256 sidecar and extract it into a fresh
directory within `/datastore/quyennh/VanQuy`. Use the existing interpreter
configured in `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/FedSA_mixed_k500_3seeds
bash submit.sh --dry-run
```

The preflight checks file hashes and pinned dependencies and displays all
requested resources. The intended compute job performs CUDA validation. The
default allocation is one `small` `1g.18gb` MIG slice, four CPUs, 16 GiB RAM,
and a 72-hour limit. The completed mixed K=100 suite recorded 11.58 hours
of round time, including 10.11 hours of evaluation. Scaling evaluation by
five and holding other costs fixed gives about 52 hours. Full K=500 CUDA
runtime, peak GPU memory, and host RAM remain unmeasured. Allow about 25 GiB
for outputs plus space for a temporary checkpoint during an atomic save.
Check available space against the 60 GB project limit.

**REAL SUBMISSION.** After reviewing resources and observing the one-hour
submission interval and account limits, run `bash submit.sh` to queue one
job for the entire suite. Monitor with `squeue`, `sacct`, and the run's
`slurm.out`, `slurm.err`, `status.json`, and `coverage.json`.

**REAL SUBMISSION FOR RESUME.** If the job ends early, use `bash submit.sh
--resume <run_id>` with the same verified package. The suite skips completed
cases and restores the interrupted case from its latest completed round.
Verify the copied backup, including both workbooks and checkpoints, before
removing workstation run files.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory>
```

The local command runs all 18 cases for two rounds by default, using up to
four real training windows per client and four test windows per class. Pilot
Excel files are labeled. Evaluation uses `torch.no_grad()` so transferred
model buffers remain writable when the next training round begins.
