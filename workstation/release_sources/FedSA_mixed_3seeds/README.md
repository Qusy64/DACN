# FedSA mixed-fleet workstation suite

One job runs all 18 cases from CIC-IoV2024 (10 rounds), Trust-IoV (30 rounds),
Dirichlet alpha 0.01, 0.1, and 0.5, and seeds 42, 1042, and 2042. Each case
starts with fresh models and seed state. The K=100 maps and client-to-backbone
assignment match the approved benchmark.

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

Verify the ZIP against its SHA-256 sidecar and extract it into a fresh
directory within `/datastore/quyennh/VanQuy`. Use the existing interpreter
configured in `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/FedSA_mixed_3seeds
bash submit.sh --dry-run
```

The preflight checks file hashes and pinned dependencies and displays all
requested resources. The intended compute job performs CUDA validation. The
default allocation is one `small` `1g.18gb` MIG slice, four CPUs, 16 GiB RAM,
and 48 hours. Weighting the prior homogeneous K=100 FedSA round times by the
new backbone mix gives about 16 hours for three seeds. Prior K=100 peak CUDA
reserved memory was 5.72 GiB. These figures are planning references. The new
training and evaluation paths can change both costs. Allow about 6 GiB of
project space for outputs and temporary checkpoints.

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

The laptop CPU pilot runs all 18 cases with two rounds, up to four real training
windows per client, and up to four test windows per class. Pilot Excel files
are explicitly labeled.
