# HC-FedIoV V4 workstation suite, seed {{SEED}}

This package reruns the homogeneous-fleet benchmark with HC-FedIoV V4. In each case, every client uses the same backbone.

The structure, scenarios, data and reports match the earlier `<Method>_seed<seed>_all` suites and `HCFedIoV_V3_seed{{SEED}}_all`, so the results can be placed next to those methods. Only the method differs. The V1, V2 and V3 packages and their results are unchanged.

## 1. Choose resources

The combined job runs StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT, EXLSTM and DAGSNet one after another. There are 72 cases:

- datasets CIC-IoV2024 and Trust-IoV;
- K=10 and K=100;
- Dirichlet alphas 0.5, 0.1 and 0.01.

CIC runs 10 rounds and Trust runs 30 rounds.

The allocation requests one `small` H200 MIG slice (`1g.18gb`), four CPUs, 16 GiB of host RAM and a 72-hour limit.

**Runtime estimate.**
- V3 seed 42 completed all 72 cases. V4 keeps the same training and the same number of evaluations per round (calibrated head and anchor head instead of deployed EMA and raw model).
- V4 reads a quarter of each client's windows in the prototype pass, which shortens client time, and adds a server calibration of well under one second per round.
- The expected total is well under 72 hours. The CUDA runtime is unmeasured.
- If one 72-hour job is not enough, `bash submit.sh <Backbone>` submits a 12-case job for one backbone.

**Storage.** Each round checkpoint holds the global model, the calibrated head and the anchors. V3 also stored a deployed EMA model, so V4 needs less than V3. Allow about 6 GiB under the 60 GB project storage allowance.

## Method

`src/hcfediov_v4.py` is byte-identical to the module in the `HCFedIoV_V4_mixed_3seeds` package, and `hcfediov_v4_settings.json` holds the same `hcfediov_v4` settings block as that suite. That package's README documents each choice. The two packages are one method with one configuration.

**Fixed protocol.** CIC runs 10 rounds and Trust runs 30 rounds on the same data, partitions and test split as every other method. Every client trains one full local epoch over all of its windows in every round; nothing in V4 skips clients, rounds or training windows.

**Auxiliary model.** The shared auxiliary model is active only when the registered fleet has two or more architecture groups. Here there is one backbone, so the method's own rule (`auxiliary_active`) turns it off, and the simulator records `aux_active: false`. No human setting is involved.

With a single architecture, the group is the whole fleet:

- **Averaging.** Every client starts each round from the global model. The server averages all client model states with equal client weights.
- **Shared normalized class anchors (training head).**
  - Training uses cosine logits `30 * normalize(z) @ A^T` on the 128-dimensional `extract_features` output. The backbone's own linear head is unused.
  - A starts as seeded orthonormal rows.
  - After each round, A moves toward the support-weighted mean of the clients' normalized class prototypes, with EMA rho = 0.9.
- **Local loss.** Class-balanced cross-entropy over local classes (beta 0.999).
- **Optimizer.** Fresh SGD each round:
  - lr 0.01 with decay 0.99 per round;
  - momentum 0.9 and weight decay 1e-5;
  - gradient-norm clipping at 10.

  The client batch is 512, or 64 for DAGSNet. Evaluation batches use 512 windows. Every backbone and dataset uses the same settings.
- **Compressed communication (from V3).**
  - Each client sends its model delta against the global model as INT8 with per-tensor top-10% sparsification. Round 1 is dense INT8.
  - Each client keeps error-feedback memory for what compression dropped.
  - The server broadcasts the global delta the same way, with its own error feedback. It stores the decoded global as the canonical model.
  - Prototypes, class statistics, anchors and the calibrated head stay FP32.
- **No deployment EMA (V4).** Every client deploys the latest global model.
- **Subsampled prototype pass (V4).**
  - After its full local epoch, each client measures class prototypes in eval mode on a class-stratified random subset of its windows: per class c with n_c windows, max(ceil(0.25 * n_c), min(n_c, 32)) windows.
  - The subset is redrawn each round from a generator seeded by (seed, round, client).
  - The uploaded class supports are the full local counts n_c.
- **Server-side classifier calibration (V4).**
  - In the same pass each client measures, per class, the norm of the mean normalized feature and the diagonal feature variance, and uploads them (129 FP32 values per class).
  - The server draws 1000 virtual features per class from the support-weighted mixture of the clients' Gaussians, projects them to the unit sphere and fits `30 * x @ W^T + b` with cross-entropy (W initialized at the anchors, b = 0, 100 Adam steps at lr 1e-3; CCVR, Luo et al., NeurIPS 2021, with diagonal covariance).
  - The server broadcasts (W, b) and every client deploys it. Training keeps using the anchors.

**Relation to FedNH.** In a homogeneous fleet, V4 equals the benchmark FedNH configuration plus:
- class-balanced cross-entropy;
- compressed communication;
- the subsampled prototype pass;
- the server-calibrated deployed head.

**Evaluation scopes.**
- **Headline metrics:** the global model with the calibrated head, which every client deploys. `client_count` is K and every client score equals the deployed score.
- **`diagnostic_anchor_head`, every round:** the same global model on the shared anchors (V4 without calibration).
- **`diagnostic_private_local`, final round only:** each client's locally trained model before compression and aggregation, on the anchors, averaged over the K clients.

**Results** follow the canonical seed-suite schema:
- `results/hcfediov_v4_benchmark_results_<model>_k<K>.json`;
- one server checkpoint per round, with the global model, the calibrated head, the anchors and the settings, and `server_state_latest.pt`.

Per-client cost records hold:
- compressed upload and download bytes, split into model, prototype, class-statistics and head parts;
- FP32-equivalent model bytes;
- local steps, trained windows, prototype-pass windows and learning rate;
- client timings split into local training, prototype pass and compression (`client_train_s` is their sum).

Each round also stores `upload_bytes_mean`, `download_bytes_mean`, the mean client timings, `server_aggregation_s` and `server_calibration_s`. The workbooks use the canonical exporter and do not show bytes or timings; read them from the JSON.

## 2. Prepare the script and inputs

Upload the archive and its SHA-256 sidecar from local WSL.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp HCFedIoV_V4_seed{{SEED}}_all.zip HCFedIoV_V4_seed{{SEED}}_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify the archive and extract it into a new directory.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c HCFedIoV_V4_seed{{SEED}}_all.zip.sha256 &&
test ! -e HCFedIoV_V4_seed{{SEED}}_all &&
unzip HCFedIoV_V4_seed{{SEED}}_all.zip &&
cd HCFedIoV_V4_seed{{SEED}}_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Before submitting:
- Check `du -sh /datastore/quyennh/VanQuy` and `squeue -u "$USER"`.
- Observe the one-hour interval and the account limits across projects. All seed packages share the same submission lock, so submit them at least one hour apart.

**REAL SUBMISSION** queues one 72-case HC-FedIoV V4 seed-{{SEED}} job on `small` with the resource request above.
- Run it once from the extracted package directory.
- The CUDA preflight runs inside the allocation.

```bash
bash submit.sh all
```

## 4. Monitor

- Record the returned job ID, suite ID and output directory.
- Use `squeue -u "$USER"` or `scontrol show job JOB_ID`.
- The suite writes `slurm.out`, `slurm.err`, `status.json` and a log for each case.

## 5. Verify and back up the results

1. Check the final Slurm state with `sacct -X -j JOB_ID --format=JobID,State,ExitCode`, and inspect both logs. A complete suite:
   - records 72 cases in `coverage_seed{{SEED}}.json`;
   - has two workbooks under `reports/`, with sheets `Overall`, `HC-FedIoV V4` and `Confusion Matrix`.
2. Back up the suite. In local WSL, run
   `bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/HCFedIoV_V4_seed{{SEED}}_all/backup_to_laptop.sh SUITE_ID`.
   It copies with SCP and compares file paths and sizes against the workstation.
3. Check the laptop copy before removing the suite folder on the workstation.

## Local validation

`run_case.py --device cpu --smoke` runs one labeled CPU case. It samples up to four real windows per client and per test class, for up to three rounds. Smoke runs are excluded from benchmark coverage.
