# HC-FedIoV V3 workstation suite, seed {{SEED}}

This package reruns the homogeneous-fleet benchmark with HC-FedIoV V3. In each case, every client uses the same backbone.

The structure, scenarios, data and reports match the earlier `<Method>_seed<seed>_all` suites and `HCFedIoV_V2_seed{{SEED}}_all`, so the results can be placed next to those methods. Only the method differs. The V1 and V2 packages and their results are unchanged.

## 1. Choose resources

The combined job runs StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT, EXLSTM and DAGSNet one after another. There are 72 cases:

- datasets CIC-IoV2024 and Trust-IoV;
- K=10 and K=100;
- Dirichlet alphas 0.5, 0.1 and 0.01.

CIC runs 10 rounds and Trust runs 30 rounds.

The allocation requests one `small` H200 MIG slice (`1g.18gb`), four CPUs, 16 GiB of host RAM and a 72-hour limit.

**Runtime estimate.**
- V2 seed 42 took about 6 hours for 63 completed cases, of which DAGSNet accounted for 1.2 hours over 3 cases.
- V3 adds compression of every upload and broadcast and one extra evaluation of the raw global model per round.
- The expected total is well under 72 hours. The CUDA runtime is unmeasured.
- If one 72-hour job is not enough, `bash submit.sh <Backbone>` submits a 12-case job for one backbone.

**Storage.** Each round checkpoint holds the raw global model, the deployed EMA model and the anchors. Allow about 6 GiB under the 60 GB project storage allowance.

## Method

`src/hcfediov_v3.py` is byte-identical to the module in the `HCFedIoV_V3_mixed_3seeds` package, and `hcfediov_v3_settings.json` holds the same `hcfediov_v3` settings block as that suite. That package's README documents each choice. The two packages are one method with one configuration.

**Auxiliary model.** V3 activates the shared auxiliary model only when the registered fleet has two or more architecture groups. Here there is one backbone, so V3's own rule (`auxiliary_active`) turns it off, and the simulator records `aux_active: false`. No human setting is involved.

With a single architecture, the group is the whole fleet:

- **Averaging.** Every client starts each round from the raw global model. The server averages all client model states with equal client weights.
- **Shared normalized class anchors.**
  - Prediction uses cosine logits `30 * normalize(z) @ A^T` on the 128-dimensional `extract_features` output. The backbone's own linear head is unused.
  - A starts as seeded orthonormal rows.
  - After each round, A moves toward the support-weighted mean of the clients' normalized class prototypes, with EMA rho = 0.9.
- **Local loss.** Class-balanced cross-entropy over local classes (beta 0.999).
- **Optimizer.** Fresh SGD each round:
  - lr 0.01 with decay 0.99 per round;
  - momentum 0.9 and weight decay 1e-5;
  - gradient-norm clipping at 10.

  The client batch is 512, or 64 for DAGSNet. Evaluation batches use 512 windows. Every backbone and dataset uses the same settings.
- **Compressed communication (V3).**
  - Each client sends its model delta against the global model as INT8 with per-tensor top-10% sparsification. Round 1 is dense INT8.
  - Each client keeps error-feedback memory for what compression dropped.
  - The server broadcasts the global delta the same way, with its own error feedback. It stores the decoded global as the canonical model.
  - Prototypes and anchors stay FP32.
- **Deployment EMA (V3).**
  - Every client deploys the moving average (decay 0.5) of the global models it has received. Every client receives the same global models, so the EMA costs no communication.
  - Training always restarts from the raw global model.

**Relation to FedNH.** In a homogeneous fleet, V3 equals the benchmark FedNH configuration plus:
- class-balanced cross-entropy;
- compressed communication;
- the deployment EMA.

Compression and the EMA are generic techniques any weight-sharing method can use. When comparing with FedNH and other baselines that send FP32 and deploy the raw global model, read the `diagnostic_raw_global` scope and the FP32-equivalent byte fields.

**Evaluation scopes.**
- **Headline metrics:** the deployment-EMA global model, which every client deploys. `client_count` is K and every client score equals the deployed score.
- **`diagnostic_raw_global`, every round:** the raw decoded global model.
- **`diagnostic_private_local`, final round only:** each client's locally trained model before compression and aggregation, averaged over the K clients.

**Results** follow the canonical seed-suite schema:
- `results/hcfediov_v3_benchmark_results_<model>_k<K>.json`;
- one server checkpoint per round, with the raw global model, the deployed EMA model, the anchors and the settings, and `server_state_latest.pt`.

Per-client cost records hold:
- compressed upload and download bytes, split into model and prototype parts;
- FP32-equivalent model bytes;
- local steps, windows, learning rate and timings.

Each round also stores `upload_bytes_mean` and `download_bytes_mean`. The workbooks use the canonical exporter and do not show bytes; read them from the JSON.

## 2. Prepare the script and inputs

Upload the archive and its SHA-256 sidecar from local WSL.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp HCFedIoV_V3_seed{{SEED}}_all.zip HCFedIoV_V3_seed{{SEED}}_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify the archive and extract it into a new directory.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c HCFedIoV_V3_seed{{SEED}}_all.zip.sha256 &&
test ! -e HCFedIoV_V3_seed{{SEED}}_all &&
unzip HCFedIoV_V3_seed{{SEED}}_all.zip &&
cd HCFedIoV_V3_seed{{SEED}}_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Before submitting:
- Check `du -sh /datastore/quyennh/VanQuy` and `squeue -u "$USER"`.
- Observe the one-hour interval and the account limits across projects. All seed packages share the same submission lock, so submit them at least one hour apart.

**REAL SUBMISSION** queues one 72-case HC-FedIoV V3 seed-{{SEED}} job on `small` with the resource request above.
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
   - has two workbooks under `reports/`, with sheets `Overall`, `HC-FedIoV V3` and `Confusion Matrix`.
2. Back up the suite. In local WSL, run
   `bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/HCFedIoV_V3_seed{{SEED}}_all/backup_to_laptop.sh SUITE_ID`.
   It copies with SCP and compares file paths and sizes against the workstation.
3. Check the laptop copy before removing the suite folder on the workstation.

## Local validation

`run_case.py --device cpu --smoke` runs one labeled CPU case. It samples up to four real windows per client and per test class, for up to three rounds. Smoke runs are excluded from benchmark coverage.
