# HC-FedIoV V2 workstation suite, seed {{SEED}}

This package reruns the earlier homogeneous-fleet benchmark with the HC-FedIoV V2
candidate. In each case, every client uses the same backbone. The structure,
scenarios, data and reports match the earlier `<Method>_seed<seed>_all` suites and
the V1 package `HCFedIoV_seed{{SEED}}_all`, so results can be placed next to those
methods. Only the method differs. The V1 packages and results are unchanged.

## 1. Choose resources

The combined job runs StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT,
EXLSTM, and DAGSNet sequentially. There are 72 cases: CIC-IoV2024 and Trust-IoV,
K=10 and K=100, and Dirichlet alphas 0.5, 0.1, and 0.01. CIC runs 10 rounds and
Trust runs 30 rounds.

The allocation requests one `small` H200 MIG slice (`1g.18gb`), four CPUs, 16 GiB of
host RAM, and a 72-hour limit.

**Runtime estimate.** V1 evaluated all K private models every round. V2 evaluates
one aggregated global model per round and evaluates the K local models only once,
at the final round, as a diagnostic. Training matches the FedNH seed suite: one
local epoch per client with the same batches. The CUDA runtime is unmeasured and is
expected to be close to the FedNH suite's and well below V1's. If one 72-hour job is
not enough, `bash submit.sh <Backbone>` submits a 12-case job for one backbone.

**Storage.** Each round checkpoint holds one global model and the anchors. Allow
about 3 GiB under the 60 GB project storage allowance.

## Method

`src/hcfediov_v2.py` is byte-identical to the module in the
`HCFedIoV_V2_mixed_3seeds` package, whose README documents each choice and the
Stage 1 validation that selected it. With a single architecture, the group is the
whole fleet:

- **Averaging.** Every client starts each round from the global model. The server
  averages all client model states with equal client weights.
- **Shared normalized class anchors.** Prediction uses cosine logits
  `30 * normalize(z) @ A^T` on the 128-dimensional `extract_features` output. A
  starts as seeded orthonormal rows. After each round it moves toward the
  support-weighted mean of the clients' normalized class prototypes with EMA
  rho = 0.9. The backbone's own linear head is unused.
- **Local loss.** Class-balanced cross-entropy over local classes (beta 0.999), as
  in V1 Section 3.5.
- **Optimizer.** Fresh SGD each round: lr 0.01 with decay 0.99 per round, momentum
  0.9, weight decay 1e-5, gradient-norm clipping at 10. The client batch is 512, or
  64 for DAGSNet. Evaluation batches use 512 windows. Every backbone and dataset
  uses the same settings.
- **Not used.** The shared auxiliary model is a mixed-fleet mechanism and is
  disabled (`shared_aux: null`). Replay, distillation, the drift controller,
  prototype alignment and FedRS were dropped after Stage 1 ablations.

**Relation to FedNH.** In a homogeneous fleet, V2 equals the benchmark FedNH
configuration plus class-balanced cross-entropy over local classes, with the
anchor EMA fed by support-weighted prototypes. This is stated so the comparison
with FedNH is read correctly.

**Evaluation scopes.**
- Headline metrics: the aggregated global model, which every client deploys.
  `client_count` is K and every client score equals the global score.
- `diagnostic_private_local` (final round only): each client's locally trained
  model before aggregation, averaged over the K clients.

Results follow the canonical seed-suite schema:
- `results/hcfediov_v2_benchmark_results_<model>_k<K>.json`
- One server checkpoint per round with the global model, the anchors and the
  settings, and `server_state_latest.pt`.

Per-client cost records cover upload and download bytes, local steps, windows,
learning rate and timings.

## 2. Prepare the script and inputs

Upload the archive and its SHA-256 sidecar from local WSL.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp HCFedIoV_V2_seed{{SEED}}_all.zip HCFedIoV_V2_seed{{SEED}}_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify the archive and extract it into a new
directory.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c HCFedIoV_V2_seed{{SEED}}_all.zip.sha256 &&
test ! -e HCFedIoV_V2_seed{{SEED}}_all &&
unzip HCFedIoV_V2_seed{{SEED}}_all.zip &&
cd HCFedIoV_V2_seed{{SEED}}_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` and `squeue -u "$USER"`. Observe the
one-hour interval and the account limits across projects. All seed packages share
the same submission lock, so submit them at least one hour apart.

**REAL SUBMISSION** queues one 72-case HC-FedIoV V2 seed-{{SEED}} job on `small` with
the resource request above. Run it once from the extracted package directory. The
CUDA preflight runs inside the allocation.

```bash
bash submit.sh all
```

## 4. Monitor

Record the returned job ID, suite ID, and output directory. Use `squeue -u "$USER"`
or `scontrol show job JOB_ID`. The suite writes `slurm.out`, `slurm.err`,
`status.json`, and a log for each case.

## 5. Verify and back up the results

1. Check the final Slurm state with
   `sacct -X -j JOB_ID --format=JobID,State,ExitCode`, and inspect both logs. A
   complete suite records 72 cases in `coverage_seed{{SEED}}.json` and has two
   workbooks under `reports/`. Their sheets are `Overall`, `HC-FedIoV V2`, and
   `Confusion Matrix`.
2. Back up the suite. In local WSL, run
   `bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/HCFedIoV_V2_seed{{SEED}}_all/backup_to_laptop.sh SUITE_ID`.
   It copies with SCP and compares file paths and sizes against the workstation.
3. Check the laptop copy before removing the suite folder on the workstation.

## Local validation

`run_case.py --device cpu --smoke` runs one labeled CPU case. It samples up to four
real windows per client and per test class, for up to three rounds. Smoke runs are
excluded from benchmark coverage.
