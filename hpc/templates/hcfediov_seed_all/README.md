# HC-FedIoV V1 workstation suite, seed {{SEED}}

This package reruns the earlier homogeneous-fleet benchmark with the proposed
HC-FedIoV V1. In each case, every client uses the same backbone. The structure,
scenarios, data and reports match the earlier `<Method>_seed<seed>_all`
suites, so results can be placed next to those methods. Only the method
differs.

## 1. Choose resources

The combined job runs StandardMLP, Standard1DCNN, StandardGRU,
LightweightBERT, EXLSTM, and DAGSNet sequentially. There are 72 cases:
CIC-IoV2024 and Trust-IoV, K=10 and K=100, and Dirichlet alphas 0.5, 0.1,
and 0.01. CIC runs 10 rounds and Trust runs 30 rounds.

The allocation requests one `small` H200 MIG slice (`1g.18gb`), four CPUs,
16 GiB of host RAM, and a 72-hour limit.

**Runtime estimate.** Like FedSA and FedTGP, HC-FedIoV evaluates every
client's private model on the shared test set every round.
- Measured 72-case durations: FedSA took 34 to 36 h, and FedTGP 28 to 30 h.
- HC-FedIoV adds a KD teacher forward pass, replay windows, and an eval-mode
  prototype pass. Clients at the High drift level also run a second epoch.
- The estimate is 40 to 55 h. HC-FedIoV's CUDA runtime is unmeasured.
- The LightweightBERT and DAGSNet K=100 cases dominate the runtime.
- If one 72-hour job is not enough, `bash submit.sh <Backbone>` submits a
  12-case job for a single backbone.

**Storage.** Allow about 10 GiB for checkpoints and reports under the 60 GB
project storage allowance.

## Method

`src/hcfediov.py` is byte-identical to the module validated in the
`HCFedIoV_mixed_3seeds` package. `hcfediov_settings.json` holds the same
settings, and the mixed package README documents each choice. In short, the
implementation follows Sections 2.1 to 3.9 and Algorithm 1 of the roadmap
document, with one communication round as step t.

- **Local loss.** Class-balanced cross-entropy (beta 0.999), plus replay
  cross-entropy from a class-balanced local memory of 200 windows.
- **KL distillation.** The teacher is the client's own model from the
  previous round.
- **Prototype alignment.** Class-level cosine distance with lambda_P = 1.
  The squared L2 form in Section 3.4 diverged in the mixed-fleet stress test,
  so the user selected cosine, which Section 3.4 allows.
- **Drift controller.** Uses the client's two latest uploaded prototype sets,
  with tau_1 = 0.05 and tau_2 = 0.20. The drift level sets 1, 1 or 2 epochs and
  a replay ratio of 0.25, 0.5 or 1.0.
- **Server.** Prototypes are aggregated with weights equal to each client's
  class support.
- **Prediction.** Headline metrics use the local classifier `argmax g_i`.
  Nearest-global-prototype metrics are stored only as a diagnostic under
  `diagnostic_nearest_prototype` in the case JSON.
- **Optimizer.** Fresh SGD each round, lr 0.01, momentum 0.5. The client batch
  is 512, or 64 for DAGSNet. Evaluation batches use 512 windows.
- **Same lr for every backbone.** FedTGP's CIC-only learning rates for EXLSTM
  and DAGSNet are not used. Every backbone and dataset uses the same HC-FedIoV
  settings.
- **Backbones.** `src/backbones.py` and `src/benchmark.py` are the canonical
  copies used by the mixed package.
- **Data.** The 4 CSVs and 12 maps (K=10 and K=100) are byte-identical to the
  earlier seed suites.

Results follow the canonical seed-suite schema:
- `results/hcfediov_benchmark_results_<model>_k<K>.json`
- One server checkpoint per round, holding the global prototypes and the
  settings.
- The latest private fleet, holding client models, the last two prototype
  uploads, and memory indices.

Per-client cost records cover drift, epochs, replay and KD windows, payload
bytes, and timings.

## 2. Prepare the script and inputs

Upload the archive and its SHA-256 sidecar from local WSL.

```bash
cd /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/releases &&
scp HCFedIoV_seed{{SEED}}_all.zip HCFedIoV_seed{{SEED}}_all.zip.sha256 \
  quyennh@hpc.uit.edu.vn:/datastore/quyennh/VanQuy/
```

In the workstation SSH shell, verify the archive and extract it into a new
directory.

```bash
cd /datastore/quyennh/VanQuy &&
sha256sum -c HCFedIoV_seed{{SEED}}_all.zip.sha256 &&
test ! -e HCFedIoV_seed{{SEED}}_all &&
unzip HCFedIoV_seed{{SEED}}_all.zip &&
cd HCFedIoV_seed{{SEED}}_all &&
source ./private.env.sh &&
"$DACN_PYTHON" tools/manage.py verify-package --root . &&
"$DACN_PYTHON" check_environment.py
```

## 3. Submit the intended job

Check `du -sh /datastore/quyennh/VanQuy` and `squeue -u "$USER"`. Observe
the one-hour interval and the account limits across projects. All seed
packages share the same submission lock, so submit them at least one hour
apart.

**REAL SUBMISSION** queues one 72-case HC-FedIoV V1 seed-{{SEED}} job on
`small` with the resource request above. Run it once from the extracted
package directory. The CUDA preflight runs inside the allocation.

```bash
bash submit.sh all
```

## 4. Monitor

Record the returned job ID, suite ID, and output directory. Use
`squeue -u "$USER"` or `scontrol show job JOB_ID`. The suite writes
`slurm.out`, `slurm.err`, `status.json`, and a log for each case.

## 5. Verify and back up the results

1. Check the final Slurm state with
   `sacct -X -j JOB_ID --format=JobID,State,ExitCode`, and inspect both logs.
   A complete suite records 72 cases in `coverage_seed{{SEED}}.json` and has
   two workbooks under `reports/`. Their sheets are `Overall`, `HC-FedIoV`,
   and `Confusion Matrix`.
2. Back up the suite. In local WSL, run
   `bash /mnt/c/Users/vanqu/Hoc_tap/DACN/workstation/HCFedIoV_seed{{SEED}}_all/backup_to_laptop.sh SUITE_ID`.
   It copies with SCP and compares file paths and sizes against the
   workstation.
3. Check the laptop copy before removing the suite folder on the workstation.

## Local validation

`run_case.py --device cpu --smoke` runs one labeled CPU case. It samples up to
four real windows per client and per test class, for up to three rounds. Smoke
runs are excluded from benchmark coverage.
