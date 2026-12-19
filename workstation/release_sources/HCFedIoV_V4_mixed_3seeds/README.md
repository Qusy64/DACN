# HC-FedIoV V4 mixed-fleet workstation suite

This package runs the 18 approved mixed-fleet cases for HC-FedIoV V4.

- **Fleet:** 100 clients. The ordered architecture assignment is the same across datasets, Dirichlet splits and seeds 42, 1042 and 2042.
- **Rounds:** 10 for CIC-IoV2024, 30 for Trust-IoV.
- **Fixed protocol:** the same data, partitions and test split as every other method. Every client trains one full local epoch over all of its windows in every round; nothing in V4 skips clients, rounds or training windows. Only the FL method differs.
- **Seed cases:** each starts with fresh weights and writes to its own output directory.
- **Package layout:** mirrors `HCFedIoV_V3_mixed_3seeds` and `FedProto_mixed_3seeds` file for file. Only the method module, the method settings, the method labels and the extra columns in the round-by-round workbook sheet differ.
- **Older versions:** the V1, V2 and V3 packages and their results are unchanged.

## Method

V4 keeps the V2 training rule and the V3 auxiliary rule and compression unchanged, drops the V3 deployment EMA, and adds two changes that move work from the vehicles to the server.

### Kept from V2

- **A. Architecture-group averaging.**
  - Clients that share a backbone average their full model state every round (FedAvg inside a group).
  - Client weights are equal, as in FedNH, not proportional to data size.
  - Groups never exchange weights with each other.
- **B. Shared normalized class anchors (FedNH, Dai et al., AAAI 2023).**
  - All architectures train with cosine logits `s * normalize(z) @ A^T` on the 128-d `extract_features` output.
  - After each round, A moves toward the support-weighted mean of the clients' normalized class prototypes, with s = 30 and rho = 0.9.
  - Prototypes come from both the group models and the auxiliary model.
- **C. FedNH local optimizer.** Fresh SGD each round:
  - lr 0.01 with decay 0.99 per round;
  - momentum 0.9 and weight decay 1e-5;
  - gradient-norm clipping at 10;
  - one local epoch.
- **D. Class-balanced cross-entropy.** Effective-number weights with beta = 0.999 over local classes.
- **E. Shared auxiliary model.**
  - Every client also trains one StandardMLP with the same loss and anchors.
  - The server averages it over all clients.
  - A client predicts with `(1 - w) * group logits + w * auxiliary logits`, with w = 0.5.

### Kept from V3

1. **Self-configuring auxiliary model.** E is active only when the registered fleet has two or more architecture groups. A younger auxiliary model ramps its weight linearly over `aux_ramp_rounds` = 5; in this fixed fleet all models have the same age, so the ramp is **not exercised or validated** here.
2. **Compressed communication in both directions.**
   - Clients send the delta between their trained state and the global state. The server sends the delta between the new and the previous global state.
   - Every floating tensor is quantized to symmetric INT8 (per-row scales for tensors with two or more dimensions). From round 2, those tensors keep only their top 10% entries by magnitude; round 1 is dense INT8.
   - Error feedback on every client (per model family) and on the server. The server stores the decoded global state as the canonical model.
   - Integer buffers are sent raw. Prototypes, class statistics, anchors and calibrated heads stay FP32.
   - Sources: Seide et al. 2014; Stich et al., NeurIPS 2018; Karimireddy et al., ICML 2019; Sattler et al., IEEE TNNLS 2020.

### New in V4

3. **No deployment EMA.** Every client deploys the latest decoded global models. In V3 the EMA helped some homogeneous cases and caused collapses in others (for example GRU CIC K=10 alpha = 0.01, seed 42: 0.595 without EMA, 0.032 with it).
4. **Subsampled prototype pass.**
   - Every client still trains on all of its windows. Only the eval-mode pass after training that measures class prototypes reads a class-stratified random subset: per class c with n_c windows, max(ceil(0.25 * n_c), min(n_c, 32)) windows, so rare classes are measured on all their windows.
   - The subset is redrawn each round from a generator seeded by (seed, round, client), independent of the training RNG.
   - The uploaded class supports are the full local counts n_c, so the anchor and calibration weights do not change.
   - In single-thread CPU measurements the full pass took 21-29% of a client round; the subset cuts the client round by 14-19%.
5. **Server-side classifier calibration (CCVR, Luo et al., NeurIPS 2021, diagonal covariance).**
   - In the same pass each client also measures, per class, the norm of the mean normalized feature and the diagonal variance of the normalized features, and uploads them: 129 FP32 values per class and model.
   - After aggregation the server fits one inference head (W, b) per model family (each architecture group and the auxiliary model). It draws 1000 virtual features per class from the support-weighted mixture of the clients' Gaussians N(norm * prototype, diag(var)), projects them to the unit sphere and fits `s * x @ W^T + b` with cross-entropy: W starts at the anchors, b at 0, 100 Adam steps at lr 1e-3. The generator is seeded by seed + 99991.
   - The server broadcasts the heads and every client deploys its group's head and the auxiliary head. Local training keeps using the anchors, so the head never changes what clients train.
   - Vehicle cost: a few extra arithmetic operations in the prototype pass and a bias add at inference. Server cost: one small fit per family per round.

Replay, distillation, the drift controller, FedRS, server optimizers and partial participation are not part of V4.

### Evaluation scopes

- **Headline (`fleet`, `backbones`).**
  - After server aggregation, each client deploys its group model with its group's calibrated head, fused with the auxiliary model and the auxiliary head.
  - Fleet metrics average the 100 client scores.
- **`diagnostic_anchor_head`.** The same global models and fusion on the shared anchors, every round: V4 without calibration. Report it next to the headline.
- **`diagnostic_group_model_only` and `diagnostic_shared_aux_only`.** The group models alone and the auxiliary model alone, with their calibrated heads.
- **`diagnostic_private_local`.** Final round only: each client's locally trained models before compression and aggregation, on the anchors.

### Fairness and comparability notes

- **Compression and calibration are generic techniques.** Any weight-sharing or prototype method can use them. When comparing with baselines that send FP32, attribute the byte reduction to compression; attribute the gap between the headline and `diagnostic_anchor_head` to calibration.
- **FedNH does not support mixed fleets.** V4 borrows FedNH's anchor and optimizer rules but is not FedNH.
- **Design history.** V4 was selected after seeing V3 seed-42 test results. The settings of changes 4 and 5 were fixed before the validation screen and not tuned on it. The screen used training-derived validation data, capped client data (128 windows per client in the mixed fleet) and mostly one seed. There, calibration raised Macro-F1 in 9 of 11 cells (mean +0.13 with the subsampled pass) and lowered it in one (CIC MLP K=100 alpha = 0.01, seed 2042: 0.731 to 0.617). Gains on full data may be smaller. Confirmation rests on these full runs.

### Settings (`suite.json`, block `hcfediov_v4`)

| Item | Value | Basis |
|---|---|---|
| Anchor dimension, scale s, anchor EMA rho | 128, 30, 0.9 | V2 (FedNH) |
| lr, decay, momentum, weight decay, clip | 0.01, 0.99, 0.9, 1e-5, 10 | V2 (FedNH) |
| CB beta | 0.999 | V2 |
| Auxiliary model, logit weight | StandardMLP, 0.5 | V2 |
| Auxiliary rule: minimum groups, ramp rounds | 2, 5 | V3 rule; ramp not exercised here |
| Compression | INT8 + top-10%, error feedback, both directions, 1 dense INT8 warm-up round | V3 |
| Prototype pass: fraction, minimum per class | 0.25, 32 | V4, fixed a priori |
| Calibration: samples per class, Adam steps, lr, seed offset | 1000, 100, 1e-3, 99991 | V4, fixed a priori |
| Local epochs | 1 | Protocol |

### Shared benchmark choices

These are unchanged from FedProto, V1, V2 and V3:

- The canonical 16-frame windows and the fixed K=100 index maps.
- Batches of 512 windows for the five existing backbone groups and 64 for DAGSNet; the auxiliary MLP uses 512. Incomplete batches are retained, and BatchNorm uses its running statistics for singleton batches.
- Evaluation batches of 512 windows.

The 4 CSVs and 6 maps are byte-identical to the FedProto package.

### Outputs and payload convention

**`results.json`** stores, by round:
- the headline and diagnostic scopes, and all client scores;
- `aux_active` and the per-group `aux_fusion_weights`;
- the mean upload and download bytes per client;
- the mean client timings `client_train_s_mean` (sum of the three parts below), `client_local_training_s_mean`, `client_prototype_pass_s_mean` and `client_compression_s_mean`, plus `server_aggregation_s` and `server_calibration_s`;
- per-client cost records:
  - `upload_model_bytes`, `upload_prototype_bytes` and `upload_statistics_bytes`;
  - `download_model_bytes` and `download_head_bytes`;
  - FP32-equivalent model bytes for both directions;
  - local steps, trained windows, prototype-pass windows, learning rate and the timings.

Client timings exclude the final-round diagnostic evaluation. The final round also stores all client confusion matrices.

**Byte counts:**
- Upload: the compressed group-model delta, the compressed auxiliary delta, FP32 prototypes with a class ID and a support count per class, and the FP32 class statistics.
- Download: the compressed group delta, the compressed auxiliary delta, the FP32 anchor matrix and the two FP32 calibrated heads (group and auxiliary).
- Distributing the identical initial models before round 1 is not counted, as in V2 and V3.

**Checkpoints:**
- `round_XX.pt` holds every round's global states (group and auxiliary), the anchors, the calibrated heads and the metrics.
- `server_state_latest.pt` holds the trajectory, model ages, server error-feedback memory and the Torch and calibration RNG states.
- `client_residuals_latest.pt` holds the 100 clients' error-feedback memory, about 100 model copies. It is needed only to resume an unfinished case and is deleted when the case completes.

**Workbooks:** the round-by-round sheet adds anchor-head Macro-F1 to every row, and server aggregation and calibration time, mean client compute, training and prototype-pass time, and mean upload and download MB to fleet rows.

## Stage on the workstation

From the project parent directory:
1. Verify `HCFedIoV_V4_mixed_3seeds.zip.sha256` with `sha256sum -c`.
2. Unpack the ZIP into a fresh directory.
3. Use the existing Python environment in `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/HCFedIoV_V4_mixed_3seeds
bash submit.sh --dry-run
```

The preflight checks the 18-case plan, file hashes and pinned environment. The intended job performs the CUDA preflight. The script requests one `small` `1g.18gb` MIG slice, four CPUs, 16 GiB host RAM and 48 hours by default.

**Expected runtime and storage:**
- V2 took about 4.2 hours for all 18 cases. V4 evaluates the same number of scopes per round as V3, reads a quarter of the windows in the prototype pass and adds a server calibration of a few seconds per round. The expected total is well under 10 hours. CUDA runtime is unmeasured.
- Expect about 6 to 7 GB of output, similar to V3. While a case runs, its client error-feedback file adds a few hundred MB.
- Check project usage against the 60 GB limit before submitting.

**REAL SUBMISSION**, after approving resources and respecting the one-hour interval and account limits:
- Run `bash submit.sh` to queue one 18-case job.
- Use the returned job ID with `squeue` and `sacct`.
- Inspect the run directory's `slurm.out`, `slurm.err`, `status.json` and `coverage.json`.

If a previous job ended early, `bash submit.sh --resume <run_id>` is a **REAL SUBMISSION** for the same suite.
- It skips completed cases and restores the latest round checkpoint of the interrupted case, including all error-feedback memory and the calibration RNG.
- Use the original package.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory> --pilot-rounds 3
```

The CPU pilot uses up to four real training windows per client and up to four held-out windows per class, for three rounds in all 18 cases. Three rounds exercise the dense INT8 warm-up and the top-k rounds. The pilot's files are separate from workstation results and are labeled as a pilot.
