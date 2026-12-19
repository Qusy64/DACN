# HC-FedIoV V3 mixed-fleet workstation suite

This package runs the 18 approved mixed-fleet cases for HC-FedIoV V3.

- **Fleet:** 100 clients. The ordered architecture assignment is the same across datasets, Dirichlet splits and seeds 42, 1042 and 2042.
- **Rounds:** 10 for CIC-IoV2024, 30 for Trust-IoV.
- **Seed cases:** each starts with fresh weights and writes to its own output directory.
- **Package layout:** mirrors `HCFedIoV_V2_mixed_3seeds` and `FedProto_mixed_3seeds` file for file. Only the method module, the method settings, the method labels and two extra columns in the round-by-round workbook sheet differ.
- **Older versions:** the V1 and V2 packages and their results are unchanged.

## Method

V3 keeps the V2 training rule unchanged and adds three things.

### Kept from V2

- **A. Architecture-group averaging.**
  - Clients that share a backbone average their full model state every round (FedAvg inside a group).
  - Client weights are equal, as in FedNH, not proportional to data size.
  - Groups never exchange weights with each other.
- **B. Shared normalized class anchors (FedNH, Dai et al., AAAI 2023).**
  - All architectures predict with cosine logits `s * normalize(z) @ A^T` on the 128-d `extract_features` output.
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

### New in V3

1. **Self-configuring auxiliary model.**
   - The server must know each registered client's backbone in order to send it the right group model. E is active only when the registered fleet has two or more architecture groups.
   - With one group there is no cross-group gap to bridge. Validation showed that the auxiliary model harms a homogeneous fleet through the shared anchors: CIC MLP K=100, alpha = 0.01 went from 0.649 to 0.402 mean Macro-F1 over 3 seeds.
   - If the auxiliary model is younger than a client's group model, w ramps linearly to 0.5 over `aux_ramp_rounds` = 5 trained rounds. This happens when a fleet becomes mixed during deployment.
   - In this fixed fleet all models have the same age, so w = 0.5 every round. The ramp is implemented but **not exercised or validated** here; 5 is an unvalidated design value.
   - Departure of an architecture (deregistration) is part of the rule, but the fixed fleet never exercises it.
2. **Compressed communication in both directions.**
   - Clients send the delta between their trained state and the global state. The server sends the delta between the new and the previous global state.
   - Every floating tensor is quantized to symmetric INT8: per-row scales for tensors with two or more dimensions, one scale otherwise.
   - From round 2, tensors with two or more dimensions keep only their top 10% entries by magnitude. The index cost is the smaller of a bitmask and a 32-bit index list. Round 1 is dense INT8.
   - Error feedback: each client keeps, per model family, the part of its delta that compression dropped and adds it to the next delta. The server does the same for the broadcast.
   - The server stores the decoded global state as the canonical model, so server and clients hold identical weights.
   - Integer buffers are sent raw. Prototypes and anchors stay FP32.
   - Sources: Seide et al. 2014; Stich et al., NeurIPS 2018; Karimireddy et al., ICML 2019; Sattler et al., IEEE TNNLS 2020.
3. **Deployment EMA.**
   - Every client keeps an exponential moving average, decay 0.5, of the global states it receives and deploys it.
   - Every client receives the same global states, so the EMA costs no communication. It costs one extra model copy of memory.
   - Training always restarts from the raw decoded global state. BatchNorm statistics are averaged like weights, and integer buffers follow the latest state.

Replay, distillation, the drift controller, FedRS and server optimizers (FedAvgM, FedAdam) are not part of V3. Client optimizer changes and other class-balance settings were also tested on validation and are not part of V3.

### Evaluation scopes

- **Headline (`fleet`, `backbones`).**
  - After server aggregation, each client deploys the EMA of its group model fused with the EMA of the auxiliary model, on the current anchors.
  - Fleet metrics average the 100 client scores.
- **`diagnostic_raw_global`.** The same fusion on the raw (non-EMA) global states, every round. Report it next to the headline.
- **`diagnostic_group_model_only` and `diagnostic_shared_aux_only`.** The EMA group models alone and the EMA auxiliary model alone.
- **`diagnostic_private_local`.** Final round only: each client's locally trained models before compression and aggregation.

### Fairness and comparability notes

- **Compression and the EMA are generic techniques.** Any weight-sharing method can use them. When comparing with baselines that send FP32 and deploy the raw global model, attribute the byte reduction to compression and any stability gain to the EMA. Use the `diagnostic_raw_global` scope and the FP32-equivalent byte fields.
- **FedNH does not support mixed fleets.** V3 borrows FedNH's anchor and optimizer rules but is not FedNH.
- **Design history.** V3 was designed after seeing V2 seed-42 test results. Its settings were chosen on training-derived validation data across about 40 local variants. Confirmation rests on all three seeds.

### Settings (`suite.json`, block `hcfediov_v3`)

| Item | Value | Basis |
|---|---|---|
| Anchor dimension, scale s, anchor EMA rho | 128, 30, 0.9 | V2 (FedNH) |
| lr, decay, momentum, weight decay, clip | 0.01, 0.99, 0.9, 1e-5, 10 | V2 (FedNH) |
| CB beta | 0.999 | V2 |
| Auxiliary model, logit weight | StandardMLP, 0.5 | V2 |
| Auxiliary rule: minimum groups, ramp rounds | 2, 5 | V3 rule; ramp not exercised here |
| Compression | INT8 + top-10%, error feedback, both directions, 1 dense INT8 warm-up round | V3 validation |
| Deployment EMA decay | 0.5 | V3 validation (0.7 lagged on 10-round CIC runs) |
| Local epochs | 1 | Protocol |

### Shared benchmark choices

These are unchanged from FedProto, V1 and V2:

- The canonical 16-frame windows and the fixed K=100 index maps.
- Batches of 512 windows for the five existing backbone groups and 64 for DAGSNet; the auxiliary MLP uses 512. Incomplete batches are retained, and BatchNorm uses its running statistics for singleton batches.
- Evaluation batches of 512 windows.

The 4 CSVs and 6 maps are byte-identical to the FedProto package.

### Outputs and payload convention

**`results.json`** stores, by round:
- the headline and diagnostic scopes, and all client scores;
- `aux_active` and the per-group `aux_fusion_weights`;
- the mean upload and download bytes per client;
- per-client cost records:
  - `upload_model_bytes` and `upload_prototype_bytes`;
  - `download_model_bytes`;
  - FP32-equivalent model bytes for both directions;
  - local steps, windows, learning rate and training time.

It also stores evaluation and server time. The final round also stores all client confusion matrices.

**Byte counts:**
- Upload: the compressed group-model delta, the compressed auxiliary delta and FP32 prototypes, with a class ID and a support count per class.
- Download: the compressed group delta, the compressed auxiliary delta and the FP32 anchor matrix.
- Distributing the identical initial models before round 1 is not counted, as in V2.

**Checkpoints:**
- `round_XX.pt` holds every round's raw global states (group and auxiliary), the anchors and the metrics. The deployed EMA follows exactly from these with `ema_update`.
- `server_state_latest.pt` holds the trajectory, the deployed EMA states, model ages, server error-feedback memory and the Torch RNG state.
- `client_residuals_latest.pt` holds the 100 clients' error-feedback memory, about 100 model copies. It is needed only to resume an unfinished case and is deleted when the case completes.

**Workbooks:** the round-by-round sheet adds three fleet-row columns: raw global Macro-F1, mean upload MB and mean download MB.

## Stage on the workstation

From the project parent directory:
1. Verify `HCFedIoV_V3_mixed_3seeds.zip.sha256` with `sha256sum -c`.
2. Unpack the ZIP into a fresh directory.
3. Use the existing Python environment in `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/HCFedIoV_V3_mixed_3seeds
bash submit.sh --dry-run
```

The preflight checks the 18-case plan, file hashes and pinned environment. The intended job performs the CUDA preflight. The script requests one `small` `1g.18gb` MIG slice, four CPUs, 16 GiB host RAM and 48 hours by default.

**Expected runtime and storage:**
- V2 took about 4.2 hours for all 18 cases.
- V3 evaluates one more scope per round (the raw global) and compresses about 200 states per round. The expected total is well under 10 hours. CUDA runtime is unmeasured.
- Expect about 6 to 7 GB of output, similar to V2. While a case runs, its client error-feedback file adds a few hundred MB.
- Check project usage against the 60 GB limit before submitting.

**REAL SUBMISSION**, after approving resources and respecting the one-hour interval and account limits:
- Run `bash submit.sh` to queue one 18-case job.
- Use the returned job ID with `squeue` and `sacct`.
- Inspect the run directory's `slurm.out`, `slurm.err`, `status.json` and `coverage.json`.

If a previous job ended early, `bash submit.sh --resume <run_id>` is a **REAL SUBMISSION** for the same suite.
- It skips completed cases and restores the latest round checkpoint of the interrupted case, including all error-feedback memory.
- Use the original package.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory> --pilot-rounds 3
```

The CPU pilot uses up to four real training windows per client and up to four held-out windows per class, for three rounds in all 18 cases. Three rounds exercise the dense INT8 warm-up and the top-k rounds. The pilot's files are separate from workstation results and are labeled as a pilot.
