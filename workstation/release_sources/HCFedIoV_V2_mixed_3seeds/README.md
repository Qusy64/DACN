# HC-FedIoV V2 mixed-fleet workstation suite

This package runs the 18 approved mixed-fleet cases for the HC-FedIoV V2 candidate.
The fleet has 100 clients, with the same ordered architecture assignment across
datasets, Dirichlet splits, and seeds 42, 1042, and 2042. CIC-IoV2024 uses 10 rounds
and Trust-IoV uses 30. Every seed case starts with fresh weights and its own output
directory. The package mirrors `HCFedIoV_mixed_3seeds` (V1) and
`FedProto_mixed_3seeds` file for file. Only the method module, the method settings,
and method labels differ. The V1 package and its results are unchanged.

## Method

V2 keeps the HC-FedIoV goal: one federated IDS for heterogeneous vehicle ECUs whose
local data miss classes and are small. V1 trained private models that exchanged
only prototypes. Under strong label skew those private models could not learn the
classes they never saw, and the fleet collapsed (K=100, alpha = 0.01). V2 replaces
that training rule with mechanisms chosen on training-derived validation data
(`scratch/hcfediov_v2`, Stage 1, seed 42). Every addition was ablated there.

- **A. Architecture-group averaging.** Clients that share a backbone average their
  full model state every round, with equal client weights (FedAvg inside a group).
  Groups never exchange weights with each other.
- **B. Shared normalized class anchors.** All architectures predict with cosine
  logits `s * normalize(z) @ A^T` on the 128-dimensional `extract_features` output.
  The anchor matrix A starts as seeded orthonormal rows. After each round it moves
  toward the support-weighted mean of the clients' normalized class prototypes:
  `A_c <- normalize(rho * A_c + (1 - rho) * normalize(mean_c))`. This anchor rule
  and the scale s = 30, rho = 0.9 come from FedNH (Dai et al., AAAI 2023). Classes
  with no support in a round keep their anchor. The backbone's own linear head is
  unused.
- **C. FedNH local optimizer.** Fresh SGD each round: lr 0.01 with decay 0.99 per
  round, momentum 0.9, weight decay 1e-5, gradient-norm clipping at 10, one local
  epoch.
- **D. Class-balanced cross-entropy.** Same as V1 Section 3.5: effective-number
  weights `w_c = (1 - beta)/(1 - beta^{n_c})` over local classes, beta = 0.999,
  normalized to sum to the number of local classes.
- **E. Shared auxiliary model (mixed fleets only).** Every client also trains one
  StandardMLP with the same loss and anchors. The server averages it over all 100
  clients. A group whose clients lack a class can still learn it through this
  model. A client predicts with `0.5 * group logits + 0.5 * auxiliary logits`. The
  shared-model idea is adapted from FedKD and FedMRL; this is not either method.

Replay, distillation, the drift controller, prototype alignment and FedRS were
tested in Stage 1 and are not part of V2.

### Evaluation scopes

- **Headline (`fleet`, `backbones`).** After server aggregation, each client deploys
  its group model fused with the auxiliary model. Clients in one group therefore
  share a predictor. Fleet metrics average the 100 client scores, so each group
  counts in proportion to its client count.
- **`diagnostic_group_model_only`.** Group models without the auxiliary model, each
  round.
- **`diagnostic_shared_aux_only`.** The auxiliary model alone, each round.
- **`diagnostic_private_local`.** Final round only: each client's locally trained
  models before aggregation.

### Fairness and comparability notes

- Group averaging shares weights inside an architecture group. FedProto, FedTGP and
  FedSA share no weights. Communication is therefore much larger than for those
  methods (see the cost records); the cost comparison is reported separately.
- FedNH does not support mixed fleets. V2 borrows its anchor and optimizer rules
  but is not FedNH.

### Settings

| Item | Value | Basis |
|---|---|---|
| Anchor dimension | 128 | Existing `extract_features` width (V1 d) |
| Logit scale s, anchor EMA rho | 30, 0.9 | FedNH defaults in the benchmark FedNH package |
| lr, decay, momentum, weight decay, clip | 0.01, 0.99, 0.9, 1e-5, 10 | FedNH benchmark package |
| CB beta | 0.999 | V1 |
| Auxiliary model, logit weight | StandardMLP, 0.5 | Stage 1 validation |
| Local epochs | 1 | Protocol |

### Shared benchmark choices

These are unchanged from FedProto and V1:
- The canonical 16-frame windows and the fixed K=100 index maps.
- Batches of 512 windows for the five existing backbone groups and 64 for DAGSNet;
  the auxiliary MLP uses 512. Incomplete batches are retained, and BatchNorm uses
  its running statistics for singleton batches.
- Evaluation batches of 512 windows.

The 4 CSVs and 6 maps are byte-identical to the FedProto package.

### Outputs and payload convention

- `results.json` stores, by round: headline and diagnostic scopes, all client
  scores, per-client cost records (upload and download bytes, local steps, windows,
  learning rate, training time), and evaluation and server time. The final round
  also stores all client confusion matrices.
- Protocol byte counts use raw tensors. Upload: the trained group-model state, the
  auxiliary state, and FP32 prototypes with a class ID and support per class.
  Download: the aggregated group state, the auxiliary state and the anchor matrix.
- Checkpoints: every server round (group states, auxiliary state, anchors, metrics)
  and one `server_state_latest.pt` per case with the trajectory and Torch RNG state
  needed to resume from the last completed round. Client models need no storage,
  because every client restarts each round from its group state.

## Stage on the workstation

From the project parent directory, verify `HCFedIoV_V2_mixed_3seeds.zip.sha256`
with `sha256sum -c` and unpack the ZIP into a fresh directory. Use the existing
Python environment in `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/HCFedIoV_V2_mixed_3seeds
bash submit.sh --dry-run
```

The preflight checks the 18-case plan, file hashes, and pinned environment. The
intended job performs the CUDA preflight. The script requests one `small` `1g.18gb`
MIG slice, four CPUs, 16 GiB host RAM, and 48 hours by default.

V1 evaluated 100 private models per round. V2 evaluates 6 group models, each fused
with the auxiliary model, plus the two diagnostic scopes, and evaluates 100 local
models only at the final round. Training adds one MLP per client. CUDA runtime is
unmeasured; it is expected to be well below V1's. Leave room for about 2 GiB of
output and check project usage against the 60 GB limit before submitting.

**REAL SUBMISSION**, after approving resources and respecting the one-hour interval
and account limits. Run `bash submit.sh` to queue one 18-case job. Use the returned
job ID with `squeue` and `sacct`, and inspect the run directory's `slurm.out`,
`slurm.err`, `status.json`, and `coverage.json`.

If a previous job ended early, `bash submit.sh --resume <run_id>` is a **REAL
SUBMISSION** for the same suite. It skips completed cases and restores the latest
round checkpoint of the interrupted case. Use the original package.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory> --pilot-rounds 2
```

The CPU pilot uses up to four real training windows per client and up to four
held-out windows per class, for two rounds in all 18 cases. The pilot's files are
separate from workstation results and are labeled as a pilot.
