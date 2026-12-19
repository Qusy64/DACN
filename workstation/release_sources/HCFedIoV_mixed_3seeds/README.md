# HC-FedIoV V1 mixed-fleet workstation suite

This package runs the 18 approved mixed-fleet cases for the proposed HC-FedIoV V1.
The fleet has 100 clients, with the same ordered architecture assignment across
datasets, Dirichlet splits, and seeds 42, 1042, and 2042. CIC-IoV2024 uses 10 rounds
and Trust-IoV uses 30. Every seed case starts with fresh weights and its own output
directory. The package mirrors `FedProto_mixed_3seeds` file for file. Only the
method module, the method settings, and method labels differ.

## Method and benchmark choices

The method specification is `Huong_dan_10_thang_Federated_Continual_IoV_IDS.docx`:
Sections 2.1 to 2.3, 3.1 to 3.9, and Algorithm 1. One communication round is one
Algorithm 1 step t. Each client keeps its private backbone, projection, and
classifier. It exchanges only class prototypes and class supports, never weights.

- **Local IDS (2.1).** Each existing backbone's `extract_features` gives the
  128-dimensional shared semantic space. The document recommends d = 128 as the
  starting value. `model.head` is the classifier g_i.
- **Drift controller (3.7).**
  - Drift is computed as `d_{i,c} = 1 - cos(p_{i,c}^{t-1}, p_{i,c}^{t-2})` and
    `d_i = sum_c w_c d_{i,c}`. It uses the client's two most recent uploaded prototype
    sets, with weights w_c equal to the local window share of each class.
  - The data are static and the local model does not change between rounds. A
    prototype measured before training would therefore always equal the previous
    upload, and drift would always be 0. The two latest uploads are the only
    "current versus historical" pair that is not degenerate.
  - Rounds 1 and 2 have no history and use the Medium level.
  - The level sets local epochs and the replay ratio, as shown in the table below.
- **Local objective (3.6).** The loss is
  `L_i = L_CB + lambda_R L_replay + lambda_K L_KD + lambda_P L_proto`.
  - `L_CB` (3.5) is cross-entropy weighted by effective-number class weights
    `w_c = (1 - beta)/(1 - beta^{n_c})`. The weights cover the client's local classes
    and are normalized to sum to the number of local classes, following Cui et al.
    (CVPR 2019), the reference for this loss.
  - `L_replay` is cross-entropy on a replay minibatch sampled with replacement from
    the local memory.
  - `L_KD = KL(q_old || q_new)` (3.3) uses softmax outputs on the current and
    replay windows. The teacher is the client's own model from the end of the
    previous round, frozen in eval mode.
  - `L_proto = sum_c (1 - cos(p_{i,c}, P_c^G))` (3.4) is class-level. p_{i,c} is
    the minibatch mean of class c features, for classes present in both the
    minibatch and the latest global prototypes. Section 3.4 states the squared L2
    form and allows cosine distance in its place. The user selected cosine on
    2026-12-02, after the squared L2 form diverged (see below).
  - Round 1 has no teacher, memory, or global prototypes, so it trains with
    `L_CB` alone.
- **Local memory (3.2).** After training, the client selects a random
  class-balanced set of at most B windows from its own data, using the seeded Torch
  RNG. Windows from minority classes are kept first. The memory stays local and is
  not uploaded.
- **Upload (Algorithm 1, step 5).** One eval-mode pass with the updated model
  computes the class means p_{i,c} and class supports n_{i,c}.
- **Server (3.8).** Aggregation is honest and support-aware:
  `P_c^G = sum_i n_{i,c} p_{i,c} / sum_i n_{i,c}`. No log compression is applied.
  The server broadcasts the global prototypes to every client.
- **Prediction.**
  - Headline metrics use the local IDS output, `argmax g_i`, on the full common
    held-out set.
  - From the same forward pass, `results.json` also records nearest-global-prototype
    predictions under `diagnostic_nearest_prototype`. These are a diagnostic only
    and do not appear in the workbooks.

### Settings the document leaves open

| Item | Value | Basis |
|---|---|---|
| d | 128 | The document's starting recommendation (2.1) |
| B (memory budget) | 200 | Middle of the document's set {100, 200, 500} (3.2) |
| lambda_R, lambda_K, lambda_P | 1, 1, 1 | Unweighted sum of the 3.6 objective |
| L_proto distance | Cosine | The alternative allowed in 3.4; squared L2 diverged |
| beta | 0.999 | Common effective-number setting; not given in the document |
| KD temperature | 1 | Literal KL of softmax outputs (3.3) |
| w_c in the drift score | Local support share | Not given |
| tau_1, tau_2 | 0.05, 0.20 | Not given |
| Epochs at Low / Medium / High drift | 1 / 1 / 2 | Normal is the protocol's one epoch; "increase" is 2 |
| Replay ratio at Low / Medium / High drift | 0.25 / 0.5 / 1.0 of the current batch | Low, normal, and increased replay (3.7) |
| Sparse or early communication | Not applied | The protocol fixes all 100 clients every round |
| Optimizer | Fresh SGD each round, lr 0.01, momentum 0.5 | Same as the FedProto package |

`local_epochs = 1` in `suite.json` is the Medium (normal) level.

### Why cosine replaces the squared L2 alignment

A laptop CPU stress test used CIC-IoV2024 alpha 0.01 with one client per backbone,
the configured batch sizes, and up to five real batches per client. With the
document's `sum_c ||p_{i,c} - P_c^G||^2` and lambda_P = 1, the largest global
prototype norm grew from 3.2 to 1,297 and then to 181,600. Training became
nonfinite in round 4.

The same run stayed finite for all 10 rounds in two other configurations:
- Without `L_proto`, the largest prototype norm stayed between 2.4 and 3.2.
- With cosine distance, it stayed between 2.3 and 3.0.

Disabling KD did not prevent the divergence.

The backbone features are unbounded. The squared L2 pull toward support-weighted
global prototypes therefore feeds back on itself, with each round's larger
features producing larger global prototypes. The squared L2 form remains
available as `proto_distance: "l2"`, and this divergence is a reportable finding
for the method. The evidence is in `scratch/hcfediov_mixed_3seeds/` on the laptop.

### Differences from the FedProto package

| | FedProto | HC-FedIoV V1 |
|---|---|---|
| Supervised loss | Plain cross-entropy | Class-balanced cross-entropy |
| Prototype alignment | Sample-level MSE to global prototypes, weight 1 | Class-level cosine distance, lambda_P = 1 |
| Server aggregation | Unweighted mean over contributing clients | Weighted by class support |
| Upload prototypes | Pre-update training-pass embeddings | Eval-mode pass with the updated model |
| Replay, KD, drift control | None | Present, as specified above |
| Prediction | Nearest global prototype | Local classifier g_i, with nearest prototype as a diagnostic |

### Shared benchmark choices

These are unchanged from FedProto:
- The canonical 16-frame windows and the fixed K=100 index maps.
- Batches of 512 windows for the five existing backbone groups and 64 for DAGSNet.
  Incomplete batches are retained, and BatchNorm uses its running statistics for
  singleton batches.
- Evaluation batches of 512 windows.

The 4 CSVs and 6 maps are byte-identical to the FedProto package. Model transfers
between devices happen outside the `torch.no_grad()` evaluation and prototype
passes. This avoids the inference-tensor BatchNorm failure seen in the first FedMRL
release.

### Outputs and payload convention

- `results.json` stores, by round:
  - All client scores and per-client cost records: drift score and level, local
    epochs, replay ratio, current, replay and KD-teacher windows, memory size, local
    steps, prototype-pass windows and time, and training and evaluation time.
  - The nearest-prototype diagnostic.
  - All final client confusion matrices.
- Protocol byte counts use raw FP32 vectors:
  - Upload: four bytes for the class ID and four for the class support per class.
  - Download: four bytes for the class ID per class.
- Each post-aggregation broadcast serves that round's evaluation and the following
  round's training. The final broadcast serves evaluation only. Transport framing
  and network timing are outside the simulator.
- Checkpoints:
  - Every server round checkpoint is kept.
  - One current private-fleet bundle is kept per case. It includes model states,
    the last two uploaded prototype sets, memory indices, and the Torch RNG state
    needed to resume from the last completed round.
  - The KD teacher is the stored end-of-round model, so it needs no extra storage.

## Stage on the workstation

From the project parent directory, verify `HCFedIoV_mixed_3seeds.zip.sha256` with
`sha256sum -c` and unpack the ZIP into a fresh directory. Use the existing Python
environment in `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/HCFedIoV_mixed_3seeds
bash submit.sh --dry-run
```

The preflight checks the 18-case plan, file hashes, and pinned environment. The
intended job performs the CUDA preflight. The script requests one `small` `1g.18gb`
MIG slice, four CPUs, 16 GiB host RAM, and 48 hours by default.

The completed FedProto, FedTGP and FedSA mixed-fleet suites spent about 90% of
each round on evaluation: about 283 s per CIC round and 40 s per Trust-IoV round.
HC-FedIoV V1 adds a teacher forward pass, replay windows, and a post-training
prototype pass. Clients at the High drift level also run a second epoch. The
suite is estimated at roughly 13 to 16 hours, but HC-FedIoV's CUDA runtime is
unmeasured. Leave room for about 5 GiB of output and check project usage against
the 60 GB limit before submitting.

**REAL SUBMISSION**, after approving resources and respecting the one-hour interval
and account limits. Run `bash submit.sh` to queue one 18-case job. Use the returned
job ID with `squeue` and `sacct`, and inspect the run directory's `slurm.out`,
`slurm.err`, `status.json`, and `coverage.json`.

If a previous job ended early, `bash submit.sh --resume <run_id>` is a **REAL
SUBMISSION** for the same suite. It skips completed cases and restores the latest
round checkpoint of the interrupted case. Use the original package. Copy the
finished suite directory, including both workbooks and checkpoints, to the laptop
and verify the backup before cleanup.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory> --pilot-rounds 3
```

The CPU pilot uses up to four real training windows per client and up to four
held-out windows per class, for three rounds in all 18 cases. Three rounds are
needed for the drift controller to leave its initial level. The pilot's files are
separate from workstation results and are labeled as a pilot.
