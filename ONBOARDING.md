# DACN onboarding guide (state on 2026-12-20)

This guide is for a new member of the research group. It describes the research
problem, both datasets, how data reaches each vehicle, the experimental protocol for
homogeneous and mixed fleets, the methods compared, the method we are improving, the
open problems, and what is running now. Code and documents are in the Git repository;
data comes as a separate package (section 14). Model checkpoints are not shared (too large).

## Contents

1. The research problem
2. Datasets
3. The Trust-IoV labelling problem
4. Data pipeline: from published files to model windows
5. Distributing data to vehicles (Dirichlet partitions)
6. Experimental protocol
7. Methods compared
8. HC-FedIoV, the method we are improving
9. Results so far
10. Open problems
11. What is running now
12. Reading order and folder map
13. Getting your own access
14. Code, data and what is not shared

---

## 1. The research problem

DACN studies **federated learning for intrusion and misbehaviour detection in the
Internet of Vehicles (IoV)**. Each vehicle (a *client*) trains a detector on its own
traffic. A server combines what the vehicles learn without collecting their data.

Two difficulties drive the work:

- **Label skew (non-IID data).** Vehicles see very different class mixes. Many hold
  only one or two classes. We control the skew with a Dirichlet split at three
  concentration values (alpha): 0.01 (extreme), 0.1 (strong) and 0.5 (milder).
- **Model heterogeneity.** In a *homogeneous* fleet every vehicle uses the same
  architecture. In a *mixed* fleet vehicles use different architectures, so their
  weights cannot simply be averaged.

We compare published federated methods with our own method, **HC-FedIoV**, on two
datasets and both fleet types. The long-term goal in the 10-month plan is federated
*continual* learning. The current benchmarks measure static non-IID learning only.

## 2. Datasets

### 2.1 CIC-IoV2024 (in-vehicle CAN bus)

- Source: Canadian Institute for Cybersecurity. Six separate captures, one per class,
  each published in binary, decimal and hexadecimal form. We use hexadecimal.
- Task: six classes, BENIGN, DoS, GAS, RPM, SPEED, STEERING_WHEEL (the last four are
  spoofing attacks).
- Model input: the 8 payload bytes `DATA_0` to `DATA_7`, decoded to decimal and
  divided by 255. Missing bytes are intentional in DoS (empty packets) and become 0.
- Size after our split:

| Class | Training rows | Test rows |
| --- | ---: | ---: |
| BENIGN | 978,989 | 244,748 |
| DoS | 59,730 | 14,933 |
| RPM | 43,919 | 10,981 |
| SPEED | 19,960 | 4,991 |
| STEERING_WHEEL | 15,981 | 3,996 |
| GAS | 7,992 | 1,999 |
| **Total** | **1,126,571** | **281,648** |

- Characteristics: very large, strongly imbalanced (87% BENIGN), and each class comes
  from its own capture, so there is no shared clock between classes. The attack
  classes are easy to separate once a model has seen them. The difficulty in the
  federated setting is that a vehicle without a class forgets it.

### 2.2 Trust-IoV (vehicle-to-vehicle trust reports)

- Source: Wang, Mahmood and Wang (2025), "Trust-IoV: An Open Benchmark Dataset for
  Trust Management in the Internet of Vehicles". A simulated urban scenario in
  Shenzhen. Part 1 holds interactions of benign vehicles; Part 2 holds interactions of
  malicious vehicles. Both share one simulation clock (Interaction Time 0.702 to 49.69).
- Each row is one *Trustor* vehicle's evaluation of one *Trustee* vehicle at one
  time: Experience, Frequency and Timeliness of Interaction, Quality of Received
  Message, Total Trust, plus the flags `MaliciousVehicle` and `IsAttacking`.
- Task: four classes, BENIGN, ON_OFF, OPPORTUNISTIC, SELF_PROMOTING (attack
  behaviours of the reporting vehicle).
- Model input (current rule): the 5 behaviour features above. Trustor and Trustee
  are metadata only (section 3).
- Size after our split (first 80% of the timeline for training, last 20% for test):

| Class | Training rows | Test rows |
| --- | ---: | ---: |
| BENIGN | 139,714 | 35,413 |
| SELF_PROMOTING | 7,872 | 1,726 |
| ON_OFF | 6,129 | 1,567 |
| OPPORTUNISTIC | 3,348 | 560 |
| **Total** | **157,063** | **39,266** |

- Characteristics: small, imbalanced (89% BENIGN), and all classes interleave on one
  timeline. There are only **22 reporting vehicles** in training (8 benign: IDs 0 to 7;
  14 malicious: IDs 80 to 92 and 94) and 86 evaluated vehicles. The test period
  (Interaction Time 38.725 to 49.69) has 19 reporting vehicles, all of which also
  appear in training. Vehicles 89 and 92 (OPPORTUNISTIC) do not appear in the test period.

## 3. The Trust-IoV labelling problem

The four labels are assigned **per reporting vehicle, not per row**. The rule
(`centralized_train_src/data/trust_iov_pipeline.py`, following the dataset authors):

| Label | Rule |
| --- | --- |
| BENIGN | `MaliciousVehicle == "No"` |
| ON_OFF | malicious Trustor in {81, 82, 83, 85, 87} |
| SELF_PROMOTING | malicious Trustor in {80, 84, 86} |
| OPPORTUNISTIC | malicious Trustor in {88, 89, 90, 91, 92, 94} |

This has consequences that every member must keep in mind:

1. **Every row of a vehicle carries the same label.** In training, each Trustor has
   exactly one label.
2. **Many attack-labelled rows show no attack.** The share of rows with
   `IsAttacking == "Yes"` per malicious vehicle is 60 to 81% for ON_OFF, 43 to 77%
   for SELF_PROMOTING, and **0% for every OPPORTUNISTIC vehicle**. An ON_OFF vehicle
   is "off" part of the time, but its rows are still labelled ON_OFF.
3. **Identity is a shortcut.** Because the label is a function of the Trustor ID, a
   model that sees the ID can look the answer up. Earlier Trust-IoV results used 7
   features including Trustor and Trustee; they are historical. The current rule: IDs
   are used only to group reports into episodes and to build the labels, and never
   enter a model, a generator or the scoring. A local check confirmed that permuting
   the IDs leaves inputs, labels and generator statistics unchanged.
4. **No unseen-vehicle evaluation yet.** All 19 test Trustors appear in training, so
   no result shows generalization to vehicles never seen in training.
5. **The original centralized result (above 0.9 Macro-F1) is not comparable.** It used
   engineered features (Reciprocal_Praise, Consensus_Discrepancy) that depend on the
   Trustee mean and can act as indirect identity features.

An alternative binary task (label = the per-row `IsAttacking` flag) was explored with
HC-FedIoV V4 (`HPC_Backups/HCFedIoV_V4_binary_*`). The four-class task remains the
primary benchmark.

## 4. Data pipeline: from published files to model windows

If a result looks wrong, go back through these stages in order.

**Stage 1. Published datasets** (`Dataset_original/`)

- `CICIoV2024.tar.xz`, with `CICIoV2024/README.pdf` and `CICIoV2024_website.docx`.
- `Trust-based-IoV-dataset-v1.0.0.zip`, with `Trust-IoV-dataset/README.md` and the
  authors' figures.
- `raw_iov_datasets.zip`: the raw files our pipelines read (six hexadecimal CIC
  captures and the two Trust-IoV workbooks).
- Cite both dataset papers in any report. We have not confirmed redistribution terms
  beyond the research group; keep these archives inside the group.

**Stage 2. Cleaning and the train/test split** (`centralized_train_src/data/`)

- CIC-IoV2024, `data_pipeline.py`:
  - each capture is processed separately;
  - missing DLC and payload bytes become 0 with `fillna(0)` before hexadecimal
    decoding; rows are never dropped;
  - bytes are decoded to decimal and divided by 255;
  - the first 80% of each capture is training data and the last 20% is test data,
    with no shuffling;
  - captures are concatenated in the order steering, GAS, RPM, benign, speed, DoS.
    The order matters for byte-level reproduction.
- Trust-IoV, `trust_iov_pipeline.py`:
  - both workbooks are merged into one timeline sorted by Interaction Time, Trustor
    and Trustee;
  - the first 80% is training data and the last 20% is test data, with no shuffling;
  - labels follow section 3.
- Output: `ciciov2024_{train,test}.csv` and `trust_iov_{train,test}.csv`, frozen in
  `workstation/HCFedIoV_V4Gen_3seeds/data/processed/`. The per-capture CIC files are
  omitted because they are reproducible. `Data_Clients/processed/split_manifest.json`
  records the split.
- Scalers and other transforms are fitted on training data only.

**Stage 3. Distributing data to vehicles**: section 5.

**Stage 4. Windows**

- A window is 16 consecutive rows. Its label is the class of the last row. All
  architectures receive the same `[batch, 16, features]` window.
- CIC-IoV2024: training stride 4, test stride 1, batch 512 (DAGSNet 64).
- Trust-IoV, current: training and test stride 1, batch 64 (157,048 training windows,
  39,251 test windows). Historical Trust-IoV runs used training stride 2 and batch 512.
- Window construction lives in each runner, for example
  `workstation/HCFedIoV_V4Gen_3seeds/src/benchmark.py`.

## 5. Distributing data to vehicles (Dirichlet partitions)

### 5.1 Client-wise Dirichlet procedure (both datasets)

Source: the partitioner cell of `l-u-dataset-chia-client.ipynb`, copied verbatim to
`Data_Clients/federated_partitions/provenance/partitioner_original.py`.

1. Each vehicle k draws a class preference vector q_k ~ Dirichlet(alpha, ..., alpha).
2. For each class, the preferences are normalized over vehicles and give the share of
   that class each vehicle receives.
3. The rows of each class are shuffled and split by those shares (largest-remainder
   rounding, so every row has exactly one owner).
4. Each vehicle's rows are sorted back into chronological order.
5. A safety net moves rows from the largest vehicle to any vehicle with fewer than 16
   rows (it never fired for the current maps).

Small alpha means each vehicle prefers few classes. **The partition seed is fixed at
42.** The training seeds (42, 1042, 2042) change model initialization and training
randomness only; every seed uses the same maps.

### 5.2 CIC-IoV2024: row partition

The procedure above is applied to training rows. Maps for 10, 100 and 500 vehicles
at the three alphas are in `Data_Clients/federated_partitions/ciciov/`, with audits and
class-distribution plots. The provenance README records byte-for-byte regeneration.

### 5.3 Trust-IoV: episode partition (current, since 2026-12-18)

The historical row partition (`Data_Clients/federated_partitions/trustiov/`) gave each
vehicle scattered rows, so a vehicle's 16-row window joined reports far apart in time.
Every Trust-IoV experiment now uses the **episode partition**:

- Windows are built on the global training timeline (stride 1).
- **Episodes** group windows: an attack episode is a run of windows whose last row
  comes from the same Trustor at consecutive timestamps, at most 3 timestamps long; a
  benign episode is a block of 3 consecutive timestamps. This gives 5,100 episodes
  covering all 157,048 windows; each episode has a single label.
- Whole episodes are distributed with the same client-wise Dirichlet procedure
  (seed 42), so each window belongs to exactly one vehicle. Windows of different
  vehicles may overlap in source rows (about 48,800 rows), modelling monitoring
  stations with intersecting coverage.
- Builder: `hpc/templates/hcfediov_v4_gen/build_episode_maps.py`
  (functions in `scratch/hcfediov_v2/harness.py`).
- Maps: 100 vehicles in `workstation/HCFedIoV_V4Gen_3seeds/data/federated_partitions/trustiov/k100/client_windows_*.json`;
  10 vehicles in `federated_train_src/kaggle_fedcd_trust/data/federated_partitions/trustiov/k10/`.

Skew of the Trust-IoV episode maps:

| Vehicles | alpha | Vehicles holding a single class | Windows per vehicle (min / median / max) |
| ---: | ---: | ---: | --- |
| 100 | 0.01 | 88 | 103 / 282 / 6,511 |
| 100 | 0.1 | 18 | 154 / 524 / 4,801 |
| 100 | 0.5 | 0 | 129 / 1,170 / 5,293 |
| 10 | 0.01 | 6 | |
| 10 | 0.1 | 0 | |
| 10 | 0.5 | 0 | |

Always state the partition (row or episode) when reporting a Trust-IoV number. Mixed
fleets of 500 vehicles on Trust-IoV still have only row maps; their episode maps do
not exist yet.

### 5.4 Server proxy data (FedCD, FedKD)

Some methods need unlabelled data on the server. Historical row-partition proxies are
in `Data_Clients/federated_partitions_proxy/`. For the Trust-IoV episode rerun of
FedCD, a contiguous 5% block of each vehicle's windows becomes server proxy data
(`proxy_split_*.json`); vehicles keep the other 95%.

## 6. Experimental protocol

These settings are mandatory and identical for every method. **Only the federated
learning method changes between experiments.**

| Setting | CIC-IoV2024 | Trust-IoV |
| --- | --- | --- |
| Rounds (final round reported) | 10 | 30 |
| Classes | 6 | 4 |
| Input window | 16 x 8 | 16 x 5 |
| Training / test stride | 4 / 1 | 1 / 1 (episode partition) |
| Local batch | 512 (DAGSNet 64) | 64 |
| Partition | Row, client-wise Dirichlet, seed 42 | Episode, client-wise Dirichlet, seed 42 |

Common rules:

- Alphas 0.01, 0.1, 0.5. Training seeds 42, 1042, 2042.
- Every vehicle participates and trains a full local pass over its data every round.
  No shortcuts.
- No row shuffling before windowing; scalers fitted on training data only;
  evaluation with `model.eval()` and `torch.no_grad()` on the official test split.
- **Score: Macro-F1 at the final round**, never the best round. Also report accuracy,
  per-class precision, recall and F1, the confusion matrix, and the round-by-round
  trajectory (number of decreasing rounds, largest drop).
- **Cost** has three parts reported together: communication (bytes up and down per
  vehicle per round), client computation and server computation (analytic operation
  counts and measured seconds). Current priority: Trust-IoV scores first, cost later.
- Write pass or fail criteria **before** running and never relax them. Negative
  results are reported.

### 6.1 Backbones

| Backbone | Parameters, Trust-IoV (5 features) | Parameters, CIC-IoV2024 | Notes |
| --- | ---: | ---: | --- |
| StandardMLP | 121K | 134K | Flattens the window (16 x F inputs) |
| Standard1DCNN | 159K | 160K | Convolution over time |
| StandardGRU | 145K | 147K | Recurrent |
| DAGSNet | 187K | 187K | From Khan et al., 2025 |
| EXLSTM | 86K | 88K | Extended LSTM |
| LightweightBERT | 3.20M | 3.20M | Small transformer |

Counts were measured from the V4Gen release backbones. The counts in CLAUDE.md refer to
the historical 7-feature Trust-IoV input.

### 6.2 Homogeneous fleets

- Every vehicle uses the same backbone. Each of the six backbones is run separately.
- Fleet sizes: **10 and 100 vehicles**.
- Cases per method and dataset: 6 backbones x 2 fleet sizes x 3 alphas x 3 seeds = 108.

### 6.3 Mixed fleets

- Fleet sizes: **100 and 500 vehicles**, fixed assignment by zero-based vehicle ID.

| Backbone | 100 vehicles | 500 vehicles |
| --- | --- | --- |
| StandardMLP | 0-15 | 0-79 |
| Standard1DCNN | 16-31 | 80-159 |
| StandardGRU | 32-47 | 160-239 |
| LightweightBERT | 48-63 | 240-319 |
| EXLSTM | 64-79 | 320-399 |
| DAGSNet | 80-99 | 400-499 |

- Each vehicle keeps its own backbone and classifier head; the 128-dimensional
  representation is the shared contract.
- Every vehicle's predictor is evaluated on the common test set. Fleet Macro-F1 is the
  mean of the vehicles' scores. Also report per-backbone scores.
- Cases per method, dataset and fleet size: 3 alphas x 3 seeds = 9 (18 per fleet size
  over both datasets).

## 7. Methods compared

### 7.1 Homogeneous fleets: 10 published methods

The homogeneous benchmark compares HC-FedIoV with **10 methods**, each run with all
three seeds: FedNH, FedTGP, FedCD, FedSA, FedMRL, FedPLVM, FedLSA, CAFedCL, MP-FedCL,
TFL.

Other notebooks in `federated_train_src/Src/` are not part of this comparison:

- FedAvg and FedProto are canonical reference notebooks (the code template the other
  notebooks follow). FedProto is also one of the mixed-fleet methods (section 7.2).
- FPL and FedPCL are on hold until the group lead decides. Their folders in
  `federated_train_src/Report/` come from older seed-42 runs only.

- Notebooks: `federated_train_src/Src/<method>.ipynb`. Authors' reference code, where
  used: `federated_train_src/<method>/`.
- Implementation audits (paper versus our code, IoV-specific settings):
  `reports/audits/`.
- Results: seed 42 in `federated_train_src/Report/`; seeds 1042 and 2042 in
  `HPC_Backups/<method>_seed1042_all/` and `_seed2042_all/`.
- **Important:** these baseline results use the historical Trust-IoV setup (row
  partition, 7 features including IDs, stride 2). They are being rerun on the episode
  partition with the 5 behaviour features, one method at a time, starting with FedCD.
  CIC-IoV2024 results are unaffected.

### 7.2 Mixed fleets: 5 published methods

FedProto, FedTGP, FedSA, FedMRL, FedKD, chosen because they support different
architectures across vehicles.

- 100 vehicles: `HPC_Backups/<method>_mixed_3seeds/` (FedMRL in `_mixed_3seeds_r2`).
- 500 vehicles: `HPC_Backups/<method>_mixed_k500_3seeds/` for FedProto, FedTGP, FedSA
  and FedMRL. The FedKD 500-vehicle package exists as `workstation/releases/FedKD_mixed_k500_3seeds.zip`
  (not in the repository), but its results are not in the backups.
- The same Trust-IoV caveat applies: historical row partition and 7 features.

## 8. HC-FedIoV, the method we are improving

Each version is kept as a reference; never overwrite an earlier release.

| Version | Main idea | Where |
| --- | --- | --- |
| V1 | Prototype-based: vehicles upload class-mean embeddings and class counts; the server averages prototypes; class-balanced loss, local replay, distillation from the previous round, cosine prototype alignment | `HCFEDIOV_IMPROVEMENT_HANDOFF.md`, `HPC_Backups/HCFedIoV_*` |
| V2, V3 | Improvements for mixed fleets, stability and lower communication | `AGENTS.md` progress log, `HPC_Backups/HCFedIoV_V2_*`, `_V3_*` |
| V4 (calibrated) | FedNH-style base, class-balanced loss, int8 top-10% compression both ways, calibrated server classifier head, prototype pass on 25% of windows; mixed fleets add group averaging and a shared auxiliary model | `HPC_Backups/HCFedIoV_V4_*` |
| V4 binary | V4 on the binary `IsAttacking` label | `HPC_Backups/HCFedIoV_V4_binary_*` |
| V4E | V4 on the Trust-IoV episode partition | `HPC_Backups/HCFedIoV_V4E_*` |
| **V4Gen (current)** | V4 plus a class-conditional Gaussian input generator | `workstation/HCFedIoV_V4Gen_3seeds/` |

**V4Gen in detail.** Each vehicle computes, once, the mean and covariance of its
flattened training windows for every class it holds. The server combines them into
one Gaussian per class and sends them back. Each round, vehicles also train on
synthetic windows of classes they do not hold, so they stop forgetting those classes.
It is inspired by FedGen but works in input space.

- Every V4Gen experiment is a **pair**: a control arm (V4 without the generator) and a
  generator arm, with identical data, maps and seeds.
- Privacy caveat: class means and covariances reveal more than model weights alone,
  and there is no formal privacy guarantee. This must be stated in any report.
- Release criteria: `workstation/HCFedIoV_V4Gen_3seeds/CRITERIA.md`. Run record:
  `docs/run_handoffs/HCFedIoV_V4Gen_3seeds.md`.
- Research harness for quick local experiments: `scratch/hcfediov_v2/harness.py`.
  Each numbered tier has a criteria file, job list, report script and results.

## 9. Results so far

Most evidence for V4Gen is **single-seed**.

- **Trust-IoV, behaviour-only local pilot** (100 StandardMLP vehicles, alpha 0.01,
  seed 42, episode partition, validation split): final Macro-F1 **0.2031 without the
  generator, 0.6335 with it**. Recall with the generator: BENIGN 0.97, ON_OFF 0.62,
  OPPORTUNISTIC 0.62, SELF_PROMOTING 0.55.
- **CIC-IoV2024, first Kaggle pair** (10 StandardMLP vehicles, alpha 0.01, seed 42):
  final Macro-F1 **0.416 without the generator, 0.915 with it**. Without the
  generator the model peaks at round 4 (0.793), then forgets DoS and STEERING_WHEEL
  completely. With it, the score is stable from round 6. About 36% of RPM windows are
  still predicted as SPEED. Client computation rose from about 0.49 to 0.77 seconds per
  round; per-round traffic is unchanged.
- **Targets set by the group for Trust-IoV:** Macro-F1 at least 0.65 at alpha 0.1 and
  0.5; at alpha 0.01, just above 0.5 is acceptable if the other two are high.
- Historical comparison (row partition, 7 features): HC-FedIoV V1 was well below FedNH
  on homogeneous fleets, which led to V4. See `HCFEDIOV_IMPROVEMENT_HANDOFF.md`.

## 10. Open problems

1. **Trust-IoV scores.** Without identifiers and with per-vehicle labels (section 3),
   Trust-IoV is hard. Pooling all vehicles' data with the V4 recipe (an upper bound for
   federated training) gave about 0.72 to 0.81 Macro-F1 in earlier tiers. That
   historical ceiling used 7 features and must be re-measured with 5.
2. **Forgetting under extreme skew** (alpha 0.01): without the generator, models
   collapse onto the classes each vehicle holds.
3. **Replication of V4Gen:** seeds 1042 and 2042, all alphas, all backbones, both fleet
   sizes and mixed fleets. One local tier showed the Trust-IoV score *rising* as skew
   grows, which suggests the shared class Gaussians carry much of the signal; this
   needs checking.
4. **Fair baselines on Trust-IoV:** rerun all published methods on the episode
   partition with 5 features.
5. **RPM and SPEED confusion** on CIC-IoV2024.
6. **Generalization to unseen vehicles** (vehicle-held-out evaluation) is untested.
7. **Cost analysis** (communication plus client and server computation) is deferred
   until scores are acceptable.
8. **Continual learning** (temporal streams, forgetting over time) is not yet measured.

## 11. What is running now

| Where | What | State on 2026-12-20 |
| --- | --- | --- |
| Kaggle (automated) | V4Gen CIC-IoV2024, 252 cases: homogeneous 10 and 100 vehicles (all 6 backbones, both arms), then mixed 100 and 500 | First pair finished |
| Kaggle (automated) | V4Gen Trust-IoV, 36 cases: homogeneous 100 StandardMLP (both arms), then mixed 100 | First case finished |
| Kaggle (browser) | FedCD on Trust-IoV, episode partition, homogeneous 10 and 100 vehicles | Prepared (`federated_train_src/Src/FedCD_TrustIoV_Episode_Browser.ipynb`), not yet run |
| University workstation | V4Gen release, Trust-IoV homogeneous campaign (18 cases) | Last seen pending in the queue |

Kaggle sessions are limited to 12 hours and about 30 GPU hours per account per week;
the automated controllers split long cases into segments and resume from checkpoints.
See `skills/dacn-kaggle-notebook/` and each package's README.

## 12. Reading order and folder map

Reading order:

1. This file.
2. `skills/DACN-PROTOCOL.md`, `skills/README.md`, `skills/RUN-HANDOFF.md`.
3. `docs/problem_formulation.md`, `docs/terminology.md`, `docs/literature_matrix.md`.
4. `HCFEDIOV_IMPROVEMENT_HANDOFF.md`, then `TRUST_IOV_HANDOFF_2026-12-18.md`.
5. `docs/run_handoffs/HCFedIoV_V4Gen_3seeds.md` and
   `workstation/HCFedIoV_V4Gen_3seeds/CRITERIA.md`.
6. `AGENTS.md`: rules at the top, then search the progress log as needed (it is long).
7. `Huong_dan_10_thang_Federated_Continual_IoV_IDS.docx`: background only. Methods and
   deliverables are decided by the group lead and the instructor.

Note: section 3 of `CLAUDE.md` describes the historical Trust-IoV inputs (7 features,
stride 2). This guide and `TRUST_IOV_HANDOFF_2026-12-18.md` supersede it.

| Path | Contents |
| --- | --- |
| `Dataset_original/` | Published dataset archives and READMEs |
| `Data_Clients/` | Row-partition maps (10, 100, 500 vehicles), proxy splits, audits, provenance |
| `centralized_train_src/` | Data pipelines and centralized baselines |
| `federated_train_src/Src/` | One notebook per method, V4Gen and FedCD episode notebooks |
| `federated_train_src/<method>/` | Authors' reference code |
| `federated_train_src/kaggle_*` | Automated Kaggle controllers |
| `federated_train_src/Report/` | Seed-42 result workbooks of the published methods |
| `workstation/HCFedIoV_V4Gen_3seeds/` | Frozen V4Gen release with data and maps |
| `hpc/` | Workstation package builders and templates |
| `scratch/hcfediov_v2/` | Local research harness and tier experiments |
| `HPC_Backups/` | Result workbooks of finished campaigns |
| `reports/` | Implementation audits and figures |
| `docs/` | Problem statement, terminology, literature, tables, run handoffs |
| `skills/` | Workflows: Kaggle runs, run audits, workstation packages |
| `Paper/README.md` | Reading list (get PDFs from the publishers) |

## 13. Getting your own access

Neither the repository nor the data package contains credentials. Ask the group lead for:

- **Kaggle:** your own account and API token. Never use or store another member's
  token (`skills/dacn-kaggle-notebook/references/team-operations.md`).
- **University workstation:** your own account from the administrators. Shared
  accounts make it easy to cancel someone else's job. Jobs request the 72-hour maximum.
- **University VPN:** your own profile.
- **AI coding agents:** `AGENTS.md`, `CLAUDE.md` and `GEMINI.md` are their
  instructions. Start the agent at the workspace root. Never share agent conversation
  histories: they can contain credentials.

## 14. Code, data and what is not shared

- **Code, documents and result workbooks** are in the Git repository
  (https://github.com/Qusy64/DACN). The repository is public. `.gitignore` is an
  allowlist: only the listed folders and file types are tracked.
- **Data** (published dataset archives, frozen processed CSV files and all partition
  maps) is distributed separately as `DACN_data_<date>.zip`, because one file exceeds
  GitHub's 100 MB limit and redistribution terms are unconfirmed. Extract it at the
  repository root; paths are preserved. `DATA_MANIFEST.txt` inside lists the SHA-256 of
  every file. `make_data_package.py` rebuilds it.
- **Never shared:** credentials (VPN profiles, workstation `private.env.sh`, Kaggle
  tokens, SSH keys), agent conversation histories and raw prompt files, model
  checkpoints, run logs, Python environments and caches, and campaigns still in
  progress (their state files contain other members' account names).
- **Left out as duplicates or reproducible:** extracted copies of the original archives,
  per-capture CIC intermediate files, Kaggle upload copies. Paper PDFs are left out
  for copyright.

Because the repository is public, never commit credentials or other members' account
names. Check `git status` before every commit.
