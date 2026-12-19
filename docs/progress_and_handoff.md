# DACN PROJECT: PROGRESS REPORT & STATE HANDOFF

**Project Title:** Federated Continual Learning for Heterogeneous IDS in IoV  
**Current Milestone:** Gate M3 Dual-Dataset Federated Learning Benchmark (Completed)  
**Last Updated:** September 27, 2026

---

## 1. Executive Summary & Status

We have completed the data engineering, temporal integrity audits, and centralized baseline evaluations across both target IoV datasets. 

Recently, the benchmark setup was upgraded from an initial resource-constrained, bufferless mode ($W=1$) to an **unconstrained, full-capability configuration ($W=32$)**, allowing all three architectures (`StandardMLP`, `Standard1DCNN`, `StandardGRU`) to operate at their maximum standard potential without artificial hardware bottlenecks.

---

## 2. Dataset Pipeline & Integrity State

### A. CIC-IoV2024 (In-Vehicle CAN Bus Intrusion Detection)
- **Data Architecture:** 6 attack sessions (`DoS`, `GAS`, `RPM`, `SPEED`, `STEERING_WHEEL`, `BENIGN`).
- **Splitting Strategy:** Per-session chronological 80/20 non-shuffled slice implemented in `src/data/data_pipeline.py`.
- **Partitions:** 
  - Train split: $1,126,572$ rows across 6 session files (`ciciov2024_train.csv`).
  - Test split: $281,647$ rows across 6 session files (`ciciov2024_test.csv`).
- **Features:** 8 payload bytes (`DATA_0` to `DATA_7`), `DLC`, normalized by $255.0$. `fillna(0)` applied.
- **Audit:** Passed independent split audit (`src/data/audit_split.py`) with zero leakage and strictly disjoint timestamps.

### B. Trust-IoV (V2X Relational Trust & Interaction Security)
- **Data Architecture:** Restitched global chronological timeline across `Part 1.xlsx` and `Part 2.xlsx`.
- **Splitting Strategy:** Chronological split at $t = 38.725\,\text{s}$ via `src/data/trust_iov_pipeline.py`.
- **Partitions:**
  - Train split: $157,063$ rows ($80\%$).
  - Test split: $39,266$ rows ($20\%$).
- **Taxonomy:** 4-class multiclass mapping based on vehicle roles (*Wang et al., 2026*):
  - `BENIGN`: $35,413$ test samples ($90.19\%$).
  - `ON_OFF`: $1,567$ test samples ($3.99\%$).
  - `ON_OFF_SELF_PROMOTING`: $1,726$ test samples ($4.40\%$).
  - `OPPORTUNISTIC`: $560$ test samples ($1.43\%$).

---

## 3. Benchmark Iterations & Results

### Iteration 1: Bufferless Benchmark ($W=1$, Point-in-Time)
- **CIC-IoV2024 Results ($281,647$ Test Samples):**
  - All 3 models (`StandardMLP`, `Standard1DCNN`, `StandardGRU`) reached identical convergence metrics:
    - **Accuracy:** $0.9468$ | **Macro-F1:** $0.6911$ | **Micro P/R/F1:** $0.9468$.
    - **Root Cause:** At $W=1$, 1D-CNN (with $k=1$) and GRU (with $t=1$) collapse into feedforward networks. Without temporal frequency context, single CAN frames for `RPM` and `SPEED` are numerically indistinguishable from benign sensor readings, causing all models to converge to the same Bayes optimal boundary.
- **Trust-IoV Results ($39,266$ Test Samples):**
  - **Standard1DCNN (Top Model):** Accuracy: **$0.9968$** | Macro-F1: **$0.9807$** | Micro P/R/F1: **$0.9968$**.
  - **StandardMLP:** Accuracy: $0.9899$ | Macro-F1: $0.9399$ | Micro P/R/F1: $0.9899$.
  - **StandardGRU:** Accuracy: $0.9889$ | Macro-F1: $0.9264$ | Micro P/R/F1: $0.9889$.
- **Generated Artifacts for Submission:**
  - LaTeX Tables: [`docs/benchmark_tables.tex`](file:///c:/Users/vanqu/Hoc_tap/DACN/docs/benchmark_tables.tex) (includes all required metrics: Acc, Macro P/R/F1, Micro P/R/F1, and Confusion Matrices for all models).
  - Excel Report: [`Centralized_Baseline_Benchmark_Results.xlsx`](file:///c:/Users/vanqu/Hoc_tap/DACN/Centralized_Baseline_Benchmark_Results.xlsx).

---

### Iteration 2: Unconstrained Benchmark ($W=32$, Full Theoretical Capability)
To unleash the full capabilities of all three models under the assumption of **zero hardware/resource limitations**:
1. **`Config.window_size = 32` (Default):** Sequence length of 32 frames gives temporal models the necessary receptive field to capture frequency spikes and impossible sensor jumps (resolving RPM/SPEED ambiguity).
2. **`StandardMLP` Upgraded:** Now supports flattened temporal sequence inputs ($32 \times 8 = 256$ features) with expanded capacity ($512 \to 256 \to 128 \to 64 \to C$), auto-flattening inputs in `forward()`.
3. **`Standard1DCNN` Standardized:** 3 Conv1D blocks ($k=3$, channels $64 \to 128 \to 256$, MaxPool1D $2\times$, AdaptiveAvgPool1D).
4. **`StandardGRU` Standardized:** 2-layer GRU ($128$ hidden units) unrolled over all 32 time steps.
5. **Dataloaders:** Harmonized in `build_dataloaders()` to evaluate all models on identical sequence splits (`train_stride=4`, `test_stride=1` dense evaluation).
6. **Notebook Execution Fix:** Replaced `parse_args()` with `parse_known_args()` in `baseline_centralized_v3.py` to prevent Kaggle/Jupyter IPython kernel argument collisions.

---

### Iteration 3: Feature & Representation Interventions (Addressing Instructor Feedback)
Based on direct supervisor/instructor review regarding low `SPEED` recall on CIC-IoV2024 and mutual confusion between `ON_OFF` and `ON_OFF_SELF_PROMOTING` on Trust-IoV:
1. **Diagnosis 1 — Why `SPEED` Had 0% Recall in CIC-IoV2024:**
   - Raw CAN bus frames contain the Arbitration ID (`ID`): `0x158` (SPEED), `0x1DC` (RPM), `0x201` (GAS), `0x123` (DoS), `0x80` (STEERING_WHEEL), and diverse IDs for `BENIGN`.
   - The original pipeline only extracted `DATA_0` to `DATA_7`, discarding the Arbitration ID.
   - Without the signal identity, high-frequency bursts of `SPEED` spoofing were indistinguishable from `DoS` flooding, resulting in 100% of test `SPEED` frames ($4,960$ frames) being misclassified as `DoS`.
   - **Intervention:** Extracted and normalized `CAN_ID = int(ID, 16) / 2047.0` $\in [0.0, 1.0]$ in [`src/data/data_pipeline.py`](file:///c:/Users/vanqu/Hoc_tap/DACN/src/data/data_pipeline.py) and updated [`src/models/baseline_centralized_v3.py`](file:///c:/Users/vanqu/Hoc_tap/DACN/src/models/baseline_centralized_v3.py) to consume 9 features (`CAN_ID` + 8 bytes).
2. **Diagnosis 2 — Trust-IoV `ON_OFF` vs. `SELF_PROMOTING` Confusion:**
   - Both classes alternate between honest and malicious behavior. `SELF_PROMOTING` specifically colludes to elevate allied trust scores.
   - Slicing temporal windows ($W=32$) over the globally sorted V2X transaction timeline without per-vehicle grouping creates cross-entity mixing.
   - **Intervention:** Point-in-time ($W=1$, transaction-level) evaluation provides discrete assessment, previously achieving $99.68\%$ Accuracy and $>96\%$ F1 across all classes.
3. **Supervisor Alignment:** Validated the premise that centralized baseline performance acts as the empirical upper bound for Federated Learning ($\mathcal{L}_{\text{Centralized}} \ge \mathcal{L}_{\text{FL}}$).

---

## 4. Current Codebase Structure

```
c:/Users/vanqu/Hoc_tap/DACN/
├── docs/
│   ├── benchmark_tables.tex        # Finalized LaTeX tables (with all Micro & Confusion Matrices)
│   ├── literature_matrix.md        # Literature survey of FL & CL in IoV
│   ├── problem_formulation.md      # Thesis mathematical & architectural problem formulation
│   ├── progress_and_handoff.md     # This comprehensive status and handoff document
│   └── terminology.md              # Project-wide terminology and metric definitions
├── src/
│   ├── data/
│   │   ├── audit_split.py          # CIC-IoV2024 80/20 non-leakage verification suite
│   │   ├── audit_trust_iov.py      # Trust-IoV temporal split & class audit suite
│   │   ├── data_pipeline.py        # CIC-IoV2024 preprocessing & chronological slicing
│   │   └── trust_iov_pipeline.py   # Trust-IoV timeline restitching & preprocessing
│   └── models/
│       ├── baseline_centralized_v2.py # Legacy tier-constrained baseline
│       ├── baseline_centralized_v3.py # Active unconstrained baseline (W=32 & W=1 capable)
│       └── visualize_baselines.py     # Performance plotting utilities
├── Centralized_Baseline_Benchmark_Results.xlsx # Multi-sheet formatted Excel benchmark
├── pack_src.py                     # POSIX forward-slash zip packer for Kaggle deployment
└── CONTEXT_HANDOFF.md              # High-level state handoff at workspace root
```

---

## 5. Gate M3: Dual-Dataset Federated Non-IID Benchmark (Completed & Verified)

### A. Execution & Setup
- **Environments:** Kaggle GPU T4/P100 execution, runtime ~32 minutes (1,928 seconds), zero local training.
- **Datasets Evaluated:**
  1. **CIC-IoV2024 (In-Vehicle CAN Bus):** $281,558$ dense test sequence windows ($W=16$, test stride $1$, train stride $4$), $K=10$ vehicle clients, $R=10$ communication rounds, $E=1$ local epoch/round.
  2. **Trust-IoV (Inter-Vehicle V2X):** $39,251$ dense test sequence windows ($W=16$, test stride $1$, train stride $2$), $K=10$ vehicle clients, $R=30$ communication rounds, $E=1$ local epoch/round.
- **Partition Scenarios Evaluated:**
  - IID (Uniform sample & class distribution)
  - Dirichlet $\text{Dir}(\alpha=1.0)$ (Mild label skew)
  - Dirichlet $\text{Dir}(\alpha=0.5)$ (Standard moderate label skew)
  - Dirichlet $\text{Dir}(\alpha=0.1)$ (Extreme label & quantity skew, missing classes)

---

### B. Empirical Benchmark Summary

#### 1. CIC-IoV2024 Benchmark Matrix ($281,558$ Test Windows, $R=10, E=1$)
| Architecture | Centralized (M1 Bound) | FedAvg IID | $\text{Dir}(\alpha=1.0)$ | $\text{Dir}(\alpha=0.5)$ | $\text{Dir}(\alpha=0.1)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`StandardMLP`** (~134k params) | **1.0000** (Acc 100.0%) | 0.9154 (Acc 98.59%) | 0.9154 (Acc 98.59%) | 0.9154 (Acc 98.59%) | **0.7833** (Acc 96.11%) |
| **`Standard1DCNN`** (~160k params) | **1.0000** (Acc 100.0%) | 0.9154 (Acc 98.59%) | **0.9437** (Acc 96.91%) | 0.9154 (Acc 98.59%) | **0.7833** (Acc 96.11%) |
| **`StandardGRU`** (~147k params) | **1.0000** (Acc 100.0%) | 0.9154 (Acc 98.59%) | 0.9154 (Acc 98.59%) | 0.9154 (Acc 98.59%) | **0.7611** (Acc 96.11%) |

#### 2. Trust-IoV Benchmark Matrix ($39,251$ Test Windows, $R=30, E=1$)
| Architecture | Centralized (M1 Bound) | FedAvg IID | $\text{Dir}(\alpha=1.0)$ | $\text{Dir}(\alpha=0.5)$ | $\text{Dir}(\alpha=0.1)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Standard1DCNN`** (~159k params) | 0.9145 (Acc 98.48%) | 0.5955 (Acc 90.98%) | **0.6292** (Acc 91.52%) | **0.5952** (Acc 93.13%) | 0.3956 (Acc 93.29%) |
| **`StandardMLP`** (~129k params) | 0.9086 (Acc 98.34%) | 0.5858 (Acc 90.63%) | 0.5992 (Acc 90.97%) | 0.5075 (Acc 89.27%) | **0.4146** (Acc 92.77%) |
| **`StandardGRU`** (~146k params) | **0.9264** (Acc 98.57%) | 0.5449 (Acc 91.87%) | 0.5367 (Acc 93.08%) | 0.5711 (Acc 93.04%) | 0.3949 (Acc 92.24%) |

---

### C. Scientific Diagnostics & Thesis Motivation
1. **Domain Disparity (Physical CAN vs. Social V2X):**
   - For in-vehicle CAN bus (CIC-IoV2024), physical sensor streams are stable enough that FedAvg sustains high performance ($\text{Macro-F1} = 0.9154$) down to $\alpha=0.5$, failing only at extreme missing-class Non-IID ($\alpha=0.1$, where RPM recall collapses to $0\%$).
   - For inter-vehicle V2X trust interactions (Trust-IoV), parameter averaging collapses dramatically: Macro-F1 plunges from centralized upper bounds ($\approx 0.91$--$0.93$) down to $\approx 0.54$--$0.63$ even in IID mode, and crashes to $<0.42$ at $\alpha=0.1$.
2. **Missing-Class Pathology:**
   - Under $\alpha=0.1$, global accuracy remains misleadingly high ($>92\%$) because the majority BENIGN class ($90.19\%$) is retained, while critical minority attack classes (`ON_OFF` and `OPPORTUNISTIC`) suffer **0.00% recall**.
3. **Defense Rationale for Month 4 (Prototype Sharing / `HC-FedIoV`):**
   - This empirical divergence provides the scientific bedrock for the thesis: direct weight averaging ($\text{FedAvg}$) cannot handle sparse, non-overlapping behavioral interaction spaces. It directly motivates replacing parameter averaging with **Heterogeneous Semantic Prototype Collaboration (`FedProto` / `HC-FedIoV`)** in Month 4.

---

## 6. Next Strategic Milestones
- **Gate M4 (Month 4: Model Heterogeneity & Semantic Prototypes / HC-FedIoV):**
  - Implement shared prototype representation space ($d=64$) across heterogeneous backbones (`StandardMLP`, `Standard1DCNN`, `StandardGRU`).
  - Eliminate parameter aggregation dependency ($M_i \neq M_j$), resolving the V2X parameter collapse observed in Gate M3.
- **Gate M2 (Month 2: Continual IDS Stream & Catastrophic Forgetting):**
  - Construct local task stream ($T_0 \to T_4$).
  - Measure naive fine-tuning forgetting matrix, Average Accuracy (AA), Backward Transfer (BWT).
  - Implement Replay buffer + Knowledge Distillation (LwF) to satisfy Gate M2.
