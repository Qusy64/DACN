# Federated Learning & Classifier Benchmark: Execution Plan

## 1. Objective & Scope
This document outlines the systematic, phased execution plan for evaluating selected Federated Learning (FL) methods across heterogeneous classifier backbones on in-vehicle and inter-vehicle IoV security datasets.

All experiments strictly follow the **Transcriber Principle**, maintaining 100% bit-for-bit parity with canonical baselines (`FedAvg`, `FedProto`, `FedNH`) and adhering to the **10-Stage Pre-Execution Cognitive Verification Mandate**.

---

## 2. Core Experimental Taxonomy

### 2.1 Datasets & Benchmark Configurations
| Dataset | Domain | Windowing / Slicing | Fleet Scale ($K$) | Non-IID Dirichlet ($\alpha$) | Rounds ($T$) | Target Classes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **CIC-IoV2024** | In-Vehicle CAN Bus | $W=16$, $\text{stride}=4$ (train), $\text{stride}=1$ (test) | $10, 100$ | $0.5, 0.1, 0.01$ | 10 | 6 (`BENIGN`, `DoS`, `GAS`, `RPM`, `SPEED`, `STEERING_WHEEL`) |
| **Trust-IoV** | Inter-Vehicle V2X Interaction | $W=16$, $\text{stride}=2$ (train), $\text{stride}=1$ (test) | $10, 100$ | $0.5, 0.1, 0.01$ | 30 | 4 (`BENIGN`, `ON_OFF`, `OPPORTUNISTIC`, `SELF_PROMOTING`) |

### 2.2 Evaluated Classifier Backbones
All backbone models maintain a standardized latent representation dimension ($d = 128$) and identical classification head interfaces:

#### A. Canonical Baseline Backbones (Already Established)
1. **`StandardMLP`**: Multi-layer perceptron (~134k parameters) representing baseline instantaneous/tabular mapping.
2. **`Standard1DCNN`**: 1D Convolutional network (~160k parameters) extracting spatial correlations across byte payload sequences.
3. **`StandardGRU`**: Gated Recurrent Unit (~147k parameters) modeling temporal dynamics with minimal edge parameter overhead.

#### B. Newly Selected Classifier Architectures (Instructor Finalized)
1. **`LightweightBERT`** (from *Fed-CALiBER*):
   - **Paper:** *Fed-CALiBER: Federated Lightweight BERT Intrusion Detection on CAN Bus Protocol in Autonomous Vehicle* (IEEE Access, 2025)
   - **File:** [`Paper/Fed-CALiBER.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Fed-CALiBER.pdf)
   - **Implementation:** [`centralized_train_src/models/lightweight_bert.py`](file:///c:/Users/vanqu/Hoc_tap/DACN/centralized_train_src/models/lightweight_bert.py) *(Unit-tested: ~3.20M parameters, 100% shape & gradient parity)*
   - **Architecture:** Compact 4-layer Transformer Encoder ($d_{\text{model}}=256$, 4 attention heads, $d_{\text{ff}}=1024$) with `[CLS]` sequence token pooling into a standardized $d=128$ latent projection and classification head.
2. **`VAE-EXLSTM`** (from *SIoV-IDS*):
   - **Paper:** *SIoV-IDS: SDN-enabled zero-trust framework for explainable intrusion detection in IoVs using Variational Autoencoders and EX-LSTM* (JNCA, 2026)
   - **File:** [`Paper/2026_Laghari_SIoV_IDS_CICIoV2024.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/2026_Laghari_SIoV_IDS_CICIoV2024.pdf)
   - **Architecture:** Unsupervised Variational Autoencoder (VAE) latent compression branch coupled with an Explainable bidirectional LSTM (EX-LSTM) sequential classifier.
3. **`DAGSNet`** (from *Khan et al.*):
   - **Paper:** *A secure and efficient deep learning-based intrusion detection framework for the internet of vehicles* (Nature Sci. Rep., 2025)
   - **File:** [`Paper/2025_Khan_DAGSNet_IoV_IDS.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/2025_Khan_DAGSNet_IoV_IDS.pdf)
   - **Architecture:** Multi-branch convolutional backbone concatenating 4 parallel sub-networks (DenseNet, AlexNet, GoogleNet, SqueezeNet) into a unified dense classification head.

---

### 2.3 Selected Federated Learning Methods (Instructor Finalized - Full 10 Methods)
The following 10 advanced FL algorithms are selected for benchmarking against canonical baselines across the heterogeneous classifier backbones (`LightweightBERT`, `VAE-EXLSTM`, `DAGSNet`):

1. **`FedCD` (Consolidated Distillation)**:
   - **Paper:** *FedCD: Towards Consolidated Distillation for Heterogeneous Federated Learning* (AAAI 2026)
   - **File:** [`Paper/Cac_Pp_lienquan/4. FedCD.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/4. FedCD.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/FedCD.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedCD.ipynb)
   - **Core Mechanism:** Adaptive cross-layer attention feature fusion with GMM parameter estimation and consolidated distillation (feature moment matching + soft logit KL) on a shared proxy set.

2. **`CAFedCL` (Confidence-Aware Federated Contrastive Learning)**:
   - **Paper:** *Breaking the Prototype Bias Loop: Confidence-Aware Federated Contrastive Learning for Highly Imbalanced Clients*
   - **File:** [`Paper/Cac_Pp_lienquan/CAFedCL.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/CAFedCL.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/CAFedCL.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/CAFedCL.ipynb)
   - **Core Mechanism:** Sample-wise confidence scoring and bias-correction reweighting to prevent dominant classes from corrupting prototype aggregation under severe non-IID client skew.

3. **`FedLSA` (Learnable Semantic Anchors)**:
   - **Paper:** *Beyond Federated Prototype Learning: Learnable Semantic Anchors with Hyperspherical Contrast for Domain-Skewed Data*
   - **File:** [`Paper/Cac_Pp_lienquan/2. FedLSA.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/2. FedLSA.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/FedLSA.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedLSA.ipynb)
   - **Core Mechanism:** Fixes learnable semantic anchors on a hypersphere to guide client latent feature distributions, penalizing feature variance via angular margin contrast.

4. **`FedSA` (Semantic Anchors for Prototype-based FL)**:
   - **Paper:** *FedSA: A Unified Representation Learning via Semantic Anchors for Prototype-based Federated Learning*
   - **File:** [`Paper/Cac_Pp_lienquan/FedSA.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/FedSA.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/FedSA.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedSA.ipynb)
   - **Core Mechanism:** Establishes orthogonal global semantic anchors to constrain client representation spaces, regularizing client prototype drift via hyperspherical contrastive alignment.

5. **`MP-FedCL` (Multiprototype Federated Contrastive Learning)**:
   - **Paper:** *MP-FedCL: Multiprototype Federated Contrastive Learning for Edge Intelligence* (IEEE TII, 2024)
   - **File:** [`Paper/Cac_Pp_lienquan/MP-FedCL_Multiprototype_Federated_Contrastive_Learning_for_Edge_Intelligence.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/MP-FedCL_Multiprototype_Federated_Contrastive_Learning_for_Edge_Intelligence.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/MP-FedCL.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/MP-FedCL.ipynb)
   - **Core Mechanism:** Discovers multi-modal representation clusters per class via local $k$-means/GMM to form multiple prototypes per class, capturing complex multimodal intra-class distributions across edge clients.

6. **`FedPLVM` (Taming Cross-Domain Variance in Prototype FL)**:
   - **Paper:** *Taming Cross-Domain Representation Variance in Federated Prototype Learning with Heterogeneous Data Domains* (NeurIPS 2024)
   - **File:** [`Paper/Cac_Pp_lienquan/NeurIPS-2024-taming-cross-domain-representation-variance-in-federated-prototype-learning-with-heterogeneous-data-domains-Paper-Conference.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/NeurIPS-2024-taming-cross-domain-representation-variance-in-federated-prototype-learning-with-heterogeneous-data-domains-Paper-Conference.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/FedPLVM.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedPLVM.ipynb)
   - **Core Mechanism:** Explicitly models and penalizes client prototype dispersion and domain representation variance across non-identically distributed edge domains.

7. **`FedTGP` (Trainable Global Prototypes with Adaptive Margin)**:
   - **Paper:** *FedTGP: Trainable Global Prototypes with Adaptive-Margin-Enhanced Contrastive Learning for Data and Model Heterogeneity in Federated Learning* (AAAI 2024)
   - **File:** [`Paper/Cac_Pp_lienquan/FedTGP.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/FedTGP.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/FedTGP.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedTGP.ipynb)
   - **Core Mechanism:** Server actively trains global prototypes via contrastive loss while clients train feature extractors using adaptive margin contrastive alignment with received global prototypes.

8. **`FedMRL` (Federated Matryoshka Representation Learning)**:
   - **Paper:** *Federated Model Heterogeneous Matryoshka Representation Learning*
   - **File:** [`Paper/Cac_Pp_lienquan/FedMRL.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/FedMRL.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/FedMRL.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedMRL.ipynb)
   - **Core Mechanism:** Nested multi-scale representation slicing ($d_1 < d_2 < \dots < d_m$), allowing edge vehicles to transmit smaller sub-embeddings while maintaining full capacity representation alignment on the server.

9. **`FedProto` (Federated Prototype Learning Baseline)**:
   - **Paper:** *Tackling Data Heterogeneity in Federated Learning with Class Prototypes* (AAAI 2022)
   - **File:** [`Paper/Cac_Pp_lienquan/1. FedProto.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/1. FedProto.pdf)
   - **Implementation Notebook:** [`federated_train_src/Src/FedProto.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedProto.ipynb)
   - **Core Mechanism:** Clients communicate class representation centroids rather than model weights, optimizing local MSE loss between local features and aggregated global prototypes.

10. **`Two-Layer FL` (Hierarchical Heterogeneous FL for IoV)**:
    - **Paper:** *Two-Layer Federated Learning With Heterogeneous Model Aggregation for 6G Supported Internet of Vehicles* (IEEE TVT, 2021)
    - **File:** [`Paper/Cac_Pp_lienquan/Two-Layer_Federated_Learning_With_Heterogeneous_Model_Aggregation_for_6G_Supported_Internet_of_Vehicles.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/Two-Layer_Federated_Learning_With_Heterogeneous_Model_Aggregation_for_6G_Supported_Internet_of_Vehicles.pdf)
    - **Implementation Notebook:** [`federated_train_src/Src/TwoLayerFL.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/TwoLayerFL.ipynb)
    - **Core Mechanism:** Hierarchical 2-tier aggregation (Edge RSU / Cluster-Head local aggregation $\to$ Macro Base Station global aggregation) coupled with model aggregation across heterogeneous vehicular computing tiers.

---

## 3. Step-by-Step Execution Sequence

```mermaid
flowchart TD
    Step1["Phase 1: Scope & Specification Finalization"] --> Step2["Phase 2: Mathematical Audit & Algorithm Mapping"]
    Step2 --> Step3["Phase 3: Implementation via 10-Stage Cognitive Verification"]
    Step3 --> Step4["Phase 4: Syntactic Verification & Smoke Testing"]
    Step4 --> Step5["Phase 5: Full Benchmark Execution (GPU)"]
    Step5 --> Step6["Phase 6: Trajectory Verification & Excel Consolidation"]
```

### Phase 1: Scope & Specification Finalization
- [x] Ingest instructor-approved FL methods and classifier choices (Confirmed against repository PDFs).
- [ ] Confirm communication budgets, client participation ratios, and fleet scales.
- [ ] Lock in hyperparameter grids (learning rate, local epochs $E=1$, batch size 512, AdamW, ClassBalancedFocalLoss).

### Phase 2: Mathematical Audit & Algorithm Mapping
- [ ] Verify equations directly against seminal papers and official repositories (Zero Fabrication rule).
- [ ] Map local client loss objectives, regularizers, and proximal terms.
- [ ] Map server-side aggregation and distribution routines (weights vs. prototypes vs. logits).

### 2.4 Dual-Track Execution Protocol: Established vs. Newly Introduced FL Methods
To optimize computational resources and ensure fair, rigorous comparisons, experiments follow a strict dual-track protocol:
1. **Track A — Established FL Methods (5 Methods: `FedCD`, `FedLSA`, `MP-FedCL`, `FedPLVM`, `FedProto`):**
   - Baselines (`StandardMLP`, `Standard1DCNN`, `StandardGRU`) were already executed, audited, and recorded in master Excel reports.
   - Execution scope: **Classifier-only (4 trials per method)** targeting the newly integrated classifier (`LightweightBERT`, and later `VAE-EXLSTM`, `DAGSNet`).
2. **Track B — Newly Introduced FL Methods (5 Methods: `CAFedCL`, `FedSA`, `FedTGP`, `FedMRL`, `Two-Layer FL`):**
   - Brand new FL algorithms to the benchmark suite with no prior baseline records.
   - Execution scope: **Full 16-trial benchmark suite** covering all 3 canonical baselines (`StandardMLP`, `Standard1DCNN`, `StandardGRU`) PLUS the new classifier (`LightweightBERT`).
   - Yields a complete, standalone comparison sheet per method directly comparable to canonical `FedAvg` and `FedProto`.

---

### Phase 3: Code Implementation (Strict Canonical Reuse & 1-by-1 Method Integration)
- [ ] Execute the **10-Stage Self-Reasoning and Self-Critique** protocol before writing/editing code for each method.
- [ ] Copy all boilerplate, data loaders, evaluation loops, and 80-character terminal logging verbatim from canonical baselines (`FedAvg.ipynb` / `FedNH.ipynb`).
- [ ] Isolate method-specific logic strictly to client update and server aggregation routines.
- [ ] Eliminate any `best_` tracking; evaluate strictly at final round $T$.
- [ ] **Sequential Integration Roadmap with `LightweightBERT`:**
  1. **Method 1: `FedCD`** — [x] **COMPLETED & VERIFIED**:
     - Added `LightweightBERT` backbone (~3.20M params) with `forward_features` ($d_l=256, d_m=128$) to [`centralized_train_src/models/lightweight_bert.py`](file:///c:/Users/vanqu/Hoc_tap/DACN/centralized_train_src/models/lightweight_bert.py) and [`federated_train_src/Src/FedCD.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedCD.ipynb).
     - Aligned `FedCDConsolidatedLoss` with Eq. 10 & 11 from the AAAI 2026 paper, weighting GMM distributions by $\pi$.
     - Purged all `best_` tracking variables (100% strictly final-round evaluation at round $T$).
     - Unit-tested: verified gradient propagation, numerical stability, and 2-round simulation smoke test.
  2. **Method 2: `CAFedCL`** — [x] **COMPLETED & VERIFIED**:
     - Constructed [`federated_train_src/Src/CAFedCL.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/CAFedCL.ipynb) implementing Wu & Lyu (2024).
     - Integrated `LightweightBERT` (~3.20M params) with $L_2$-normalized instance-to-prototype contrast ($L_{\text{I2P}}$, $\tau=0.5$).
     - Implemented class-wise confidence estimation ($\text{conf}_{k,c}$, Eq. 9) via sample availability and predictive entropy uncertainty.
     - Implemented confidence-weighted server prototype aggregation (Eq. 10) and model aggregation (Eq. 12).
     - Configured runner queue to execute strictly the 4 new `LightweightBERT` trials.
     - Purged all `best_` tracking variables (100% strictly final-round evaluation at round $T$).
     - Unit-tested: verified gradient propagation across all 3.20M parameters and 2-round simulation smoke test.
  3. **Method 3: `FedLSA`** — [x] **COMPLETED & VERIFIED**:
     - Modernized [`federated_train_src/Src/FedLSA.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedLSA.ipynb) implementing Fu et al. (AAAI 2025).
     - Integrated `LightweightBERT` (~3.20M params) with $S^{L-1}$ unit hypersphere projection (`project_features(z)`).
     - Local von Mises-Fisher contrastive guidance (Eq. 8, 10, $\tau=0.1, \lambda=0.5$) and server semantic anchor optimization (Eq. 3, 4, 5, $\alpha=0.1$).
     - Configured runner Cell 4 to execute strictly the 4 `LightweightBERT` trials (Track A).
     - Purged all 21 `best_` tracking variables (100% strictly final-round evaluation at round $T$, saving `round_{r:02d}.pt`).
     - Unit-tested: verified gradient propagation across all parameters and 2-round simulation smoke test.
  4. **Method 4: `FedSA`** — [x] **COMPLETED & VERIFIED**:
     - Constructed standalone [`federated_train_src/Src/FedSA.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedSA.ipynb) implementing Zhou et al. (AAAI 2024).
     - Integrated all 4 backbones: `StandardMLP`, `Standard1DCNN`, `StandardGRU`, and `LightweightBERT`.
     - Implemented anchor-based regularization ($L_R$, Eq. 5), margin-enhanced contrastive learning ($L_{\text{MCL}}$, Eq. 6, 7), classifier calibration ($L_{\text{CC}}$, Eq. 8), and server EMA anchor update (Eq. 10, $\alpha=0.9$).
     - Configured runner Cell 4 for the full 16-trial benchmark suite across both datasets and fleet scales (Track B).
     - Purged all `best_` variables; saves `round_{r:02d}.pt` and returns `final_metrics`.
     - Unit-tested: verified forward/backward gradient flow across all 4 models and 2-round simulation smoke test with 100% compliance.
  5. **Method 5: `MP-FedCL`** — [x] **COMPLETED & VERIFIED**:
     - Modernized [`federated_train_src/Src/MP-FedCL.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/MP-FedCL.ipynb) implementing Qiao et al. (IEEE IoT-J 2024).
     - Integrated `LightweightBERT` (~3.20M params) with feature extraction ($z \in \mathbb{R}^{128}$) and multi-prototype contrastive learning ($\mathcal{L}_R$, Eq. 11, $\tau=0.07$).
     - Multi-prototype K-Means clustering ($K=3$ centroids per class) and server prototype pooling with mean-padding.
     - Configured runner Cell 4 to execute strictly the 4 `LightweightBERT` trials (Track A).
     - Purged all 18 `best_` tracking variables (100% strictly final-round evaluation at round $T$, saving `round_{r:02d}.pt`).
     - Unit-tested: verified gradient propagation across all parameters and 2-round simulation smoke test with 100% compliance.
  6. **Method 6: `FedPLVM`** — [x] **COMPLETED & VERIFIED**:
     - Modernized [`federated_train_src/Src/FedPLVM.ipynb`](file:///c:/Users/vanqu/Hoc_tap/DACN/federated_train_src/Src/FedPLVM.ipynb) implementing Wang et al. (NeurIPS 2024).
     - Integrated `LightweightBERT` (~3.20M params) with parameter-free FINCH clustering, alpha-sparsity contrastive loss ($\mathcal{L}_{\text{InfoNCE},\alpha}$, Eq. 4, $\alpha=0.25, \tau=0.07$), and variance correction loss ($\mathcal{L}_{\text{corr}}$, $\lambda=100.0$).
     - Configured runner Cell 4 to execute strictly the 4 `LightweightBERT` trials (Track A).
     - Purged all `best_` tracking variables (100% strictly final-round evaluation at round $T$, saving `round_{r:02d}.pt`).
     - Unit-tested: verified gradient propagation across all parameters and 100% syntactic compilation.
  7. **Method 7: `FedTGP`** — Trainable server prototypes with adaptive margin contrast; integrate `LightweightBERT` (Track B - 16 trials).
  8. **Method 8: `FedMRL`** — Nested Matryoshka multi-dimensional representation slices; integrate `LightweightBERT` (Track B - 16 trials).
  9. **Method 9: `FedProto`** — Canonical prototype exchange; integrate `LightweightBERT` latent vectors (Track A - 4 trials).
  10. **Method 10: `Two-Layer FL`** — Hierarchical 2-tier edge/cloud aggregation for IoV; integrate `LightweightBERT` (Track B - 16 trials).

### Phase 4: Unit Testing & Syntactic Verification
- [ ] Compile code and verify syntax without warnings.
- [ ] Run a 1-round smoke test on dummy/mini batches to verify forward/backward pass, tensor shapes, and loss convergence.
- [ ] Confirm numerical stability (zero NaN/Inf, gradient clipping if required).

### Phase 5: Benchmark Execution & Checkpointing
- [ ] Dispatch benchmark executions to GPU environment.
- [ ] Record per-round sequential trajectory checkpoints (`round_{r:02d}.pt`).
- [ ] Ensure terminal logging uses pure ASCII identifiers (no Greek symbols to avoid Windows encoding crashes).

### Phase 6: Metric Ingestion & Reporting
- [ ] Ingest final round $T$ evaluation metrics across all 7 canonical metrics:
  - Accuracy, Balanced Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1, Cohen's Kappa.
- [ ] Populate normalized confusion matrices.
- [ ] Perform strict numerical cross-sheet audit ($0.00\text{e}+00$ discrepancy tolerance).
- [ ] Update master Segoe UI formatted Excel report.

---

## 4. Hard Constraints & Negative Prohibitions
1. **Zero Creative License:** Transcribe boilerplate and evaluation logic verbatim; never improvise.
2. **Final-Round Evaluation Only:** All reported numbers evaluate strictly at round $T$. No intermediate peak cherry-picking.
3. **Symmetric Architectural Parity:** Never classify models into "strong" or "weak" tiers. All backbones are evaluated on equal footing.
4. **Transparent File Edits:** All changes must use official diff-tracked editing tools. Background modification scripts are prohibited.
5. **Pure English & Dry Demeanor:** 100% English documentation and code.
