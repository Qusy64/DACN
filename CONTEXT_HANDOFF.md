# STATE HANDOFF: DACN PROJECT

## 1. PROJECT CONTEXT & CORE GOAL
- **Thesis Topic:** Federated Continual Learning for Heterogeneous Intrusion Detection Systems (IDS) in the Internet of Vehicles (IoV).
- **Core Datasets & Canonical Experimental Taxonomy:**
  1. **CIC-IoV2024 (In-Vehicle CAN Bus):**
     - Hexadecimal payload telemetry across 8 input channels: `DATA_0` through `DATA_7`.
     - Sliding window slicing: `window_size = 16`, `train_stride = 4`, `test_stride = 1`.
     - Target column: `specific_class` with **6 classes**: `["BENIGN", "DoS", "GAS", "RPM", "SPEED", "STEERING_WHEEL"]`.
     - Communication budget: 10 communication rounds.
  2. **Trust-IoV (Inter-Vehicle V2X Interaction Telemetry):**
     - Telemetry features across 7 interaction channels: `["Trustor", "Trustee", "Experience of Interaction", "Frequency of Interaction", "Timeliness of Interaction", "Quality of Received Message", "Total Trust"]`.
     - Sliding window slicing: `window_size = 16`, `train_stride = 2`, `test_stride = 1`.
     - Target column: `multiclass_attack_type` with **4 classes**: `["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]` mapped via behavioral vehicle trust profiles.
     - Communication budget: 30 communication rounds.
- **Controlled Benchmark Principle:**
  - All trials maintain strictly identical constants:
    - Dirichlet non-IID index mappings: $\alpha \in \{0.5, 0.1, 0.01\}$ for fleet scales $K \in \{10, 100\}$.
    - Standardized backbone architectures: `StandardMLP` (~134k params), `Standard1DCNN` (~160k params), and `StandardGRU` (~147k params), all with latent embedding dimension $d=128$ copied verbatim from centralized baseline (`centralized_train_src/models/baseline_centralized_v3.py`).
    - Local training budget: Local epoch $E=1$, batch size 512, AdamW optimizer ($lr=10^{-3}$, weight decay $10^{-4}$).
    - Loss criterion: `ClassBalancedFocalLoss` with effective number reweighting ($\beta=0.9999, \gamma=2.0$).
  - The **sole independent variable** across `.ipynb` benchmark notebooks is the Federated Learning algorithm.

---

## 2. STRICT PROJECT DIRECTIVES & BENCHMARK RULES
- **THOROUGH FILE READING & EVIDENCE-BASED RIGOR:** Read all papers and source code thoroughly. Strictly zero fabrication, zero assumptions, and zero guesswork. Every algorithm formulation, loss term, hyperparameter, and empirical conclusion must be directly grounded in textual or mathematical evidence from the publication or official repository.
- **BIT-FOR-BIT IDENTICAL EXPERIMENTAL SETUPS:** All `.ipynb` benchmark files share 100% identical data loading, temporal sliding window slicing, precomputed Dirichlet partitions, communication rounds, and centralized baseline model backbones (`StandardMLP`, `Standard1DCNN`, `StandardGRU`).
- **FINAL-ROUND EVALUATION ONLY (NO BEST-CASE TRACKING):** Never use oracle 'best-model' selection, intermediate peak tracking, or `★ BEST` tags in benchmark experiments. All reporting, performance comparisons, and conclusions evaluate strictly at the **final communication round** ($T$). Per-round checkpoints (`round_{r:02d}.pt`) are preserved strictly for sequential trajectory auditing.
- **READ-BEFORE-EMIT & TRANSCRIBER PRINCIPLE:** The agent possesses zero creative autonomy over boilerplate, logging banners, or evaluation dictionaries. Reference lines in canonical benchmark files must be viewed in active context before emitting modifications.
- **STRICT LANGUAGE & DEMEANOR:** 100% English across all documentation, code, docstrings, commit messages, and chat interactions. Dry, rigorous, concise, and accountable engineering demeanor.

---

## 3. MASTER BENCHMARK STATUS (COMPLETED & AUDITED)

All 9 Federated Learning algorithms have been fully executed on Kaggle GPU, ingested, and consolidated into the final Segoe UI master Excel reports:
* **`CIC-IoV2024_Federated_Report.xlsx`** (9 methods, 162 trials, 1,134 metric points, 54 confusion matrices).
* **`Trust-IoV_Federated_Report.xlsx`** (8 methods, 144 trials, 1,008 metric points, 54 confusion matrices).
* **Strict Numerical Audit:** Verified via `scratch/strict_audit.py` with zero discrepancy ($0.00\text{e}+00$ error tolerance) across all 2,142 comparative cells between the `Overall` sheet and individual method trajectory sheets.

### Overview of Benchmarked FL Methods in `federated_train_src/Src/`:
1. **`FedAvg`** (*AISTATS 2017*): Parameter coordinate averaging. Baseline reference; collapses under extreme Dirichlet skew ($\alpha=0.01$).
2. **`FedProto`** (*AAAI 2022*): Class centroid aggregation in $\mathbb{R}^d$. Saves $>99.7\%$ bandwidth, supports model heterogeneity; collapses under severe class imbalance (>85% Benign).
3. **`FedLSA`** (*AAAI 2025*): Hyperspherical semantic anchors with contrastive repulsion. Strong on small fleets ($K=10$), but suffers anchor corruption feedback on large fleets ($K=100$).
4. **`FedNH`** (*AAAI 2023*): Fixed Simplex Equiangular Tight Frame (ETF) prototype head with momentum smoothing ($\rho=0.9$). Highly resilient across large fleets ($K=100$) and extreme skew.
5. **`FedCD`** (*AAAI 2026*): Consolidated distillation (feature + logit) via GMM matching on an auxiliary server proxy dataset.
6. **`MP-FedCL`** (*IEEE IoT-J 2024*): K-Means multi-prototype clustering per class with InfoNCE contrastive regularization.
7. **`FedPCL`** (*NeurIPS 2022*): Contrastive prototype alignment across pre-trained feature representations.
8. **`FedPLVM`** (*NeurIPS 2024*): Parameter-free FINCH hierarchical clustering with $\alpha$-concavity variance mitigation.
9. **`FPL`** (*CVPR 2023*): FINCH-clustered and domain-unbiased prototypes with cluster-contrastive learning.

---

## 4. NEW LITERATURE ANALYSIS: 5 EMERGING FL METHODS
Located in [`Paper/Cac_Pp_lienquan/`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/):

1. **`CAFedCL.pdf`** (*Wu et al., Hohai Univ / CityU HK / Nanjing Univ*):
   - **Core Concept:** Breaks the "Prototype Bias Loop" in prototype-guided contrastive FL under long-tail class imbalance.
   - **Approach:** Instance-to-Prototype contrast ($\mathcal{L}_{I2P}$), multi-signal confidence-weighted aggregation ($\text{conf}_{k,c}$ combining effective samples, predictive uncertainty, and generator discriminator score), and geometric consistency regularization.
   - **Key Result:** Achieves 91.15% on CIFAR-10 ($\alpha=0.1, K=20$) vs FedProto (88.33%) and FedAvg (60.32%).
2. **`FedADAS.pdf`** (*Mujtaba et al., Silicon Austria Labs / TU Graz / Univ Innsbruck*):
   - **Core Concept:** Communication-efficient Federated Distillation (FD) for on-device driver monitoring in vehicular networks.
   - **Approach:** Zero weight transmission; exchanges soft logits over an unlabeled reference dataset. Introduces two automotive edge models: `PE-Net` (1.99 ms inference on Jetson NANO) and `ME-Net` (0.6 MB, depthwise separable convolutions, 6.12 min epoch on Jetson AGX Orin).
   - **Key Result:** 99.74% communication payload reduction vs. FedAvg; +21.88% personalization accuracy at $N=115$ vehicles under camera perspective shifts.
3. **`FedMRL.pdf`** (*Yi et al., Nankai Univ / NTU Singapore / UBC / Vector Institute*):
   - **Core Concept:** Model-Heterogeneous FL (MHeteroFL) without distillation bottlenecks.
   - **Approach:** Slices fused representations into multi-granular Matryoshka representations (low-dim coarse slice to global homogeneous header, high-dim fine slice to local heterogeneous header). Server only aggregates the tiny homogeneous model via FedAvg.
   - **Key Result:** Achieves 62.15% on CIFAR-100 ($N=100, C=10\%$) vs FedProto (53.67%) and FedKD (37.21%).
4. **`FedSA.pdf`** (*Zhou et al., Chongqing Univ / OPPO / Changan Automobile*):
   - **Core Concept:** Breaks the "margin shrink" vicious cycle in prototype FL.
   - **Approach:** Server maintains Semantic Anchors updated via EMA. Uses Regularized Margin-enhanced Contrastive Learning (RMCL) with client-specific adaptive margins and Classifier Calibration (CC).
   - **Key Result:** 48.42% on CIFAR-100 ($K=100$) vs FedProto (44.46%) and FedTGP (47.41%); stabilizes local training across epochs $E=10$.
5. **`FedTGP.pdf`** (*Zhang et al., SJTU / Tsinghua / Queen's Univ Belfast, AAAI 2024*):
   - **Core Concept:** Replaces naive weighted prototype averaging with Trainable Global Prototypes (TGP).
   - **Approach:** Server learns global prototypes using an MLP $\mathcal{F}(\cdot)$ optimized with Adaptive-Margin-Enhanced Contrastive Learning (ACL), preserving maximum inter-class separation.
   - **Key Result:** +10.60% over FedProto on CIFAR-100 Practical; +12.62% under $N=100$ clients; identical ultra-light communication cost as FedProto.

---

## 5. CLASSIFIER VS. FL ARCHITECTURAL CLARIFICATION
- **Model Anatomy:** Every neural network in our benchmark comprises a **Feature Extractor Backbone** ($g(x) \to z \in \mathbb{R}^{128}$) and a **Classification Head** ($h(z) \to \text{logits}$ or metric distance).
- **Backbone Equivalence:** All 9 FL benchmark notebooks use **100% identical backbones** (`StandardMLP`, `Standard1DCNN`, `StandardGRU`) matching the centralized baseline (`baseline_centralized_v3.py`). No FL method was given a modified backbone.
- **Inference Discrepancy Explained:**
  - Weight-based FL (`FedAvg`, `FedCD`, `FPL`, `FedPLVM`): Evaluate via the synchronized parametric linear classifier head ($\arg\max \text{Softmax}(W z + b)$).
  - Prototype-based FL (`FedProto`, `MP-FedCL`, `FedPCL`): Strictly follow the authors' published formulation by **discarding the linear head** and classifying via Nearest Prototype Euclidean / Cosine metric distance.
  - Geometry-based FL (`FedNH`, `FedLSA`): Replace linear heads with Simplex ETF or hyperspherical anchor heads.
- **Research Methodology Sequence:** Domain data geometry and edge hardware latency dictate the **Classifier first** (validated centrally as an oracle baseline); the **FL method is designed second** to orchestrate distributed aggregation and solve edge constraints (heterogeneity, communication limits, class imbalance).

---

## 6. WORKFLOW SPLIT: PREPARATION FOR TWO DEDICATED CONVERSATIONS

The user is splitting the ongoing thesis work into two specialized tracks across separate conversations:

### Track A: Federated Learning (FL) Methods Deep Dive
* **Primary Scope:** Next-generation FL frameworks, model architecture heterogeneity, prototype drift mitigation, continual class-incremental FL, communication efficiency, and convergence proofs.
* **Core Artifacts & Codebase:**
  - `Paper/Cac_Pp_lienquan/` (13 foundational + modern FL papers).
  - `federated_train_src/Src/` (9 benchmark notebooks).
  - Master Excel reports in `federated_train_src/Report/`.
* **Immediate Goals:**
  - Evaluate novel FL mechanisms from `CAFedCL`, `FedSA`, `FedTGP`, `FedADAS`, and `FedMRL`.
  - Design the thesis's novel Federated Continual Learning framework addressing CAN Bus class imbalance (>85% Benign) and heterogeneous vehicle ECUs.

### Track B: Deep Learning Classifiers in IoV Context
* **Primary Scope:** Neural network classifiers tailored for automotive telemetry (CAN Bus & V2X), real-time ECU inference deadlines ($\le 2\text{ ms}$), contextual byte sequence modeling, and graph topologies.
* **Core Artifacts & Codebase:**
  - `Paper/` root folder (6 papers: `2024_Almehdhar_Survey_DL_IDS_IVN.pdf`, `2026_Laghari_SIoV_IDS_CICIoV2024.pdf`, `2025_Fu_IoV_BERT_IDS_LLM.pdf`, `2025_Alohali_BiLSTM_MHSA_IoV_Malware.pdf`, `2025_Khan_DAGSNet_IoV_IDS.pdf`, `2025_Li_Survey_Driving_Behavior_IoV.pdf`).
  - `centralized_train_src/` (`baseline_centralized_v3.py`, `final-centralized-train.ipynb`).
* **Immediate Goals:**
  - Synthesize findings from the Gemini Deep Research classifier prompt.
  - Prepare a 1-page comparative classifier taxonomy (BiLSTM-MHSA, EX-LSTM, IoV-BERT, TCN, GAT, Mamba/SSM) for discussion with the thesis instructor.
