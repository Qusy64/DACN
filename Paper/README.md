# Research Papers Library & Federated Learning Survey (IoV Security)

This directory contains the core scientific literature and comparative surveys supporting the Master's thesis on **Federated Continual Learning for Heterogeneous Intrusion Detection Systems in the Internet of Vehicles (IoV)**.

---

## 🚗 Comparative Survey of Federated Learning (FL) Methods in IoV Context

The table below synthesizes current and emerging Federated Learning paradigms evaluated for vehicular in-vehicle networks (CAN bus) and V2X communication telemetry.

| Method | Literature Reference | Aggregation Entity | Comm. Payload / Round | Supports Model Heterogeneity? | Non-IID Skew Resistance ($\alpha \le 0.1$) | Global Class Imbalance Robustness ($P_{\text{BENIGN}} \gg P_{\text{Attack}}$) | Strengths in IoV | Core Vulnerabilities in Automotive Edge | Project Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| **FedAvg** | McMahan et al. (*AISTATS 2017*) | Coordinate-wise parameter averaging ($\sum \frac{\|D_i\|}{\|D\|} \theta_i$) | Heavy ($\sim 600\text{ KB}$ / model) | ❌ **No** (Strict bit-level tensor alignment required) | ⚠️ **Poor** (Suffers severe client drift and weight divergence) | ⚠️ **Moderate** (Maintains linear head biases, but minority weights get diluted) | Simple implementation; baseline reference for homogeneous fleets. | Prohibitive cellular bandwidth; cannot bridge heterogeneous vehicle tiers (MLP vs CNN vs GRU); collapses under extreme Dirichlet skews. | **Verified Baseline** |
| **FedProto** | Tan et al. (*AAAI 2022*) | Class-wise latent centroid averaging ($\sum \frac{\|D_{i,j}\|}{N_j} C_i^{(j)}$) | Ultra-light ($\sim 1.5\text{ KB}$, $C \times d$ floats) | ✅ **Yes** (Decoupled backbones sharing latent dimension $d$) | ✅ **High** (Per-class orthogonal aggregation prevents missing-class drift) | ❌ **Poor** (Nearest-prototype Euclidean metric lacks prior reweighting) | $>99.7\%$ bandwidth savings; preserves OEM proprietary architecture IP; handles missing classes without weight corruption. | Metric distortion under severe class imbalance ($85\%$ BENIGN swallows sparse attack clusters); single-centroid assumption fails on multimodal sensor states. | **Audited Benchmark** |
| **FedLSA** | Fu et al. (*AAAI 2025*) | Coordinate-wise parameter averaging ($\Phi_{\text{glo}}$) + Server Anchors ($A \in \mathbb{S}^{L-1}$) | Moderate ($\sim 600\text{ KB}$ model + $1.5\text{ KB}$ anchors) | ❌ **No** (Requires parameter averaging for global classifier $\varphi_{\text{glo}}$) | ✅ **Very High** (Global semantic anchors constrain local client drift) | ✅ **High** (Equidistant repulsive anchors $\mathcal{L}_{\text{SEP}}$ eliminate margin collapse) | Hyperspherical normalization prevents cluster scale dominance; repulsive separation preserves minority attack margins; uniform representation manifold. | Parameter-averaging payload equivalent to FedAvg; relies on global classifier convergence to guide semantic anchor training. | **Implemented & Audited** |
| **FedNH** | Dai et al. (*AAAI 2023*) | Body parameter averaging ($\theta$) + Simplex ETF Prototypes ($W \in \mathbb{S}^{d-1}$) | Moderate ($\sim 600\text{ KB}$ body + $1.5\text{ KB}$ prototypes) | ❌ **No** (Coordinate-wise body parameter averaging) | ✅ **High** (Frozen head prevents missing-class classifier drift) | ✅ **High** (Simplex ETF guarantees equidistant angular separation without gradient drift) | Maximally separated Simplex ETF head; non-parametric momentum smoothing ($\rho$) bypasses gradient corruption; frozen head during client updates prevents missing-class drift. | Requires homogeneous body architectures; relies on scaling factor $s$ calibration for bounded cosine logits. | **Implemented & Benchmarked** |
| **FedCD** | Chen et al. (*AAAI 2026*) | Full client models uploaded to server + Consolidated Distillation on proxy dataset $\mathcal{P}$ | Heavy ($\sim 600\text{ KB}$ / model) | ✅ **Yes** (Distillation acts as universal semantic transfer bridge) | ✅ **High** (Distillation smooths client-specific parameter divergences) | ⚠️ **Moderate** (Depends on proxy dataset class coverage and GMM alignment) | Harmonizes feature and logit distillation via GMM distribution matching; supports arbitrary client architectures; no weight averaging. | Strict dependency on an auxiliary server proxy dataset $\mathcal{P}$; heavy server compute; high VRAM overhead with large fleets ($K=100$). | **Analyzed & Surveyed** |
| **MP-FedCL** | Qiao et al. (*IEEE IoT-J 2024*) | Model parameters ($\omega$) + Multi-prototype pools ($U \in \mathbb{R}^{C \times K \times d}$) | Moderate ($\sim 600\text{ KB}$ model + $4.5\text{ KB}$ prototypes) | ❌ **No** (Coordinate-wise parameter averaging via FedAvg) | ✅ **High** (Multi-centroids capture multimodal features; contrastive InfoNCE pushes apart different classes) | ✅ **High** (Multiple prototypes prevent majority blob collapse; server prototype padding fixes missing classes) | K-means captures multimodal sensor sub-distributions; server prototype padding fixes missing-class blind spots; nearest multi-prototype inference eliminates linear classifier drift. | Slightly increased local clustering compute; relies on parameter averaging for global feature space alignment. | **Implemented & Audited** |
| **FedPCL** | Tan et al. (*NeurIPS 2022*) | Client local prototypes ($\{C_p\}_{p=1}^m \in \mathbb{R}^{C \times d}$) + Global class prototypes ($\bar{C} \in \mathbb{R}^{C \times d}$) | Light ($\sim 1.5\text{ KB}$ client upload, $m \times 1.5\text{ KB}$ broadcast) | ✅ **Yes** (Clients only learn projection head over fixed backbones) | ✅ **High** (Dual contrastive loss forces alignment to global centers and peer representations) | ⚠️ **Moderate** (Mitigates single-centroid collapse via pairwise peer contrast, but requires balance tuning) | Freezes heavy feature extractors for lightweight edge learning; dual contrastive InfoNCE regularizes representation alignment; non-parametric prototype communication protects model IP. | High computational complexity per local step under large fleets ($K=100$) due to $O(m \cdot C)$ pairwise contrastive evaluations per batch; requires prototype padding for missing classes. | **Analyzed & Surveyed** |


| **FedPLVM** | Wang et al. (*NeurIPS 2024*) | Model parameters ($\theta$) + Parameter-Free FINCH Clustered Prototypes ($G \in \mathbb{R}^{C \times M_c \times d}$) | Moderate ($\sim 600\text{ KB}$ model + $2.5\text{ KB}$ prototypes) | ❌ **No** (Coordinate-wise parameter averaging via FedAvg) | ✅ **Very High** (FINCH clustering captures multimodal domain variance; $\alpha$-concavity prevents dominant domain bias) | ✅ **High** (Variance correction loss pulls intra-class cosine similarity toward 1.0; multi-centroid clusters preserve minority attacks) | Parameter-free FINCH clustering eliminates manual cluster hyperparameter tuning; $\alpha$-sparsity contrastive loss regularizes multi-cluster feature distributions; dual variance mitigation protects long-tail classes. | Requires parameter averaging for backbone models; slight compute overhead for local feature extraction and FINCH clustering. | **Implemented & Audited** |
| **FPL** | Huang et al. (*CVPR 2023*) | Model parameters ($\theta$) + Cluster & Unbiased Prototypes ($C, U$) | Moderate ($\sim 600\text{ KB}$ model + $2.0\text{ KB}$ prototypes) | ❌ **No** (Coordinate-wise parameter averaging via FedAvg) | ✅ **High** (Consistency regularization mitigates domain shift across clients) | ⚠️ **Moderate** (Relies on balanced cluster distributions per semantic class) | Dual cluster and unbiased prototypes provide fair convergence targets across domain shifts; consistency regularization stabilizes local updates. | Parameter averaging payload equivalent to FedAvg; local clustering computation overhead. | **Analyzed & Surveyed** |
| **CAFedCL** | Wu et al. (*Hohai / CityU HK / Nanjing*) | Normalized class prototypes ($P_g \in \mathbb{R}^{C \times d}$) with multi-signal confidence weights | Ultra-light ($\sim 1.5\text{ KB}$, $C \times d$ floats) | ✅ **Yes** (Decoupled client encoders sharing embedding dim $d$) | ✅ **Extremely High** (Downweights high-variance tail prototypes via uncertainty) | ✅ **Extremely High** (Generative tail augmentation + geometric simplex regularization) | Resolves the "Prototype Bias Loop"; prevents majority class from swallowing minority clusters; bounded estimation variance under extreme long-tail distributions. | Generator compute overhead for tail augmentation; requires small local validation set for uncertainty estimation. | **Analyzed & Surveyed** |
| **FedADAS** | Mujtaba et al. (*Silicon Austria Labs / TU Graz*) | Soft output logits on shared public reference dataset $\mathcal{D}_{\text{pub}}$ | Ultra-light (Soft logits only; $99.74\%$ less than FedAvg) | ✅ **Yes** (Full model heterogeneity; zero weight exchange) | ✅ **High** (Resilient to camera geometry perspective shifts and driver non-IID) | ⚠️ **Moderate** (Relies on public dataset representative class coverage) | $99.74\%$ bandwidth reduction; on-device training and inference validated on NVIDIA Jetson AGX Orin ($6.12\text{ min/epoch}$) and Jetson NANO ($1.99\text{ ms}$ inference). | Requires shared unlabeled reference dataset $\mathcal{D}_{\text{pub}}$; server ensemble soft labels can be pulled toward overconfident client models. | **Analyzed & Surveyed** |
| **FedMRL** | Yi et al. (*Nankai / NTU / UBC / Vector*) | Small homogeneous auxiliary model parameters ($\theta_{\text{homo}}$) via FedAvg | Moderate (Only transmits lightweight homogeneous model) | ✅ **Yes** (Arbitrary local heterogeneous models stay strictly private) | ✅ **Very High** (Adaptive personalized representation fusion) | ✅ **High** (Multi-granular representation learning captures fine and coarse features) | Bridges heterogeneous hardware tiers (slicing $d_1$ vs $d_2$) using Matryoshka Representation Learning; $O(1/T)$ non-convex convergence guarantee. | Clients must train both the homogeneous small model and local heterogeneous model; slight increase in local training FLOPs. | **Analyzed & Surveyed** |
| **FedSA** | Zhou et al. (*Chongqing Univ / Changan Auto*) | Semantic Anchors ($\mathcal{A} \in \mathbb{R}^{C \times d}$) updated via server EMA ($\beta=0.9999$) | Ultra-light ($\sim 1.5\text{ KB}$, $C \times d$ floats) | ✅ **Yes** (Decoupled backbones sharing latent dimension $d$) | ✅ **Very High** (Adaptive margin $d_i = \max(d_{\text{glo}}, d_i^t)$ prevents client drift) | ✅ **Very High** (Eliminates margin shrink; classifier calibration aligns decision boundaries) | Originates from automotive OEM research (Changan); breaks FedProto's vicious cycle and margin shrinkage; classifier calibration ($\mathcal{L}_{\text{CC}}$) prevents boundary skew. | Sensitive to EMA momentum hyperparameter $\beta$; requires cosine distance metric alignment across clients. | **Analyzed & Surveyed** |
| **FedTGP** | Zhang et al. (*SJTU / Tsinghua / QUB, AAAI 2024*) | Trainable Global Prototypes ($P \in \mathbb{R}^{C \times d}$) generated via server MLP | Ultra-light ($\sim 1.5\text{ KB}$, $C \times d$ floats) | ✅ **Yes** (Decoupled client backbones sharing latent dimension $d$) | ✅ **Very High** (Adaptive-margin contrastive learning ACL preserves max separation) | ✅ **High** (Actively maximizes inter-class prototype margins on server) | Replaces naive prototype averaging with server-side contrastive prototype optimization; $+10.6\%$ on CIFAR-100 and $+12.6\%$ at 100 clients over FedProto. | Slightly increased server optimization compute per round; requires tuning of margin multiplier $\gamma$. | **Analyzed & Surveyed** |


---

## 🔬 Comparative Analysis of Implemented Methods

### 1. FedAvg (Baseline Implementation)
* **Mechanics:** Iterative parameter synchronization:
  $$\theta_{t+1} = \sum_{k=1}^K \frac{|D_k|}{|D|} \theta_k^{(t)}$$
* **Performance in Benchmark:**
  * **Mild Non-IID ($\alpha = 0.5$):** Achieves near-perfect Macro-F1 ($>98\%$) and Accuracy ($>99\%$) on CIC-IoV2024.
  * **Extreme Non-IID ($\alpha = 0.01$):** Suffers severe client drift and decision boundary degradation, particularly on Trust-IoV where minority classes (`OPPORTUNISTIC`) are wiped out by majority updates.
* **Core Limitation for Thesis:** Cannot accommodate heterogeneous model architectures (`StandardMLP`, `Standard1DCNN`, `StandardGRU`) within the same federation.

### 2. FedProto (Prototype Learning Implementation)
* **Mechanics:** Prototype regularized local training coupled with parameter-free class centroid aggregation:
  $$\mathcal{L} = \mathcal{L}_{\text{cls}} + \lambda \cdot \|z - \bar{C}^{(y)}\|_2^2, \quad \bar{C}^{(j)} = \sum_{i \in \mathcal{S}_j} \frac{|D_{i,j}|}{N_j} C_i^{(j)}$$
* **Inference Rule:** Nearest Prototype Classifier (Euclidean distance):
  $$\hat{y} = \arg\min_j \|z - \bar{C}^{(j)}\|_2$$
* **Empirical Findings in Benchmark:**
  * **Bandwidth:** Achieves $>99.7\%$ communication reduction ($\sim 1.5\text{ KB}$ vs $\sim 600\text{ KB}$).
  * **Class Imbalance Sensitivity:** While effective on balanced vision benchmarks (CIFAR-10), naive Euclidean nearest-prototype matching collapses on imbalanced tabular network traffic ($P_{\text{BENIGN}} \approx 85\%$), yielding high Accuracy ($94.02\%$) but compromised Macro-F1 ($0.5547$).
* **Core Value for Thesis:** Decouples model architectures across automotive tiers while highlighting the necessity of prior-aware or metric-learning enhancements for long-tail cyber-physical datasets.

### 3. FedLSA (Learnable Semantic Anchors Implementation)
* **Mechanics:** Learnable server-side anchors $A = \Theta(R)$ on $\mathbb{S}^{L-1}$ combined with local hyperspherical contrastive regularization:
  $$\mathcal{L}_{\text{server}} = \mathcal{L}_{\text{ACE}}(\varphi_{\text{glo}}(A)) + \alpha \mathcal{L}_{\text{SEP}}(A)$$
  $$\mathcal{L}_{\text{client}} = \mathcal{L}_{\text{cls}} + \lambda \mathcal{L}_{\text{COM}}(h, A)$$
* **Inference Rule:** Global model classification head $\hat{y} = \arg\max \varphi_{\text{glo}}(h)$ with unit-norm embeddings $h = \text{nor}(\phi(z))$.
* **Value for Thesis:** Mathematically eliminates FedProto's prototype collapse under severe class imbalance (85% BENIGN) via hyperspherical normalization and explicit repulsive separation $\mathcal{L}_{\text{SEP}}$. Robust against extreme Dirichlet skew ($\alpha=0.01$).

### 4. FedNH (Non-Parametric Head Implementation)
* **Mechanics:** Simplex Equiangular Tight Frame (ETF) prototype matrix $W^0$ on $\mathbb{S}^{d-1}$ frozen during local client updates, with non-parametric server momentum smoothing ($\rho$):
  $$\mathcal{L}_{\text{client}} = -\log \left( \frac{\exp(s \cdot W_{y_i}^t f(\theta; x_i))}{\sum_{j=1}^C \exp(s \cdot W_j^t f(\theta; x_i))} \right)$$
  $$W_c^{t+1} = \text{nor}\left( \rho W_c^t + (1 - \rho) \sum_k \alpha_k \mu_{k, c}^{t+1} \right)$$
* **Inference Rule:** Scaled cosine softmax head $\hat{y} = \arg\max_j (W_j \cdot f(\theta; x))$.
* **Value for Thesis:** Combines the geometrical uniformity of Simplex ETFs with non-parametric prototype smoothing. By freezing the head during local updates, it eliminates missing-class head corruption without relying on gradient-based server anchor optimization.

### 5. FedCD (Consolidated Distillation Candidate)
* **Mechanics:** Cross-layer attention feature fusion, Gaussian Mixture Model (GMM) distribution regularization, and dual feature/logit distillation on an auxiliary server proxy dataset $\mathcal{P}$:
  $$\mathcal{L}_{\text{total}} = \frac{1}{2} \mathcal{L}_{\text{feature}} + \frac{1}{2} \mathcal{L}_{\text{logit}}$$
* **Inference Rule:** Standard global student model forward pass $\hat{y} = \arg\max \text{Softmax}(w(x))$.
* **Value for Thesis:** Represents the **Federated Knowledge Distillation (FD)** family in our comparative taxonomy. Resolves the feature vs. logit conflict and supports heterogeneous vehicle architectures, but introduces severe operational challenges around proxy dataset selection and server compute budgets.

### 6. MP-FedCL (Multiprototype Federated Contrastive Learning Implementation)
* **Mechanics:** Coordinate-wise FedAvg model parameter aggregation coupled with local K-Means multiprototype extraction ($K$ centroids per class) and supervised contrastive InfoNCE regularization ($\tau=0.07$):
  $$\mathcal{L}_{\text{client}} = \mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{contrastive}}$$
  $$U_j = \{ u_{i, j}^k \mid i \in [N], k \in [K] \}, \quad u_{i, j}^k = \begin{cases} \bar{U}_j, & \text{if } |u_{i, j}| < K \\ u_{i, j}^k, & \text{if } |u_{i, j}| = K \end{cases}$$
* **Inference Rule:** Nearest multi-prototype minimum Euclidean distance $\hat{y} = \arg\min_j \min_k \|z - u_j^k\|_2$ (linear classification head completely discarded).
* **Value for Thesis:** Direct evolutionary successor to FedProto and FedAvg. Overcomes FedProto's single-centroid distortion by allowing multimodal distributions within each class and eliminates classifier head drift under non-IID Dirichlet skew via metric prototype inference.

### 7. FedPCL (Federated Prototype-wise Contrastive Learning)
* **Literature Reference:** Tan et al. (*NeurIPS 2022*), [`Paper/Cac_Pp_lienquan/NeurIPS-2022-federated-learning-from-pre-trained-models-a-contrastive-learning-approach-Paper-Conference.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/NeurIPS-2022-federated-learning-from-pre-trained-models-a-contrastive-learning-approach-Paper-Conference.pdf).
* **Mechanics:** Lightweight framework utilizing frozen pre-trained feature backbones with trainable local projection networks $z = h(r_x; \theta_i)$. Zero model parameter exchange; communication is strictly non-parametric via class prototypes:
  $$\mathcal{L}_{\text{local}} = \mathcal{L}_g + \mathcal{L}_p$$
  $$\mathcal{L}_g = \sum_{(x,y) \in D_i} -\log \frac{\exp(z_x \cdot \bar{C}^{(y)} / \tau)}{\sum_{ya \neq y} \exp(z_x \cdot \bar{C}^{(ya)} / \tau)}$$
  $$\mathcal{L}_p = \sum_{(x,y) \in D_i} -\frac{1}{m} \sum_{p=1}^m \log \frac{\exp(z_x \cdot C_p^{(y)} / \tau)}{\sum_{ya \neq y} \exp(z_x \cdot C_p^{(ya)} / \tau)}$$
* **Inference Rule:** Nearest local prototype cosine similarity matching $\hat{y} = \arg\max_j (z(x) \cdot C_i^{(j)})$.
* **Value for Thesis:** Establishes the contrastive foundation for prototype exchange without exchanging neural network weights. Demonstrates how dual global/local contrastive alignment resolves naive centroid distortion, while highlighting the scalability trade-off where $O(m \cdot C)$ pairwise contrastive loops per sample increase wall-clock time under large fleets ($K=100$).

### 8. FedPLVM (Federated Prototype Learning with Variance Mitigation)
* **Literature Reference:** Wang et al. (*NeurIPS 2024*), [`Paper/Cac_Pp_lienquan/NeurIPS-2024-taming-cross-domain-representation-variance-in-federated-prototype-learning-with-heterogeneous-data-domains-Paper-Conference.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/NeurIPS-2024-taming-cross-domain-representation-variance-in-federated-prototype-learning-with-heterogeneous-data-domains-Paper-Conference.pdf).
* **Mechanics:** Dual model-parameter and prototype aggregation framework:
  1. Parameter-free hierarchical clustering via FINCH on local representations to discover dynamic, multi-modal class centroids without setting $K$ manually.
  2. Server aggregates collected local cluster centroids using a second FINCH pass, generating global cluster prototypes $G = \{g_c^m\}$.
  3. Clients train with composite objective:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda (\mathcal{L}_{\text{InfoNCE\_}\alpha} + \mathcal{L}_{\text{corr}})$$
     where $\mathcal{L}_{\text{InfoNCE\_}\alpha}$ employs $\alpha$-sparsity cosine similarity $(\text{cosine}(z, g))^\alpha / \tau$ ($\alpha=0.25, \tau=0.07$) to tame cross-domain representation variance, and $\mathcal{L}_{\text{corr}} = 2 \cdot \text{MSE}(\text{cosine}(z, \bar{g}^{(y)}), 1.0)$ pulls intra-class cosine similarity toward 1 to counterbalance concavity.
  4. Global model weights synchronized coordinate-wise via FedAvg.
* **Inference Rule:** Standard global synchronized classification head $\hat{y} = \arg\max \text{Softmax}(\text{logits})$.
* **Value for Thesis:** Replaces heuristic cluster-count tuning ($K$) with parameter-free hierarchical clustering (FINCH). Mathematical proof of variance mitigation under heterogeneous feature domains provides a principled foundation for connected vehicle fleets with diverse sensor noise and driving dynamics.

### 9. FPL (Federated Prototypes Learning under Domain Shift)
* **Literature Reference:** Huang et al. (*CVPR 2023*), [`Paper/Cac_Pp_lienquan/Rethinking_Federated_Learning_with_Domain_Shift_A_Prototype_View.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/Rethinking_Federated_Learning_with_Domain_Shift_A_Prototype_View.pdf). Official code: [`WenkeHuang/RethinkFL`](https://github.com/WenkeHuang/RethinkFL).
* **Mechanics:** Dual prototype structure (Cluster Prototypes $P$ and Unbiased Prototypes $U$) coupled with coordinate-wise FedAvg:
  1. Clients compute class-wise local prototypes $c_m^k = \frac{1}{|S_m^k|} \sum_{(x_i, y_i) \in S_m^k} f_m(x_i)$ and upload them alongside model weights $\theta_m$.
  2. Server applies parameter-free FINCH clustering on all received local prototypes $\{c_m^k\}_{m=1}^N$ to discover $J$ representative cluster prototypes $P^k \in \mathbb{R}^{J \times d}$, capturing multimodal domain variance.
  3. Server computes unbiased prototypes $U^k = \frac{1}{J} \sum_{c^k \in P^k} c^k \in \mathbb{R}^d$ by averaging the cluster prototypes (rather than raw client samples), eliminating dominant-domain skew.
  4. Clients optimize local composite objective:
     $$\mathcal{L} = \mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{CPCL}} + \mathcal{L}_{\text{UPCR}}$$
     where Cluster Prototypes Contrastive Learning (CPCL) pulls representations toward same-class cluster prototypes $P^k$ and repels other-class cluster prototypes $N^k = P \setminus P^k$ using cosine similarity ($\tau = 0.02$):
     $$\mathcal{L}_{\text{CPCL}} = -\log \frac{\sum_{c \in P^k} \exp(s(z_i, c))}{\sum_{c \in P^k} \exp(s(z_i, c)) + \sum_{c \in N^k} \exp(s(z_i, c))}$$
     and Unbiased Prototypes Consistent Regularization (UPCR) stabilizes local training toward domain-unbiased cluster centers via Euclidean distance:
     $$\mathcal{L}_{\text{UPCR}} = \|z_i - U^k\|_2^2$$
  5. Server model parameter aggregation via coordinate-wise sample-weighted FedAvg: $\theta^{e+1} = \sum_{m=1}^N \frac{|D_m|}{|D|} \theta_m$.
* **Inference Rule:** Standard global synchronized classification head $\hat{y} = \arg\max \text{Softmax}(g(f(x)))$.
* **Value for Thesis:** Foundational precursor to FedPLVM. Directly addresses domain shift and representation skew across decentralized clients without requiring auxiliary proxy datasets or generative models. Demonstrates the mathematical utility of parameter-free FINCH clustering for prototype aggregation.

### 10. CAFedCL (Confidence-Aware Federated Contrastive Learning)
* **Literature Reference:** Wu et al., [`Paper/Cac_Pp_lienquan/CAFedCL.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/CAFedCL.pdf).
* **Mechanics:** Instance-to-Prototype contrastive learning ($\mathcal{L}_{I2P}$) combined with class-wise confidence-weighted prototype aggregation:
  $$\text{conf}_{k,c} = w_1 \text{conf}_{k,c}^{\text{data}} + w_2 \text{conf}_{k,c}^{\text{gen}} + w_3 \text{conf}_{k,c}^{\text{val}}$$
  downweighting high-variance tail prototypes. Integrates conditional generative tail augmentation and geometric simplex regularization.
* **Inference Rule:** Nearest prototype cosine similarity matching: $\hat{y} = \arg\max_j \text{sim}(z, p_{g, j})$.
* **Value for Thesis:** Formulates the "Prototype Bias Loop" in prototype FL. Directly addresses extreme long-tail class imbalance (>85% Benign traffic in CAN bus) via predictive uncertainty downweighting and geometric regularization.

### 11. FedADAS (Federated Distillation for Vehicular Edge)
* **Literature Reference:** Mujtaba et al. (*Silicon Austria Labs / TU Graz*), [`Paper/Cac_Pp_lienquan/FedADAS.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/FedADAS.pdf).
* **Mechanics:** Federated Knowledge Distillation (FD) exchanging only soft output logits over an unlabeled public dataset $\mathcal{D}_{\text{pub}}$. Local loss:
  $$\mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha \cdot \mathcal{D}_{\text{KL}}(\sigma(z_i / \tau) \parallel \sigma(\bar{z}_{\text{server}} / \tau))$$
* **Edge Realization:** Validated on NVIDIA Jetson AGX Orin (`ME-Net`, 0.6 MB, 6.12 min/epoch) and Jetson NANO (`PE-Net`, 1.99 ms inference).
* **Value for Thesis:** Direct proof of feasibility for model-heterogeneous Federated Distillation in vehicular networks with $99.74\%$ communication reduction and robustness to camera perspective shifts ($N=115$).

### 12. FedMRL (Federated Matryoshka Representation Learning)
* **Literature Reference:** Yi et al. (*Nankai Univ / NTU Singapore / UBC / Vector Inst.*), [`Paper/Cac_Pp_lienquan/FedMRL.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/FedMRL.pdf).
* **Mechanics:** Slices fused personalized representations into multi-granular Matryoshka representations:
  $$\tilde{R}_i^{\text{lc}} = \tilde{R}_i^{1:d_1} \in \mathbb{R}^{d_1} \to G^{\text{hd}}, \quad \tilde{R}_i^{\text{hf}} = \tilde{R}_i^{1:d_2} \in \mathbb{R}^{d_2} \to F_k^{\text{hd}}$$
  Server only aggregates the small homogeneous model $G$ via FedAvg; local heterogeneous models remain 100% private.
* **Value for Thesis:** Allows co-existence of microcontrollers (slicing $d_1$) and high-tier gateway ECUs (slicing $d_2$) in the same vehicular fleet with an $O(1/T)$ non-convex convergence guarantee.

### 13. FedSA (Unified Representation Learning via Semantic Anchors)
* **Literature Reference:** Zhou et al. (*Chongqing Univ / OPPO / Changan Automobile*), [`Paper/Cac_Pp_lienquan/FedSA.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/FedSA.pdf).
* **Mechanics:** Decouples prototypes from local extractors using server-side Semantic Anchors updated via EMA ($\beta=0.9999$). Employs Regularized Margin-enhanced Contrastive Learning (RMCL) with adaptive client margins $d_i = \max(d_{\text{glo}}, d_i^t)$ and Classifier Calibration (CC):
  $$\mathcal{L}_{\text{CC}} = -\frac{1}{C} \sum_{c=1}^C \log \frac{\exp(h_{i,c}(A_c))}{\sum_{j=1}^C \exp(h_{i,j}(A_c))}$$
* **Value for Thesis:** Automotive OEM origin (Changan Auto). Mathematically eliminates FedProto's "margin shrink" vicious cycle and aligns decision boundaries under model and statistical heterogeneity.

### 14. FedTGP (Trainable Global Prototypes with Adaptive-Margin Contrast)
* **Literature Reference:** Zhang et al. (*SJTU / Tsinghua / Queen's Univ Belfast, AAAI 2024*), [`Paper/Cac_Pp_lienquan/FedTGP.pdf`](file:///c:/Users/vanqu/Hoc_tap/DACN/Paper/Cac_Pp_lienquan/FedTGP.pdf).
* **Mechanics:** Server trains global prototypes via an MLP $\mathcal{F}(\cdot)$ using Adaptive-Margin-Enhanced Contrastive Learning (ACL), actively preserving the maximum inter-class margin observed across client fleets:
  $$M_t = \max_{i \in I_t} \text{Margin}(P_i)$$
* **Value for Thesis:** Direct replacement for naive prototype averaging in FedProto. Retains ultra-light communication ($1.48\text{M}$ transmitted floats) while boosting accuracy by $+10.6\%$ on CIFAR-100 and $+12.6\%$ on large fleets ($N=100$).

---


## 📚 Paper Catalog & Renaming Guide

| No. | Original Filename | Recommended Clean Filename | Publication Venue | Year | Primary Focus / Methodology | Relevance to Thesis |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| **1** | `1-s2.0-S1084804525002863-main.pdf` | **`2026_Laghari_SIoV_IDS_CICIoV2024.pdf`** | Elsevier JNCA | 2026 | **SIoV-DS**: Variational Autoencoders (V-AE) for inference privacy + EX-LSTM with Attention + SHAP on **CIC-IoV2024** | **CRITICAL** (Benchmark reference on CIC-IoV2024) |
| **2** | `s41598-025-94445-9.pdf` | **`2025_Khan_DAGSNet_IoV_IDS.pdf`** | Nature Scientific Reports | 2025 | **DAGSNet**: DenseNet + AlexNet + GoogleNet + SqueezeNet + ViT + GAT + CMSO Optimizer + Adaptive Federated Proximal Hierarchical Averaging (AFPHA) | **HIGH** (Combines FedProx and IoV IDS) |
| **3** | `s41598-025-00269-y.pdf` | **`2025_Alohali_BiLSTM_MHSA_IoV_Malware.pdf`** | Nature Scientific Reports | 2025 | **MDMIoV-DLXAI**: BiLSTM-MHSA + Reptile Search Algorithm (RSA) + Pelican Optimizer (POA) + SHAP | **MEDIUM** (Multi-head attention & temporal modeling) |
| **4** | `Deep_Learning_in_the_Fast_Lane...-2.pdf` | **`2024_Almehdhar_Survey_DL_IDS_IVN.pdf`** | IEEE OJVT | 2024 | **Comprehensive Survey**: In-Vehicle Networks (CAN bus), deep learning architectures, Federated Learning (FL), and attack taxonomy | **VERY HIGH** (Primary reference for Chapter 1 & 2) |
| **5** | `IoV-BERT-IDS...-2.pdf` | **`2025_Fu_IoV_BERT_IDS_LLM.pdf`** | IEEE TVT | 2025 | **IoV-BERT-IDS**: Large Language Models (BERT) for CAN byte sentences (CBS) and traffic byte sentences (TBS) | **HIGH** (Semantic representation of CAN frames) |
| **6** | `State-of-the-Art_on_IoV-Based...pdf` | **`2025_Li_Survey_Driving_Behavior_IoV.pdf`** | IEEE Access | 2025 | **Survey**: Deep learning for driving behavior recognition, multi-modal sensor fusion, edge-cloud split | **BACKGROUND** (General IoV context) |

---

## 🔍 Detailed Paper Profiles

### 1. SIoV-IDS (`2026_Laghari_SIoV_IDS_CICIoV2024.pdf`)
* **Full Title:** *SIoV-IDS: SDN-enabled zero-trust framework for explainable intrusion detection in IoVs using Variational Autoencoders and EX-LSTM*
* **Authors:** Muddasar Laghari, Yuanchang Zhong, Muhammad Junaid Tahir, Muhammad Adil
* **Journal:** *Journal of Network and Computer Applications (Elsevier JNCA)*, Vol. 245, Article 104389, 2026.
* **Key Contribution:** Evaluates on the **CIC-IoV2024** dataset (99.78% accuracy). Uses V-AE for inference attack defense and an EX-LSTM model (BiLSTM + Attention) for temporal sequence classification.

### 2. Secure & Efficient DL IDS (`2025_Khan_DAGSNet_IoV_IDS.pdf`)
* **Full Title:** *A secure and efficient deep learning-based intrusion detection framework for the internet of vehicles*
* **Authors:** Hasim Khan, Ghanshyam G. Tejani, Rayed AlGhamdi, Sultan Alasmari, Naveen Kumar Sharma, Sunil Kumar Sharma
* **Journal:** *Scientific Reports (Nature Portfolio)*, Vol. 15, Article 12236, 2025.
* **Key Contribution:** Introduces DAGSNet combining DenseNet, GoogleNet, AlexNet, and SqueezeNet. Employs **Adaptive Federated Proximal Hierarchical Averaging (AFPHA)**, explicitly integrating FedAvg and FedProx for IoV fleets.

### 3. IoV-BERT-IDS (`2025_Fu_IoV_BERT_IDS_LLM.pdf`)
* **Full Title:** *IoV-BERT-IDS: Hybrid Network Intrusion Detection System in IoV Using Large Language Models*
* **Authors:** Mengyi Fu, Pan Wang, Minyao Liu, Ze Zhang, Xiaokang Zhou
* **Journal:** *IEEE Transactions on Vehicular Technology (IEEE TVT)*, Vol. 74, No. 2, pp. 1909–1921, Feb. 2025.
* **Key Contribution:** Converts CAN bus packets (ID + 8 payload bytes) into hexadecimal "CAN Byte Sentences (CBS)" to enable contextual bidirectional pre-training.

### 4. Deep Learning in the Fast Lane (`2024_Almehdhar_Survey_DL_IDS_IVN.pdf`)
* **Full Title:** *Deep Learning in the Fast Lane: A Survey on Advanced Intrusion Detection Systems for Intelligent Vehicle Networks*
* **Authors:** Mohammed Almehdhar, Abdullatif Albaseer, Muhammad Asif Khan, Mohamed Abdallah, Hamid Menouar, Saif Al-Kuwari, Ala Al-Fuqaha
* **Journal:** *IEEE Open Journal of Vehicular Technology (IEEE OJVT)*, Vol. 5, pp. 869–906, 2024.
* **Key Contribution:** In-depth survey on CAN bus vulnerabilities (DoS, Spoofing, Fuzzing, Replay) and the evolution from shallow ML to deep learning and Federated Learning.

### 5. Two-Stage Malware Detection (`2025_Alohali_BiLSTM_MHSA_IoV_Malware.pdf`)
* **Full Title:** *Two stage malware detection model in internet of vehicles (IoV) using deep learning-based explainable artificial intelligence with optimization algorithms*
* **Authors:** Manal Abdullah Alohali, Sultan Alahmari, Mohammed Aljebreen, Mashael M. Asiri, Achraf Ben Miled, Sami Saad Albouq, Othman Alrusaini, Ali Alqazzaz
* **Journal:** *Scientific Reports (Nature Portfolio)*, Vol. 15, Article 20615, 2025.
* **Key Contribution:** BiLSTM combined with Multi-Head Self-Attention (BiLSTM-MHSA) and heuristic optimization (RSA/POA) for sequential threat classification.

### 6. Driving Behavior Recognition Survey (`2025_Li_Survey_Driving_Behavior_IoV.pdf`)
* **Full Title:** *State-of-the-Art on IoV-Based Deep Learning Framework for Enhanced Driving Behavior Recognition: Recent Progress, Technology Updates, Challenges, and Future Direction*
* **Authors:** Hongguang Li, Shafrida Sahrani, Mahidur R. Sarker, Yinglin Xiao
* **Journal:** *IEEE Access*, Vol. 13, pp. 135969–135992, 2025.
