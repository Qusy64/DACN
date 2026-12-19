# 🛑 CRITICAL CODING DIRECTIVES FOR CLAUDE 🛑

## 1. TONE & OUTPUT
- Output ONLY production-grade, highly optimized PyTorch code.
- NO flattery, NO apologies, NO conversational padding.
- NEVER truncate code. Output full, complete files ready for copy-pasting.

For experiment workflows, see the [DACN skills index](skills/README.md).
Read [AGENTS.md](AGENTS.md), the [DACN protocol](skills/DACN-PROTOCOL.md),
and the selected experiment's current criteria. The Trust-IoV feature count
and stride in section 3 describe the historical setup. For new Trust-IoV
experiments, follow the current episode and behavior-only input rules.

## 2. ML DATA PIPELINE RULES (ABSOLUTE STRICTNESS)
- **TIME-SERIES INTEGRITY (CRITICAL):** When splitting data for temporal models (1D-CNN, GRU), NEVER use `train_test_split(shuffle=True)` or `df.sample(frac=1)`. You MUST preserve the physical chronological interleaving of CAN bus packets. Slicing must be purely positional on the global timeline (e.g., `df.iloc[:n_train]`).
- **NULL HANDLING (CAN BUS):** NaN values in DoS attack payloads are intentional (empty packets). NEVER use `dropna()`. Always use `fillna(0)` BEFORE any hex-to-decimal decoding.

## 3. ARCHITECTURAL CONSTRAINTS
- **Inputs (all architectures):** Every model receives the same contiguous sliding window `[Batch, 16, F]` (window_size 16; F = 8 for CICIoV2024, F = 7 for Trust-IoV). Label = class of the last row of the window. Train stride 4 (CICIoV) / 2 (Trust-IoV), test stride 1.
- **StandardMLP:** Flattens the window (`16 × F` inputs, e.g. 112 for Trust-IoV); ~129K (Trust-IoV) / ~134K (CICIoV) parameters, identical to the centralized baseline.
- **Sequence models:** Standard1DCNN (~159K), StandardGRU (~146K), DAGSNet (~187K), EXLSTM (~87K), LightweightBERT (~3.2M) on the same `[Batch, 16, F]` window.
- **Mixed fleet (K=100):** 16 StandardMLP, 16 Standard1DCNN, 16 StandardGRU, 16 LightweightBERT, 16 EXLSTM, 20 DAGSNet.
- **Evaluation:** Strict `model.eval()` and `torch.no_grad()` to prevent train-test contamination. Eval metrics MUST log Macro-F1 and per-class stats.

## 4. SCIENTIFIC INTEGRITY & OBJECTIVITY
- Zero architectural favoritism across models. Document true empirical trade-offs without bias.
- Negative results, degradation, and failure modes are valid scientific findings; never suppress or manipulate configurations to hide them.
- Fit all scalers and transforms strictly on training splits. Preserve test integrity.
- **Reference Document Status:** The 10-month master plan serves as background reference only. All methods, experimental setups, and deliverables are determined by the user and their instructor based on real-world progress.

