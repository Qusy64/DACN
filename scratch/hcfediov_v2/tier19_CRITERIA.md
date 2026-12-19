# Tier 19 pre-set criteria (written before any full tier-19 result; only 2-4 round smoke runs were seen)
Question: does step-normalized averaging (FedNova-style) stop BENIGN-heavy clients (about 77 local steps per round at
alpha 0.01) from dominating attack-only clients (about 2 steps), and lift alpha 0.01 without hurting 0.1 / 0.5?
Mechanism (V4 server side): delta_i = client model - global; a_i = FedNova effective steps for tau_i local SGD steps
with momentum 0.9; new global = global + median_i(a_i) * mean_i(delta_i / a_i) on trainable parameters, plain mean on
buffers. Equal client weights as in V4; the median (not FedNova's data-weighted mean) is used because a mean scale
amplified 1-step clients about 100x and diverged in a 2-round smoke run. Each client uploads its step count (4 bytes).
Fixed: V4 calibrated, Trust-IoV 4-class, 7 features, row partition, K=100, seed 42, valtail validation, 30 rounds,
local batch 64, train stride 1, full local epoch. Cells: MLP alpha 0.01 / 0.1 / 0.5.
Reference: tier 15 V4 batch 64 stride 1 (MLP a0.01 0.326, a0.1 0.615, a0.5 0.608).
Primary metric: final-round calibrated Macro-F1. Delta = variant - reference.
Promising: alpha 0.01 Delta >= +0.05 AND alpha 0.1 Delta >= -0.02 AND alpha 0.5 Delta >= -0.02.
Reported regardless: anchor-head (uncalibrated) score, per-class recall, falls > 0.05, the final-round diagnostics
(confusion matrix, class geometry) and the user target (a0.1 and a0.5 >= 0.65, a0.01 > 0.5).
