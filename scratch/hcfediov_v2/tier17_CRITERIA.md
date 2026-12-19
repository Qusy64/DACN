# Tier 17 pre-set criteria (written before any tier-17 result)
Question: does "a client holding fewer classes takes fewer local steps" (skew-aware local steps) lift alpha 0.01
without hurting alpha 0.1 / 0.5, and how much client computation does it save?
Fixed: V4 calibrated, Trust-IoV 4-class, 7 features, row partition, K=100, seed 42, valtail validation, 30 rounds,
local batch 64, train stride 1 (same as the tier-15 V4 reference). Cells: MLP alpha 0.01 / 0.1 / 0.5.
Mechanism: f = locally present classes / 4; optimizer steps per round scaled by f.
  'batch'    : every window is still used every round (full local epoch), batch size 64 / f.
  'truncate' : batch 64, the epoch stops after ceil(f x batches) steps (exception to the full-training rule;
               the user asked to test it, 2026-12-18).
Reference: tier 15 V4 batch 64 stride 1 (MLP a0.01 0.326, a0.1 0.615, a0.5 0.608).
Primary metric: final-round calibrated Macro-F1. Delta = variant - reference.
Promising: alpha 0.01 Delta >= +0.05 AND alpha 0.1 Delta >= -0.02 AND alpha 0.5 Delta >= -0.02.
Reported regardless: local steps per round, client training seconds, per-class recall, falls > 0.05, and the user
target (a0.1 and a0.5 >= 0.65, a0.01 > 0.5) as reached / not reached.
