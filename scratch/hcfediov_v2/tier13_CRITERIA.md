# Tier 13 pre-set criteria (written before any tier-13 result)
Question: where is the gap between V4E federated scores (~0.44-0.56) and what the data allows?
Setup: V4 calibrated recipe (fednh, cb, ema 0, calibrate, proto_fraction 0.25), 4-class label, Trust-IoV, episode partition,
valtail validation, seed 42, 30 rounds, 1 local epoch per round (unchanged). Reference = tier 11 EPMULTI seed 42, K=100:
MLP alpha 0.01 / 0.1 (all windows), mixed alpha 0.01 / 0.1 / 0.5 (128 windows per client, harness approximation).
D1 centralized ceiling ("pool"): all clients' training windows pooled into ONE client, same recipe, no compression,
30 epochs (= 30 rounds x 1 epoch: every window seen as often as in federated training). One run per architecture (6).
  C_mixed = fleet-weighted mean of the 6 (16 MLP, 16 1D-CNN, 16 GRU, 16 BERT, 16 EXLSTM, 20 DAGSNet).
  Extra: MLP pooled with the 128-per-client cap, to show how much the mixed-fleet cap alone costs.
D2 balanced partition ("balanced"): same 100 clients, each class's episodes shuffled (seed 42) and dealt round-robin,
so every client holds every class in global proportion. Removes label skew AND quantity skew together (not separable here).
  Runs: MLP homogeneous (all windows), mixed fleet (128 cap, shared auxiliary MLP), V4 compression int8_topk up/down.
Primary metric: final-round calibrated Macro-F1 (cal_global). F = mean of the Dirichlet references of that fleet.
R1: C < 0.60 -> the neural recipe / window itself is a bottleneck; federated changes alone cannot reach the target.
R2 (only if C - F >= 0.05): S = (B - F) / (C - F).
   S >= 0.5 -> heterogeneity (label + quantity skew) is the main cause of the gap -> improve skew handling.
   S < 0.5 and C - B >= 0.05 -> splitting into 100 clients / aggregation is the main cause -> improve aggregation.
Reported regardless: uncalibrated global score, best round, per-class recall, falls > 0.05 between rounds, run time.
Thresholds are fixed here and are not changed after results.
