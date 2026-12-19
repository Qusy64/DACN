# Tier 14 pre-set criteria (written before any tier-14 result)
Question: if Trust-IoV gets more local update steps per round (local batch 64 instead of 512 for every architecture;
DAGSNet already uses 64), does every method improve, and does V4 gain more or less than a baseline?
Fixed: Trust-IoV, 4-class label, official row partition (Dirichlet maps), K=100, seed 42, valtail validation
(last 20% of the train timeline; the test set is not touched), 30 rounds, 1 local epoch, full local training.
Methods: V4 calibrated (fednh + cb, int8_topk up/down, ema 0, calibrate, proto_fraction 0.25; mixed: shared auxiliary MLP)
and plain FedNH (harness re-implementation of the benchmark FedNH package, no compression).
Cells: MLP alpha 0.01 / 0.1 / 0.5 and GRU alpha 0.1 (all windows); mixed alpha 0.1 (128 windows per client, harness approximation).
Primary metric: final-round Macro-F1 of each method's deployed output (V4: calibrated global; FedNH: global).
Delta_m = score(batch 64) - score(batch 512), per cell.
Q1 helps everyone: mean Delta over the 5 cells >= +0.03 for BOTH methods.
Q2 who gains more: mean(Delta_V4 - Delta_FedNH) >= +0.03 -> V4 gains more; <= -0.03 -> FedNH gains more; otherwise similar.
Q3 V4 still ahead: V4 - FedNH > 0 at batch 64 in at least 4 of 5 cells.
Reported regardless: per-class recall, round-to-round falls > 0.05, client seconds per round (compute cost), bytes per round.
The batch size 64 is fixed here (same as the existing DAGSNet setting) and is not tuned on these results.

## 3-seed addendum (written before any seed 1042 / 2042 result)
Seeds 1042 and 2042 repeat the same 20 jobs. Q1-Q3 are re-evaluated with every cell's score averaged over the 3 seeds
(42, 1042, 2042), same thresholds. Also reported: per-seed Q1/Q2 outcomes and the seed spread of each delta.
