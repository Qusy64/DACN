# Tier 15 pre-set criteria (written before any tier-15 result)
Question: does a slower-sliding training window (train stride 1 instead of 2) help on Trust-IoV, on top of local batch 64?
Why it could: the label is the last row of a window, so with stride 2 only every other row is ever a labelled example;
rare single-row attack ratings (most OPPORTUNISTIC and ON_OFF batches) are skipped half of the time.
Fixed: same as tier 14 (7 features, 4-class label, row partition, K=100, seed 42, valtail validation with stride-1
evaluation windows, 30 rounds, 1 local epoch, local batch 64 for every architecture).
Change: train stride 1 (about 2x windows and 2x client computation per round).
Mixed cell: the harness caps windows per client; the cap is raised from 128 to 256 so it covers the same rows as
128 windows at stride 2 (a cap of 128 at stride 1 would cover half the rows and hide the effect).
Reference: tier 14 batch-64 runs (stride 2), same cells and methods (V4 calibrated, plain FedNH).
Primary metric: final-round Macro-F1 of each method's deployed output. Delta = stride 1 - stride 2.
Q1 helps everyone: mean Delta over the 5 cells >= +0.03 for BOTH methods.
Q2 who gains more: mean(Delta_V4 - Delta_FedNH) >= +0.03 V4; <= -0.03 FedNH; otherwise similar.
Q3 V4 still ahead: V4 - FedNH > 0 at stride 1 in at least 4 of 5 cells.
Reported regardless: alpha 0.01 cell vs both batch-512 and batch-64 references, per-class recall, falls > 0.05,
client seconds per round, training windows.
