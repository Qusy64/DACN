# Tier 16E pre-set criteria (tier-16 design, episode partition; written before any tier-16 or 16E result)

Change from tier 16 (2026-12-18, user decision): every run uses the EPISODE partition (harness
partition='episode', episode_len 3, project Dirichlet partitioner over episodes, seed 42) instead of the
row Dirichlet maps. Factors, cells and selection rules are unchanged.

Question: which combination of Trust-IoV protocol changes and V4 mechanisms brings V4 closest to the
same-recipe ceiling (MLP 0.756, mixed-fleet weighted 0.775; tier 13)?

## Fixed for every run
Trust-IoV, 4-class label, 7 federated features (Trustor, Trustee, 5 behaviour features) unless Consensus_Discrepancy
is switched on, EPISODE partition (Dirichlet over episodes, episode_len 3), K=100, seed 42, valtail validation (train on the first 80% of
the train timeline, evaluate on stride-1 windows of the last 20%; the test set is not touched), 30 rounds,
1 local epoch, full local training, train stride 1 (working setting chosen 2026-12-18).
Cells: MLP alpha 0.01 / 0.1 / 0.5 and GRU alpha 0.1 (all windows); mixed alpha 0.1 (256 windows per client,
harness approximation, same row coverage as tiers 14-15).

## Factors (full factorial, 180 runs)
Protocol (applies to every method):
- local batch: 64 or 32 (every architecture)
- Consensus_Discrepancy: off or on (Total Trust minus the Trustee's mean Total Trust, computed from each client's
  own training rows and summed at the server; one-off upload of per-Trustee sums and counts)
V4 mechanisms (V4 only), values fixed from the original papers, not tuned:
- server momentum (FedAvgM, Hsu et al. 2019): server learning rate 1.0, momentum 0.9
- restricted softmax for locally absent classes (FedRS, Li and Zhan, KDD 2021): absent-class logit scale 0.5
- proximal pull toward the received model (FedProx, Li et al., MLSys 2020): mu 0.01
Methods: V4 calibrated (cb, int8_topk up/down, ema 0, calibrate, proto_fraction 0.25; mixed: shared auxiliary MLP,
weight 0.5) with all 8 mechanism combinations; plain FedNH (no compression).
Runs: 4 protocol bases x (8 V4 + 1 FedNH) x 5 cells = 180.

## Primary metric
Final-round Macro-F1 of each method's deployed output (V4: calibrated global; FedNH: global), on valtail.
M(config) = mean over the 5 cells. Falls(config) = total round-to-round drops > 0.05 over the 5 cells.

## Selection rules
Step 1, protocol (method-neutral). Reference base = batch 64, Consensus_Discrepancy off.
  P(base) = mean of M(V4 without mechanisms) and M(FedNH) on that base.
  A base replaces the reference only if P(base) - P(reference) >= +0.03; among passing bases take the highest P.
Step 2, single V4 mechanisms on the chosen base, each compared with V4 without mechanisms on that base.
  A mechanism is kept if (mean gain >= +0.02) or (alpha 0.01 cell gain >= +0.05 and mean gain >= -0.01),
  and it adds at most 3 falls.
Step 3, combination. The configuration with exactly the kept mechanisms (present in the factorial grid) is chosen if
  its M is at least the best single kept mechanism's M - 0.01 and it adds at most 3 falls over V4 without mechanisms;
  otherwise the best single kept mechanism is chosen. No kept mechanism -> V4 without mechanisms.
Step 4 (separate submission after this one): seeds 1042 and 2042 for the chosen V4 configuration, V4 without
  mechanisms and FedNH on the chosen base.

## Reported regardless
The full factorial table (ablation), per-class recall, falls, client seconds per round, upload/download bytes,
consensus bytes, and the gap to the ceiling. The instructor target (0.6-0.65) is reported as reached or not, and is
never used to change these rules. GPU training is not bit-identical to CPU; the pilot at job start records the
CPU-GPU difference.
