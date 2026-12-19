# Tier 12 pre-set criteria (written before any tier-12 result)
Question: does the centralized feature recipe (behaviour + federated Consensus_Discrepancy, no vehicle IDs)
work in federated learning with the episode partition (contiguous windows)?
Setup: V4 calibrated (fednh, cb, int8_topk up/down, ema 0, calibrate, proto_fraction 0.25), 4-class label,
Trust-IoV, K=100, seed 42, valtail validation, 30 rounds, full local training. Cells: a0.01 MLP, a0.1 MLP,
a0.01 mixed, a0.1 mixed, a0.5 mixed. Reference = EPMULTI (episode partition, IDs kept, no consensus; tier 11).
Variants: EPCNX = consensus + drop Trustor/Trustee; EPCN = consensus + IDs kept (with ID-shuffle diagnostic).
Primary metric: final-round calibrated Macro-F1 (cal_global).
C1 (helps): mean over the 5 cells of (EPCNX - EPMULTI) >= +0.03.
C2 (stability): count of round-to-round drops > 0.05 for EPCNX not larger than for EPMULTI.
Reported regardless: EPCN vs EPMULTI, per-class recall, ID-shuffle drop for EPCN, consensus bytes.
The instructor target (0.6-0.65) is reported as reached / not reached, never used to change these criteria.
