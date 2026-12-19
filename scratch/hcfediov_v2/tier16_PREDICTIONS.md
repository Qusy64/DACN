# Tier 16 predictions (written 2026-12-18 while job 464059 was pending, before any tier-16 result)
Purpose: record expectations so they can be checked honestly against the grid. Not used by the selection rules.
Reference (tier 15, V4, batch 64, stride 1, seed 42): MLP a0.01 0.326, MLP a0.1 0.615, MLP a0.5 0.608,
GRU a0.1 0.592, mixed a0.1 0.517 -> 5-cell mean 0.532. Ceiling (tier 13): MLP 0.756, GRU 0.718, mixed 0.775.

| Factor | Predicted effect on V4 (5-cell mean) | Predicted selection | Confidence |
|---|---|---|---|
| batch 32 vs 64 | +0.00 to +0.02; a0.1/a0.5 and mixed up a little, a0.01 down | base step fails +0.03 alone | medium |
| Consensus_Discrepancy | +0.02 to +0.06, mostly MLP (smooth Trustee mean easier than a raw ID scalar) | may pass step 1 | low |
| server momentum 0.9 | large swing either way; more falls (compression error feedback + calibration) | dropped (falls or no gain) | low |
| FedRS 0.5 | a0.01 +0.03 to +0.08, other cells about 0 | kept through the a0.01 rule | medium |
| FedProx 0.01 | within +-0.01 (proximal term is tiny with few local steps) | dropped | medium-high |

Best-guess chosen configuration: Consensus_Discrepancy on (batch 64 or 32) + FedRS.
Best-guess 5-cell mean: 0.56-0.60; a0.01 stays the weakest cell (about 0.35-0.42); V4 stays ahead of FedNH.
The 0.6 target on the 5-cell mean: borderline, more likely not reached because of a0.01.
