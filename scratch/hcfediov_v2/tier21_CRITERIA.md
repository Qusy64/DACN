# Tier 21 - switch to the episode partition (local)

Written before any tier-21 run. User decision 2026-12-18: every Trust-IoV experiment uses the episode partition
from now on (harness partition='episode', episode_len 3, Dirichlet over episodes, seed 42).

Fixed: V4 calibrated (fednh + cb + int8 top-10% both directions + ema 0 + calibration + prototype fraction 0.25),
Trust-IoV 4-class, EPISODE partition, K=100, StandardMLP, 30 rounds, valtail, eval stride 10, seed 42.

Runs (MLP, alpha 0.01 / 0.1 / 0.5):
- E512   protocol batch 512, train stride 2 (episode reference, the V4E setting)
- E64    local batch 64, train stride 1 (the tier-14/15 change, now on episodes)
- AWS    E64 + FedAwS-style spreadout (as tier 20)
- GEN    E64 + FedGen-style class generators (as tier 20)

Questions and rules (single seed, exploratory):
Q1 does batch 64 + stride 1 also help on episodes? Yes if E64 - E512 mean gain >= +0.03 and no cell below -0.02.
Q2 AWS and GEN vs E64: promising if (alpha 0.01 gain >= +0.05 and alpha 0.1, 0.5 each >= -0.02)
   or (mean gain >= +0.03 and no cell below -0.02).
Target check reported: alpha 0.01 >= 0.50, alpha 0.1 and 0.5 >= 0.65.
