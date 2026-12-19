# Tier 20 - mechanisms for single-class clients (local, exploratory)

Written before any tier-20 run. Not to be changed after results are seen.

## Question
At alpha 0.01, 84 of 100 clients hold one class. Tier 18 showed that the global feature space collapses
(eval prototypes of attack classes have cosine 0.88-0.99) and that the shared class anchors collapse with it
(anchor cosine 0.80-0.98, from orthogonal at round 0, through the prototype EMA). Do mechanisms designed for
single-class / missing-class clients raise alpha 0.01 without hurting alpha 0.1 and 0.5?

## Setting (fixed)
V4 calibrated (fednh + cb + int8 top-10% both directions + ema 0 + calibration + prototype fraction 0.25),
Trust-IoV 4-class, row partition, K=100, StandardMLP, local batch 64, train stride 1, 30 rounds, valtail,
eval stride 10, seed 42. Reference = tier-15 V4 b64 stride-1 runs (0.326 / 0.615 / 0.608); the harness
with every new option off was checked to reproduce earlier runs before each change.

## Variants (one change each, values from the papers or a fixed default, not tuned)
- RS   restricted softmax for locally absent classes (FedRS, Li and Zhan, KDD 2021), absent logit scale 0.5.
- FIX  control: anchors kept at their orthogonal initialization (no prototype EMA, rho = 1).
- AWS  FedAwS-style server spreadout (Yu et al., ICML 2020): after the anchor EMA the server takes 20
       gradient steps (step 0.05) on sum over class pairs of relu(nu - ||a_c - a_c'||)^2 with nu = sqrt(2),
       re-normalizing the anchors after each step. Client loss unchanged.
- GEN  FedGen-style generative knowledge sharing, in input space: every client uploads once per present class
       its window count, sum and sum of outer products (flattened 16 x 7 windows); the server forms one Gaussian
       per class (covariance shrunk 10% toward its diagonal) and sends the class generators down once. Each local
       batch is extended with round(0.5 x batch) synthetic windows drawn uniformly from the client's absent
       classes, with loss weight 1.0 (plain cross-entropy). Clients that hold every class get no synthetic windows.
       NOTE: this shares aggregated input-space statistics, a weaker privacy position than sharing only models
       and feature prototypes; it is reported as such. The one-time bytes are reported separately.

## Rules (per variant, against the reference, single seed)
- Promising if (alpha 0.01 gain >= +0.05 and alpha 0.1 and alpha 0.5 each >= -0.02)
  or (mean gain over the 3 cells >= +0.03 and no cell below -0.02).
- Not promising otherwise.
- Target check reported separately: alpha 0.01 >= 0.50, alpha 0.1 and 0.5 >= 0.65.
- Single seed: a promising variant needs seeds 1042 and 2042 (same rule on the 3-seed means) before it is adopted.
- Also reported: per-class recall at alpha 0.01, final anchor cosine and eval-prototype cosine, client time,
  extra bytes.
