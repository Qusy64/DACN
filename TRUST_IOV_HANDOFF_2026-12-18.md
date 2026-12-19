# Trust-IoV improvement handoff (2026-12-18)

Read this first if you continue the Trust-IoV work. It summarizes a long session; detailed evidence is in
`scratch/hcfediov_v2/tierNN_CRITERIA.md`, `tierNN_jobs.json`, `tierNN_report.py` and the `tierNN/` result folders.

## Standing rules (from the user; all still apply)
- Reply in Vietnamese; code and docs in English. **No abbreviations in replies** (spell out terms and metrics).
- MANDATORY protocol: CIC-IoV 10 rounds, Trust-IoV 30 rounds; full local training every round; only the FL method
  changes. A client may only use rows of its own partition. Any Trust-IoV protocol change applies to ALL methods.
- **Partition (user decision 2026-12-18): every Trust-IoV experiment uses the EPISODE partition from now on**
  (harness `partition='episode'`, `episode_len=3`, project Dirichlet partitioner applied to episodes, seed 42).
  Always state the partition in criteria files and reports. Never change a protocol setting without telling the user.
  (Tiers 14-20 silently used the row Dirichlet maps; the user was upset about this.)
- **Current Trust-IoV input rule (user decision): vehicle identifiers are metadata only.**
  Keep Trustor and Trustee for episode grouping, existing ground-truth construction, and attribution of
  predictions to vehicles. Exclude both identifiers and identity encodings from every model input,
  the class generator inputs and statistics, and prediction-time scoring. Use the same
  five behavior features in training, evaluation, and all method comparisons.
  A model may be unable to generalize to unseen vehicles even with explicit identifiers excluded.
- Scores first, cost later. Target: alpha 0.1 and 0.5 >= 0.65 Macro-F1; alpha 0.01 acceptable just above 0.5
  only if alpha 0.1/0.5 are high. Instructor wants higher Trust-IoV scores; final method is V4 calibrated.
- Write pass/fail criteria BEFORE running; never relax them; report negative results faithfully.
- Local runs: CPU only, at most 2 parallel harness processes. Stop only processes you started.
- Workstation: the user uploads and submits everything (scp from WSL, remote root `/datastore/quyennh/VanQuy`,
  host `quyennh@hpc.uit.edu.vn`). Label REAL SUBMISSION commands. >= 1 hour between submissions, <= 3 running jobs,
  always `#SBATCH --time=72:00:00`. The account is shared with other projects' jobs: cancel only by job id,
  never `scancel -u`. Non-interactive `ssh host "squeue"` fails (no login profile): log in first or use `bash -lc`.
- Cost = communication + client compute + server compute.

## Key facts learned
- V4 calibrated = FedNH base + class-balanced CE + int8 top-10% compression both ways + calibrated server head
  (CCVR-style) + prototype pass on 25% of windows; mixed fleet adds group averaging + shared auxiliary MLP.
- Historical Trust-IoV scores in this handoff use 16-row windows with seven features,
  including Trustor and Trustee. The current user decision supersedes that input configuration.
  Reproduce the baseline and generator comparison using five input features and a matched split
  before making claims about behavior-based detection.
- The four-class label is strongly tied to Trustor identity. On the existing split, an identity
  lookup built from training labels is a shortcut. Excluding identifiers prevents direct lookup
  by the classifier. An additional evaluation on held-out vehicle identities is required before
  claiming generalization to unseen vehicles.
- Local input audit: after label construction, permuting Trustor and Trustee left the
  five-feature inputs and labels identical for 512 training and 512 test windows.
  It also left the generator's class parameters and all six initialized backbones'
  scores identical on the checked inputs. This was a wiring check, not a training run.
  All 19 Trustor identities in the official test set appear in the training set.
- Original centralized experiment (0.9+) is NOT comparable: Adam, Reciprocal_Praise + Consensus_Discrepancy
  (uses the Trustee mean), full train set, official test. Call tier-13 pooled numbers "ceiling with the V4 recipe".
- Tier 13 (episode partition, pooled clients = centralized with V4 recipe): MLP 0.756, 1D-CNN 0.775, GRU 0.718,
  EXLSTM 0.761, DAGSNet 0.805, mixed weighted 0.775. Balanced labels recover little -> splitting/undertraining
  matters more than label skew.
- At alpha 0.01, 84/100 clients hold one class; the encoder collapses attack classes (tier 18 diagnostics).
  Anchor collapse is a symptom, not the cause (tier 20: fixed orthogonal anchors still collapse features).

## Tier results (MLP, seed 42, final-round calibrated Macro-F1, alpha 0.01 / 0.1 / 0.5)
ROW partition (tiers 14-20, reference only now):
- V4 batch 512 stride 2: 0.380 / 0.445 / 0.464; batch 64: 0.339 / 0.599 / 0.592; batch 64 + stride 1: 0.326 / 0.615 / 0.608.
- Tier 17 skew-aware steps, tier 19 step-normalized averaging (FedNova-style): FAIL.
- Tier 20: FedRS 0.5 0.323/0.538/0.607 (hurts), fixed anchors 0.279/0.597/0.623, FedAwS-style spreadout
  0.330/0.639/0.616, FedGen-style generators 0.363/0.623/0.572. All FAIL the pre-set rules.
EPISODE partition (tier 21, `tier21_CRITERIA.md`, `python -B scratch/hcfediov_v2/tier21_report.py`):
- E512 (batch 512, stride 2): 0.437 / 0.564 / 0.545.
- E64 (batch 64, stride 1): 0.349 / 0.536 / 0.645 -> Q1 FAIL (batch 64 + stride 1 does NOT help on episodes overall).
- AWS on E64: 0.336 / 0.532 / 0.657 -> FAIL.
- **GEN on E64: 0.749 / 0.711 / 0.679 (mean 0.713) -> PASS, gains +0.400 / +0.175 / +0.034 over E64;
  meets the user target on this single seed.** Alpha 0.01 recall: BENIGN 1.00, ON_OFF 0.70, OPPORTUNISTIC 0.57,
  SELF_PROMOTING 0.65. Sanity flag: the score RISES as skew grows (0.01 > 0.1 > 0.5), likely because clients with
  more absent classes train on more synthetic windows, i.e. the shared class Gaussians carry much of the signal.
  Verify before claiming: seeds 1042/2042, GEN on the E512 base, mixed fleet and other architectures, and a check
  that eval windows (valtail, after the train tail) never feed the generators (episode frame = train part only).
  Privacy caveat to tell the user: GEN shares aggregated input-space class statistics (mean + covariance of
  flattened windows; ~30 KB upload per client once, ~103 KB download once) - weaker than sharing models only.

## Behavior-only local pilot

- Four CPU cases completed under the same episode map: four classes, 100 StandardMLP clients, alpha
  0.01, seed 42, batch 64, training stride 1, 30 rounds. Fit preprocessing on the training prefix only.
  All cases used 125,619 real training windows, 3,140 validation windows, and all local batches.
  The official test file was not loaded. See `scratch/hcfediov_v2/trust_behavior_pilot_CRITERIA.md`
  and `scratch/hcfediov_v2/trust_behavior_pilot/`.
- Round-30 calibrated macro F1: with identifiers, 0.3447 without the generator and 0.7513 with it;
  with behavior features only, 0.2031 and 0.6335. The behavior-only gain of +0.4304 meets the
  predeclared +0.05 screening criterion and the behavior-only final score meets the 0.50 target.
  Excluding identifiers costs 0.1178 macro F1 in the generator pair. All method comparisons
  for the behavior-based task must use the five behavior features.
- With identifiers excluded, the generator changes benign recall from 0.3413 to 0.9658,
  on-off recall from 0.2162 to 0.6216, opportunistic recall from 0.5574 to 0.6230,
  and self-promoting recall from 0.5556 to 0.5481. This remains a one-seed validation result;
  replication and vehicle-held-out generalization are unverified.
- Consensus_Discrepancy follow-up: on the matched identifier-free pilot, adding the
  feature changed round-30 calibrated macro F1 from 0.2031 to 0.2272 without
  the generator, and from 0.6335 to 0.6282 with the generator. Generator gain with
  the feature was +0.4010. Without the generator, self-promoting recall fell
  from 0.5556 to 0.1333. See `scratch/hcfediov_v2/trust_consensus_pilot_CRITERIA.md`.
  The training-only reference table contained 84 distinct values for 84 Trustee
  identities after float32 conversion. Keeping Total Trust and its difference
  from this reference makes the reference recoverable in principle, so it can
  act as an indirect identity feature. Treat consensus as an experimental
  variant and retain the prior behavior-only configuration as the primary
  candidate.

## Harness options added this session (`scratch/hcfediov_v2/harness.py`, all off by default;
## each "off" run was checked identical to the previous harness; backups harness_tierNN_backup.py)
`balanced`, `pool` (tier 13), `local_batch` (14), `train_stride` (15), `--device` + `prox_mu` (16),
`skew_steps` (17), `dump_final` diagnostics (18), `nova` (19), `gen`/`gen_ratio`/`gen_shrink` (FedGen-style input
generators) and `aws`/`aws_steps`/`aws_margin` (FedAwS-style anchor spreadout) (20). `runner.py jobs.json 2` runs jobs.

## Workstation state
- Job 464059 (tier-16 grid, ROW partition) was CANCELLED by the user on 2026-12-18. No Trust grid job is queued.
- New package `workstation/HCFedIoV_TrustGrid16E` (same 180-run design, episode partition; builder
  `python hpc/prepare_trust_grid16.py --episode [--zip]`, criteria `scratch/hcfediov_v2/tier16E_CRITERIA.md`)
  is BUILT but NOT smoke-tested and NOT zipped. Given tier 21 (E64 fails, FedRS hurt on rows, GEN strong),
  the 16E grid design is probably outdated: discuss with the user before shipping; a GEN-centred grid
  (GEN on/off x batch 512/64 x cells, plus seeds) is likely more useful. Smoke test before shipping:
  `grid_runner.py --jobs <subset> --smoke --rounds 1 --device cpu --workers 2`, then fresh-extraction SHA256SUMS.
- Other deferred items: tier-14 seed runs (stopped by user), binary-label baselines, restore packages,
  final V5 package and a full baseline rerun on the episode partition for the paper.

## Suggested next steps (updated 2026-12-19)
- Tier 21 is complete. The seven-feature tier-21 scores are historical; the behavior-only pilot above is the
  current evidence. The `HCFedIoV_TrustGrid16E` package is superseded by the V4Gen release and must not be shipped.
- Current experiment: HC-FedIoV V4Gen paired benchmark, release `workstation/releases/HCFedIoV_V4Gen_3seeds.zip`.
  Run record and audit checklist: `docs/run_handoffs/HCFedIoV_V4Gen_3seeds.md`. Next action: audit the
  workstation output once the user provides Slurm job IDs, logs or a backup under `HPC_Backups/`.
