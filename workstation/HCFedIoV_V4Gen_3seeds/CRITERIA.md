# HC-FedIoV V4 with class-conditional window generation

Fixed before the workstation-package smoke tests. The comparison is paired by dataset,
fleet composition, Dirichlet alpha, and seed. The two arms share data, assignment,
initialization, evaluation, and V4 settings. The only treatment is the generator.

- K = 100. Homogeneous means 100 StandardMLP clients. Mixed means 16 each of
  StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT, and EXLSTM, and 20 DAGSNet.
- Both arms use seeds 42, 1042, and 2042 at each of alpha 0.01, 0.1, and 0.5. The
  partition maps are fixed across seeds and arms. Run a full local epoch every round.
- Trust-IoV uses the official train/test files, four labels, five behavior features,
  length-16 windows, training and test stride 1, batch 64, and 30 rounds. Use the
  seed-42 Dirichlet episode maps (episode length 3). Each training window belongs
  to a single client. Overlapping training windows can share source rows, modelling
  observations recorded by monitoring stations with intersecting coverage.
  Trustor and Trustee are excluded from both classifiers and generators.
  Trustor remains metadata for episode grouping and the existing label definition.
  Consensus_Discrepancy is off.
- CIC-IoV2024 retains its canonical client row maps and eight processed byte
  features, window length 16, training stride 4, test stride 1, batch 512
  (DAGSNet 64), and 10 rounds.
- Use the existing V4 calibrated fleet macro-F1 as the primary outcome. Report
  both arms, the mean and sample standard deviation over the three paired seeds,
  all individual seed deltas, the final confusion matrices, and round trajectories.
  Do not choose a peak round.
- Assess each fleet separately. Trust-IoV is promising if the mean paired gain
  at alpha 0.01 is at least 0.05 and each other alpha loses at most 0.02. Report
  absolute targets of 0.50 at alpha 0.01 and 0.65 at both higher alphas separately.
  For CIC-IoV2024, any positive mean paired gain is evidence of improvement for
  that alpha. Report losses or ties and the across-alpha mean for each fleet.
  These are descriptive thresholds for this benchmark, not significance tests.
- Report trajectory stability using the number of decreasing rounds and the
  largest single-round decrease per seed. Report these for both arms.

Train-only statistics fit one Gaussian per observed class. Synthetic windows
fill locally absent classes. This is a FedGen-inspired input-space variant.
It shares class-conditional input moments and provides no formal privacy guarantee.
The official Trust-IoV split includes previously seen vehicle identities; these
results cannot establish generalization to unseen vehicles.
