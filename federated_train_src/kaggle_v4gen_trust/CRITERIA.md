# HC-FedIoV V4Gen on Trust-IoV

Freeze these criteria before any Kaggle benchmark run. They restate the Trust-IoV
part of the frozen workstation release `workstation/HCFedIoV_V4Gen_3seeds`
(CRITERIA.md and suite.json); the Kaggle notebook embeds that release's code
unchanged apart from input paths and session segmentation.

- Partition: the seed-42 Dirichlet episode maps (episode length 3), one map per
  alpha, the same for all training seeds and both arms. Each training window
  belongs to a single client; overlapping windows can share source rows.
- K = 100. Homogeneous means 100 StandardMLP clients. Mixed means 16 each of
  StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT and EXLSTM, and 20
  DAGSNet.
- Official train/test files, four labels, five behavior features (Experience,
  Frequency and Timeliness of Interaction, Quality of Received Message, Total
  Trust). Trustor and Trustee are metadata only. Consensus_Discrepancy is off.
- Window length 16, training and test stride 1, batch 64, one full local epoch
  per round, 30 rounds. A session segment stops only after a checkpoint and keeps
  the original 30-round horizon and final-round diagnostics.
- Both arms at alpha 0.01, 0.1 and 0.5 and seeds 42, 1042 and 2042. The generator
  (class-conditional Gaussian windows for locally absent classes) is the only
  treatment within a pair.
- Primary outcome: calibrated fleet macro-F1 at round 30. Report both arms, the
  mean and sample standard deviation over the three paired seeds, every seed
  delta, final confusion matrices and round trajectories. Do not choose a peak
  round.
- Trust-IoV is promising for a fleet if the mean paired gain at alpha 0.01 is at
  least 0.05 and each other alpha loses at most 0.02. Report the absolute targets
  of 0.50 at alpha 0.01 and 0.65 at both higher alphas separately. These are
  descriptive thresholds, not significance tests.
- Report trajectory stability: the number of decreasing rounds and the largest
  single-round decrease per seed, for both arms. Report negative results.
- The official split includes previously seen vehicle identities; results cannot
  establish generalization to unseen vehicles. The generator shares
  class-conditional input moments and gives no formal privacy guarantee.
- Local CPU smoke tests use reduced samples and rounds and are evidence only of
  the pipeline: both arms train, checkpoints and reports are written, and a
  resumed run matches an uninterrupted one.
