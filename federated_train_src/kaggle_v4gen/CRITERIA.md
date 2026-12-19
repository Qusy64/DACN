# HC-FedIoV V4Gen on CIC-IoV2024

Freeze these criteria before any Kaggle benchmark run. The two arms share the
frozen V4 training and evaluation code, the official CIC-IoV2024 split, and the
seed-42 canonical row map. The generator is the only treatment within a pair.

- Homogeneous: 10 and 100 clients, a separate experiment for each of the six
  backbones. Mixed: 100 and 500 clients, using canonical client-ID assignment.
- Both arms at Dirichlet alpha 0.01, 0.1 and 0.5 and training seeds 42, 1042 and
  2042. The same partition map is used for all training seeds and both arms.
- Eight byte features, window length 16, train stride 4, test stride 1,
  one full local epoch per round, batch 512 (DAGSNet 64), and final round 10.
  A session segment stops only after a checkpoint. It retains the original
  ten-round horizon, including the original final-round diagnostics.
- The primary outcome is calibrated fleet macro-F1 at round 10. For each
  fleet/backbone and alpha, calculate generator minus control for each seed.
  A mean paired gain above zero counts as an improvement for that cell.
  Report ties, losses, sample standard deviations, and the mean gain across
  alphas for each fleet/backbone. The rule is descriptive.
- Report how many rounds decrease and the largest single-round decrease for
  each trajectory, along with the original overview, per-round metrics and
  labeled final confusion matrices. Incomplete cases are excluded from
  final-round tables. Report all completed cells, including negative results.
- Local CPU smoke tests pass if the delivered entry point trains both arms,
  preserves checkpoints and labeled reports, and can continue with the same
  model states and metrics as an uninterrupted test. Reduced samples and
  reduced horizons are smoke-test evidence only.
