# Tier 11 pre-set criteria (written before any tier-11 result, 2026-12-17)

Question: does the "episode" partition (type 2 by episodes: windows cut on the contiguous train stream, whole episodes
of windows assigned by the project's Dirichlet partitioner, seed 42, episode length 3 timestamps) raise HC-FedIoV V4
calibrated on Trust-IoV, compared with the current row partition? Everything else is identical (V4 config, 30 rounds,
per-cell max_train / eval_stride, valtail validation = last 20% of the train timeline, cut like the test set).

Cells: the 7 Trust cells used since tier 7. Seeds 42, 1042, 2042. Labels: binary (IsAttacking) and 4-class.
Baselines: binary rows = tier9 (s42) + tier11 ROWBIN (s1042, s2042); 4-class rows = tier7 V4 (s42, s1042, s2042).
Metric: final-round calibrated fleet Macro-F1 (cal_global), mean over 7 cells x 3 seeds, per label.

Promising (worth taking to the instructor) for a label if ALL hold:
1. mean gain >= +0.05 Macro-F1;
2. mean MCC also higher;
3. total number of round-to-round falls > 0.05 not higher.
Always reported: per-cell means, ATTACK / per-class recall, Trustor-shuffle drop (ID reliance), distance to the
instructor targets (binary ~0.8, 4-class 0.6-0.65), row duplication of the partition.
Caveat stated up front: validation windows are contiguous like test, so a partition whose training windows are also
contiguous is expected to benefit; that is the hypothesis being tested, not a leak (no validation rows are used).
