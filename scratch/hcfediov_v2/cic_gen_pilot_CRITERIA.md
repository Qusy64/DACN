# CIC-IoV2024 class generator pilot

## Question and decision rule

Does input-space, class-conditional Gaussian augmentation improve the calibrated
HC-FedIoV V4 fleet score under severe label skew? This is a single-seed,
training-derived validation pilot.

The generator passes if its round-10 calibrated macro F1 is at least 0.05
higher than the matched control and none of the five attack classes loses
more than 0.10 recall. Otherwise it fails the screening rule. Report both
scores, all class recalls, and any adverse result. A passing result warrants
replication; it does not establish a test-set gain.

## Fixed setup

- CIC-IoV2024, 100 StandardMLP clients, Dirichlet alpha 0.01, seed 42.
- Use the existing client row map and the existing per-client chronological
  validation mode. Reserve the tail of each eligible client's assigned
  windows, with the harness's gap. Evaluate every reserved window. This
  preflight gives 224,622 training windows and 56,290 validation windows,
  with all six classes in both sets. The official test split is reserved.
- Window size 16, training stride 4, batch size 512, one full local epoch per
  round for 10 rounds, with no training-window subsampling. Use the same
  calibrated V4 recipe in both runs. Skip the optional private-client
  diagnostic to keep this pilot focused on the calibrated fleet predictor.
- Run on CPU with one thread per case and no more than two harness processes.
- The only method switch is `gen=0` versus `gen=1`. Keep the synthetic-to-real
  batch ratio at 0.5 and the covariance shrinkage at 0.1. Keep the current
  sampler, including its unbounded output.

## Input diagnostic

Rebuild the same per-class Gaussian parameters from the pilot training
windows. Draw 1,024 windows per class using a fixed independent random seed
of 42. Report the fraction of sampled input values below 0 or above 1
overall and by class. This is a separate diagnostic and does not alter
training or the pass/fail decision.
