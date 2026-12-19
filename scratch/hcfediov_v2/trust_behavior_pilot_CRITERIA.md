# Trust-IoV behavior-only local pilot

## Questions and decision rules

The primary comparison is the change in round-30 calibrated macro F1 when the
class generator is enabled with vehicle identifiers excluded from the model
and the generator. The pilot meets the exploratory gain threshold if this
delta is at least 0.05. Report whether the behavior-only generator reaches
0.50, the existing absolute target for alpha 0.01.

The secondary comparison is the change when identifiers are excluded, with
the generator enabled in both cases. Report the signed delta and all four
class recalls for every case. Keep the separate no-generator comparison as
context. An identifier-enabled case is an audit comparator only. Report
regressions even if the primary threshold is met.

## Held fixed

- Trust-IoV, four existing labels, 100 StandardMLP clients, seed 42, Dirichlet
  alpha 0.01, and the existing episode assignment with episode length 3.
  Window size 16, training stride 1, real batch size 64, 30 rounds, one full
  local epoch per round, and no training-window limit.
- Use the chronological validation tail within the original training file,
  with the existing 16-row gap and evaluation stride 10. Fit preprocessing
  and label encoding on the prefix used for training, and calculate generator
  statistics solely from the assigned training windows. The official test file
  is reserved.
- Use the same calibrated HC-FedIoV V4 configuration for all four cases.
  Toggle only Trustor/Trustee inputs and the class generator. When vehicle
  identifiers are excluded, neither the backbone nor the generator receives
  them. Use a synthetic-to-real ratio of 0.5 and covariance shrinkage of 0.1.
- Run on CPU with one thread per case and at most two cases at a time. The
  final calibrated fleet score is the primary endpoint. The optional local
  model evaluation is outside this pilot.

These comparisons use one seed and known vehicle identities in the validation
tail. They measure the contribution of the generator and the explicit
identifiers under this split. They do not establish performance on unseen
vehicles.
