# Trust-IoV consensus discrepancy pilot

Compare the two identifier-free behavior pilot cases with the same cases
after adding Consensus_Discrepancy. All four results must use the same episode
assignment, real training windows, validation windows and labels. Keep
100 StandardMLP clients, alpha 0.01, seed 42, episode length 3, a batch size
of 64, training stride 1, and 30 one-epoch rounds. Retain the previously
declared generator and calibrated HC-FedIoV V4 settings.

## Decision rules

- The primary endpoint is calibrated macro F1 at round 30. Report the signed
  effect of the added feature in the generator pair. A positive difference is
  an improvement in this screening experiment. Also report the change in
  each class recall, including decreases.
- Report the same feature effect in the no-generator pair and compare the
  generator gain with and without the feature. Keep the existing behavior
  pilot criterion of at least +0.05 for the generator gain and the 0.50
  absolute target at alpha 0.01.

## Data boundaries

Fit normalization on the training prefix. Construct the reference trust table
from each client's own assigned training rows, one contribution per row per
client. The existing episode protocol can include the same original row at
multiple clients, so each legitimate client copy contributes. Apply the fixed
table to the validation tail; leave the official test file unread. Neither
vehicle identifier enters the backbone or the generator. Trustee is used as
a lookup key for the training-derived reference table. This feature is
therefore vehicle-conditioned even though no identifier is included directly.

Use the same CPU setup as the behavior pilot, with at most two concurrent
cases. This is a one-seed validation result and not an unseen-vehicle test.
