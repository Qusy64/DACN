# FedCD on Trust-IoV, episode partition: predeclared criteria

Written 2026-12-19, before any FedCD episode result exists. Do not relax after results are seen.

## Scope (108 cases)

- Method: FedCD (Li et al., AAAI 2026), method code taken verbatim from the frozen
  notebook `federated_train_src/Src/FedCD.ipynb` (models, fusion/GMM module,
  consolidated loss, client update, server aggregation and distillation, evaluation).
- Dataset: Trust-IoV, four classes BENIGN, ON_OFF, OPPORTUNISTIC, SELF_PROMOTING.
- Fleets: homogeneous only, one backbone per case: StandardMLP, Standard1DCNN,
  StandardGRU, LightweightBERT, EXLSTM, DAGSNet.
- Client counts: K = 10 and K = 100.
- Alphas: 0.01, 0.1, 0.5. Seeds: 42, 1042, 2042.
- 6 backbones x 2 client counts x 3 alphas x 3 seeds = 108 cases, 30 rounds each.

## Data and partition (fixed, identical to V4Gen Trust-IoV)

- Inputs: five behavior features (Experience, Frequency, Timeliness, Quality of
  Received Message, Total Trust). Trustor and Trustee are metadata only, never model inputs.
- Scaling fitted on the training split only. Window 16, label of the last row.
- Train stride 1, test stride 1, full official test split every round.
- Episode partition: episode length 3, seed 42, Dirichlet over episodes.
  K = 100 maps are byte-identical to the V4Gen release maps (rebuilt and compared).
  K = 10 maps are new, built with the same builder, changing only the client count.

## FedCD server proxy (method requirement)

- FedCD needs an unlabeled server proxy set. Episode analogue of the earlier
  proxy generator: each client gives one contiguous 5% block of its own sorted
  training windows (minimum 16, generator seeded 42, clients in ascending order)
  and trains on the remaining 95%. Proxy labels are never read by training.
- Consequence, disclosed in every report: FedCD clients train on about 95% of the
  windows that V4Gen clients train on, as in the earlier FedCD campaign.

## Training settings

- Client update (protocol, same for every method): one local epoch, batch 64 for
  every backbone, Adam lr 1e-3, weight decay 1e-4, gradient clipping 1.0, full participation.
- Server (method, unchanged from the frozen Trust-IoV FedCD runs): FedAvg weighted by
  client window count, then 15 distillation steps on the proxy with J = 3, lambda 0.1,
  tau 2.0. Proxy batch 512, or 64 for DAGSNet, as frozen.
- No hyperparameter is tuned on these results.

## Primary metric and reporting

- Primary: Macro-F1 on the full test split at round 30. No best-round selection.
- Report per cell (backbone, K, alpha): mean and standard deviation over the three
  seeds, per-class recall, and the round-30 confusion matrix.
- Secondary, descriptive only: final-five-round mean Macro-F1, accuracy, MCC.
- Direct comparison with V4Gen is limited to the matching cells (StandardMLP,
  K = 100, each alpha). All other cells are descriptive.
- Negative results, collapses and failed cases are reported, never rerun to
  replace an unwanted value. A case is rerun only for an infrastructure failure,
  and the rerun is recorded.

## Validity checks before any formal run

1. Method blocks of the runner are byte-identical to the frozen notebook.
2. CPU pilot for every backbone at K = 10 and K = 100.
3. A run paused and resumed gives the same weights and metrics as an
   uninterrupted run on CPU.
4. Feature tensors equal those of the V4Gen Trust-IoV loader.
5. Every input file matches its recorded SHA-256.
