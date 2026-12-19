# Inherited FedSA benchmark qualifications


Primary FL source: Zhou et al., FedSA: A Unified Representation Learning via
Semantic Anchors for Prototype-based Federated Learning, AAAI-2025.
`Paper/Cac_Pp_lienquan/FedSA.pdf` pages3-5 were rendered and reviewed, including
the separate extractor/classifier interface, semantic anchors and Eqs.(5)-(10).
The existing `FedSA_EXLSTM_implementation.md` contains the earlier assessment.
No new author implementation or training schedule was recovered in this task.

The original FedSALoss, FedSAClient and FedSAServer source is byte-identical.
This retains classification, anchor regularization, margin-enhanced contrastive
learning and head calibration, with lambda1=0.1/lambda2=0.01/lambda3=1.0. Clients
keep private models and persistent Adam optimizers at lr0.001, weight_decay1e-4,
clip1.0 and E1. Post-step prototype extraction remains in training mode during
the last local epoch. Server sample-count weighted class prototypes update
anchors through alpha0.9 EMA. Model weights are not averaged or broadcast.

The existing benchmark's fidelity qualifications remain explicit:

- Printed Eq.(5) sums class distances; code averages classes present in each
  minibatch. Margins/prototypes use minibatch estimates.
- Uploaded prototypes mix successive optimizer states and dropout draws,
  rather than a complete frozen end-of-training feature pass.
- The paper describes a trainable anchor embedding; the notebook initializes
  it under no_grad and thereafter uses EMA. Its author training schedule is
  not established by this task.
- The notebook's conventional per-class count-weighted average omits the
  additional outer client-count factor printed in Eq.(3).
- Class-balanced focal classification, Adam and the controlled IoV data pipeline
  retain the existing benchmark recipe rather than the entire image experiment.

This integration preserves that recipe and its core components. It is not an
unqualified exact reproduction of every printed equation or recovered author
code. No score-improvement mechanism, optimizer change or loss retuning was added.

