# FedSA DAGSNet seed42: local acceptance recheck

Date: 2026-11-20. The user explicitly required local validation before any
additional workstation submission. No SSH connection or Slurm job was made.

The delivered ZIP was verified and extracted to an owned temporary directory.
Its SHA256 remains
`5dac553162efeae879779b61f1e295826165115633b3570f3b139acf365cb9c7`.
Every packaged file matched its manifest. The production package and Kaggle
notebook were not changed.

The actual extracted `run_case.py` was executed in separate local Python
processes on CPU for four cases: CIC-IoV2024 and Trust-IoV, each at K10 and K100,
all at seed42, alpha0.5, batch64 and one round. Inputs were small synthetic
fixtures with the canonical schemas and all clients active. These are explicitly
labeled pilots, not the T10/T30 real-data benchmarks.

All four cases completed training and created JSON, Excel, representative round
checkpoints and the final compressed fleet. The workbooks reopened and their
final Macro-F1 matched JSON within1e-12 serialization tolerance. Every packed
client was restored and its model tensors were finite. Re-evaluation of the
entire restored fleet exactly matched every saved evaluation metric.

The first acceptance attempt stopped on a test-only exact Excel float equality
assertion after its native training/reload completed. The assertion was changed
to a numeric tolerance, and workbook closure was placed in a finally block.
The complete four-case acceptance suite then passed. No production numerical
calculation or exporter was changed for this correction.

Evidence: `scratch/fedsa_workstation/latest_local_acceptance.json`, with its
linked evidence directory containing four logs, JSONs, small fixture workbooks
and `acceptance.json`. Temporary extracted data and training weights are removed.

This establishes bounded local CPU execution and output/reload correctness. It
does not establish GPU compatibility, real-data convergence, complete benchmark
results, full-scale memory use or runtime. No additional queue probe is requested;
the next workstation execution remains under the user's control.
