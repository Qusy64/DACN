# FedKD K=500 mixed-fleet workstation suite

One job runs 18 cases across CIC-IoV2024 (10 rounds), Trust-IoV (30 rounds),
Dirichlet alpha 0.01, 0.1, and 0.5, and seeds 42, 1042, and 2042. Each case
starts with fresh models. All 500 clients participate every round. The
six audited K=500 maps are fixed across training seeds. Client IDs 0–79
use StandardMLP, 80–159 Standard1DCNN, 160–239 StandardGRU, 240–319
LightweightBERT, 320–399 EXLSTM, and 400–499 DAGSNet.

## Method and IoV settings

- [FedKD Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018897/#Sec13),
  Eqs. (1)–(9) and Algorithm 1, are the implementation target. Each
  client trains its private teacher and a copy of a common student from
  the same labeled minibatch. Each loss combines task cross-entropy with
  directional KL divergence and hidden-state MSE, weighted per example
  by the inverse sum of both task losses. A floor of 1e-8 prevents division
  by zero. Each model differentiates its own loss and the private projection
  receives both loss gradients.
- A client updates its teacher and projection locally, then uploads its
  student gradients. The server reconstructs and equally averages the
  gradients and compresses the result for download. All students take an
  identical SGD update, represented by one shared model in the simulator.
  These are gradient exchanges as in Algorithm 1. The authors' repository
  (commit 9b9e63f6e20f33566d907572c064307653b767e0, run.py) implements the
  exchange with student parameter deltas. The private teacher alone is
  used for held-out inference.
- Both directions apply SVD to nonzero matrix gradients using the smallest
  rank that retains strictly more than the scheduled squared singular-value
  energy. Bias gradients and all-zero matrices are sent dense. The student
  gradient layout and the rank field convention are fixed. Thresholds
  0.95 and 0.98 and the linear schedule progress r/R come from the authors'
  code. In-process simulation measures application payloads and has no
  encrypted network transport.
- The specification is silent on the student for these IoV inputs. The
  selected student is a 64-unit ReLU MLP with a 32-dimensional embedding
  and shared linear head. A private linear map projects its embedding to
  the teacher's canonical 128-dimensional embedding. The student has no
  attention maps, so Eq. (5) uses only its available hidden-state term.
  Both learning rates are 0.01 with plain SGD.
- Each communication round uses one minibatch per client, consistent with
  Algorithm 1's synchronization after the student gradient. The benchmark
  uses 16-frame windows and minibatches of up to 512 windows, or 64 for
  DAGSNet. A deterministic per-client shuffle provides the next minibatch
  each round and reshuffles when exhausted. Partial batches are retained.
  BatchNorm uses running statistics in singleton batches. The common
  held-out set uses batches of 512.

## Outputs and workstation resources

Each dataset has an Excel workbook with Overview, Round-by-Round, and
Confusion Matrix. Overview reports each seed's final scores and the
three-seed mean and sample standard deviation, for the fleet and each
backbone. Fleet Macro-F1 averages individual client scores. Matrices
preserve average client counts at full precision and display whole numbers.

Case JSON records client training windows, local steps, payload dtype,
uplink and downlink ranks and bytes, and training, compression, server,
student update, and evaluation timings. Payload bytes count actual tensor
elements and a four-byte rank or dense sentinel per matrix. The initial
distribution of shared student weights is measured separately. Teacher
inference has no protocol transfers. Workstation VRAM is recorded per case.

Keep each round's global student checkpoint and the latest private
teachers, projections, and RNG states. Earlier completed cases are skipped
on resume. Budget about 25 GiB of project storage for results plus space
for a temporary checkpoint during an atomic save. Check the 60 GB project
limit. Verify a complete laptop backup before cleanup.

The proposed allocation uses `small`, one `1g.18gb` MIG slice, four CPUs,
16 GiB host RAM, and a 72-hour limit. The completed K=100 suite logged 10.16
hours of round time and peaked at 0.83 GiB of reserved CUDA memory. Scaling
evaluation, upload compression, and server aggregation by five, with other
costs held fixed, projects about 50 hours. Full K=500 CUDA runtime and peak
memory remain unmeasured. Verify the archive checksum, extract under the
project root, and use the environment referenced by `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/FedKD_mixed_k500_3seeds
bash submit.sh --dry-run
```

**REAL SUBMISSION.** After reviewing the allocation and observing the one-hour
submission interval and account limits, `bash submit.sh` queues one job for
the 18 cases. `bash submit.sh --resume <run_id>` queues a continuation from
the latest completed round. Monitor the returned job ID using `squeue`
and `sacct`. Check `slurm.out`, `slurm.err`, `status.json`, and
`coverage.json` in the suite directory.

## Local validation

```powershell
python -B suite.py local --output <separate-local-output-directory>
```

The local command runs all 18 cases for two rounds by default, with up to
four real training windows per client and four test windows per class. Pilot
workbooks are labeled. Evaluation uses `torch.no_grad()` so model buffers
remain writable after device transfers.
