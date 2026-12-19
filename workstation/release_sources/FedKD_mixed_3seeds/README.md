# FedKD mixed-fleet workstation suite

One job runs 18 cases across CIC-IoV2024 (10 rounds), Trust-IoV (30 rounds),
Dirichlet alpha 0.01, 0.1, and 0.5, and seeds 42, 1042, and 2042. Each case
starts with fresh models. The six canonical K=100 maps are fixed across
training seeds. Client IDs 0–15 use StandardMLP, 16–31 Standard1DCNN, 32–47
StandardGRU, 48–63 LightweightBERT, 64–79 EXLSTM, and 80–99 DAGSNet.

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
on resume. Budget about 5 GiB of project storage for one suite, including
temporary checkpoint writes. Verify a complete laptop backup before any
cleanup.

The proposed allocation uses `small`, one `1g.18gb` MIG slice, four CPUs,
16 GiB host RAM, and a 48-hour limit. Full-data CUDA runtime and peak memory
are unmeasured. Use the existing environment referenced by `private.env.sh`.

```bash
cd /datastore/quyennh/VanQuy/FedKD_mixed_3seeds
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

The CPU pilot runs all 18 cases for two rounds with up to four real
training windows per client and four real test windows per class. Pilot
workbooks are labeled accordingly.
