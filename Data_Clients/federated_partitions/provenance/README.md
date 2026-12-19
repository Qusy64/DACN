# Partition map provenance

Generated 2026-12-02. Only `ciciov/k500/` and `trustiov/k500/` are new. All
existing `k10`/`k100` maps are unchanged.

## Source

- `partitioner_original.py` is a verbatim copy of the `%%writefile partitioner.py`
  cell in `l-u-dataset-chia-client.ipynb` at the DACN root. That cell is the code
  that produced the existing maps.
  - Notebook sha256: `bd22411be71859aa79792ea0a5548a4f68997995ca4a41e26b6de192d33911f9`
  - Copy sha256: `43b85937b47a32a115e53551e51f41a8260ea4e8a8457657870a5daafa0514d4`
- `generate_partitions.py` calls the unmodified functions the same way the
  notebook's `main()` does. The only change is explicit local paths in place of
  Kaggle path resolution.
  - Settings: client-wise Dirichlet, `seed=42`, `window_size=16`, alphas 0.5, 0.1
    and 0.01.
  - Input: `Data_Clients/processed/{ciciov2024,trust_iov}_train.csv`. These match
    the mixed-fleet package CSVs by SHA-256.

## Verification

1. **K=100 reproduction.** Running
   `generate_partitions.py --clients 100 --verify-only` rebuilds all six existing
   K=100 maps byte for byte. These are also the maps in the five mixed-fleet
   packages and in the verified FedProto, FedTGP and FedSA workstation runs.
2. **Upstream data.** Rerunning the notebook's CIC-IoV2024 and Trust-IoV pipelines
   on `Dataset_original/` reproduces the processed CSVs.
   - Shape, columns and float32 model inputs are identical.
   - The bytes differ only in float text formatting (pandas 3) and line endings.
   - The CIC pipeline concatenates sessions in unsorted `glob` order. Reproduction
     needs the Kaggle order: steering, GAS, RPM, benign, speed, DoS.
3. **K=500 determinism.** `--clients 500 --verify-only` regenerates the six K=500
   maps byte for byte.
4. **K=500 audit.** Full results are in `k500_audit.json`. For every map:
   - Client IDs are exactly 0 through 499.
   - Every training row is assigned to exactly one client.
   - Each client's indices are sorted.
   - No client has fewer than 16 rows. The partitioner's window safety net never
     fired, because the smallest client has 24 rows.

   The window counts below use the training code's `SlidingWindowDataset`.

| Map | Rows min / median / max (max share) | Train windows min / median | Clients with 1 class |
|---|---|---|---|
| CIC α=0.01 | 102 / 444 / 9,796 (0.9%) | 22 / 108 | 360 / 500 |
| CIC α=0.1 | 99 / 613 / 10,398 (0.9%) | 21 / 150 | 16 / 500 |
| CIC α=0.5 | 133 / 1,337 / 10,761 (1.0%) | 30 / 330 | 0 / 500 |
| Trust α=0.01 | 24 / 56 / 1,262 (0.8%) | 5 / 21 | 428 / 500 |
| Trust α=0.1 | 27 / 59 / 1,209 (0.8%) | 6 / 22 | 106 / 500 |
| Trust α=0.5 | 28 / 222 / 1,098 (0.7%) | 7 / 104 | 0 / 500 |

## Notes for users of these maps

- **Fewer total training windows.** Splitting the same rows across 500 clients
  loses more rows at window edges. Totals fall from 281,312 to about 279,960 (CIC)
  and from 77,806 to about 74,900 (Trust).
- **Backbone coverage.** The user approved this assignment on 2026-12-02:
  0-79 StandardMLP, 80-159 Standard1DCNN, 160-239 StandardGRU, 240-319
  LightweightBERT, 320-399 EXLSTM and 400-499 DAGSNet. Under it, every backbone
  group holds every class for all six maps. The K=500 experiment itself is
  deferred; see the K=500 entry in the root `AGENTS.md`.
- **Very small Trust clients.** At α ≤ 0.1, Trust clients have only 5 to 22
  training windows per round. This is a data-scarcity condition of the K=500
  design, not a defect, and should be reported.
- **Training code is still K=100.** The mixed-fleet packages hardcode K=100 in the
  partition path, the client-ID check, the client loop, the suite assignment check,
  case IDs and the Excel labels. A separate K=500 package is needed.
