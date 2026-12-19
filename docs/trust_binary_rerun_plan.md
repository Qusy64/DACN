# Trust-IoV binary-label re-run: experiment list

Status: draft, 2026-12-16. Nothing packaged or submitted yet.

## Protocol (agreed)

- Change ONLY the target: the project's derived 4-class label
  (BENIGN / ON_OFF / SELF_PROMOTING / OPPORTUNISTIC, built from
  `MaliciousVehicle` + hard-coded Trustor-ID lists) is replaced by the
  dataset's original per-row label `IsAttacking` (Yes -> ATTACK, No -> BENIGN).
- Everything else is identical to the 4-class runs: processed train/test CSVs,
  7 features and preprocessing, existing partition maps (client-wise Dirichlet
  over the 4 vehicle-role groups, seed 42, window 16), 30 rounds, window 16,
  every method's own settings, seeds 42 / 1042 / 2042.
- CIC-IoV2024 is not re-run.
- The 4-class Trust experiments are KEPT (instructor requirement). Their
  results JSON / Excel / logs remain; their checkpoints were deleted on
  2026-12-16 (laptop and workstation).
- HC-FedIoV: only V4 calibrated is re-run. V1-V3 and V4-uncalibrated keep
  4-class results only.
- Keep the final-round model and final server state of every binary run.

## 1. Homogeneous fleets (K10, K100 x alpha 0.01 / 0.1 / 0.5)

6 cells per backbone. Six-backbone methods: StandardMLP, Standard1DCNN,
StandardGRU, EXLSTM, DAGSNet, LightweightBERT = 36 cases per seed.
Three-backbone methods: StandardMLP, Standard1DCNN, StandardGRU = 18 cases.

4-class coverage from `federated_train_src/Report/Trust-IoV_Federated_Report_seed42.xlsx`
and `HPC_Backups/Trust-IoV_Federated_Report_seed{1042,2042}.xlsx`
(HC-FedIoV from its own suites).

| Method | Cases/seed | 4-class seed 42 | 4-class seed 1042 | 4-class seed 2042 | Workstation package today |
|---|---|---|---|---|---|
| CAFedCL | 36 | done (Kaggle) | done (Kaggle) | done | 2042 only |
| FedCD | 36 | done (Kaggle) | done (Kaggle) | done | 2042 only |
| FedLSA | 36 | done (Kaggle) | done (Kaggle) | done | 2042 only |
| FedMRL | 36 | done (Kaggle; DAGSNet on workstation) | done | done | 1042, 2042, DAGSNet-42 |
| FedNH | 36 | done (Kaggle) | done | done | 1042, 2042 |
| FedPLVM | 36 | done (Kaggle) | done | done | 1042, 2042 |
| FedSA | 36 | done (Kaggle; DAGSNet, LightweightBERT on workstation) | done | done | 1042, 2042, DAGSNet-42, LwBERT-42 |
| FedTGP | 36 | done (Kaggle; DAGSNet on workstation) | done | done | 1042, 2042, DAGSNet-42 |
| MP-FedCL | 36 | done (Kaggle) | done | done | 1042, 2042 |
| TFL | 36 | done (Kaggle) | done | done | 1042, 2042 |
| FedAvg | 18 | done (Kaggle) | done (Kaggle) | MISSING | none |
| FedProto | 18 | done (Kaggle) | done (Kaggle) | MISSING | none (homogeneous) |
| FedPCL | 18 | done (Kaggle) | MISSING | MISSING | none |
| FPL | 18 | done (Kaggle) | MISSING | MISSING | none |
| HC-FedIoV V4 calibrated | 36 | done | not in backups (status unknown) | not in backups (status unknown) | 42, 1042, 2042 |

Binary runs, mirroring the existing 4-class matrix exactly:

| Seed | Runs |
|---|---|
| 42 | 10 x 36 + 4 x 18 + 36 = 468 |
| 1042 | 10 x 36 + 2 x 18 (FedAvg, FedProto) + 36 = 432 |
| 2042 | 10 x 36 + 36 = 396 |
| Total | 1,296 |

Filling the 4-class gaps for the binary label too (FedPCL, FPL at 1042;
FedAvg, FedProto, FedPCL, FPL at 2042) adds 108 runs (total 1,404).

## 2. Mixed fleet, K100 (alpha 0.01 / 0.1 / 0.5 x seeds 42 / 1042 / 2042 = 9 runs each)

| Method | 4-class | Package |
|---|---|---|
| FedKD | done | FedKD_mixed_3seeds |
| FedMRL | done (r2) | FedMRL_mixed_3seeds_r2 |
| FedProto | done | FedProto_mixed_3seeds |
| FedSA | done | FedSA_mixed_3seeds |
| FedTGP | done | FedTGP_mixed_3seeds |
| HC-FedIoV V4 calibrated | done | HCFedIoV_V4_mixed_3seeds |

Binary runs: 6 x 9 = 54.

## 3. Mixed fleet, K500 (9 runs each)

| Method | 4-class | Package |
|---|---|---|
| FedMRL | done | FedMRL_mixed_k500_3seeds |
| FedProto | done | FedProto_mixed_k500_3seeds |
| FedSA | done | FedSA_mixed_k500_3seeds |
| FedTGP | done | FedTGP_mixed_k500_3seeds |
| FedKD | release ZIP exists, no Trust results in backups (status unknown) | FedKD_mixed_k500_3seeds |

Binary runs: 4 x 9 = 36 (45 if FedKD K500 is included).

## Totals

| Group | Binary runs |
|---|---|
| Homogeneous (mirror of 4-class) | 1,296 |
| Mixed K100 | 54 |
| Mixed K500 | 36 (+9 FedKD) |
| Total | 1,386 (1,395 with FedKD K500; +108 if homogeneous gaps are filled) |

## Packaging implications

- All binary packages run Trust-IoV only, with a `label: binary` switch; data,
  maps, method code and settings are byte-identical to the 4-class packages.
- Existing workstation packages can be cloned with the label switch.
- Kaggle-only runs (most seed-42 baselines; seed 1042 of CAFedCL, FedCD,
  FedLSA, FedAvg, FedProto; all of FedPCL and FPL) need new workstation
  packages built from the same method code with the seed changed.
- Add the Trustor-permutation diagnostic and ATTACK precision / recall to the
  reports.

## Open questions

1. Fill the 4-class gaps (FedPCL, FPL, FedAvg, FedProto at some seeds) for the
   binary label, or mirror the 4-class matrix exactly?
2. HC-FedIoV V4 calibrated seeds 1042 / 2042 (4-class): were they run? Their
   results are not in HPC_Backups.
3. FedKD K500: was the Trust part run? No results are in HPC_Backups.
4. Priority order on the workstation (suggested: HC-FedIoV V4, then the
   strongest baselines FedNH / FedTGP / FedSA, then the rest).

## Alternative scope: re-run only the runs whose checkpoints were deleted (2026-12-16 request)

HC-FedIoV restricted to V4 calibrated. Source: Trust run folders in HPC_Backups.

| Group | Runs |
|---|---|
| Homogeneous seed 42: HC-FedIoV V4 (36); DAGSNet for FedMRL, FedSA, FedTGP (6 each); LightweightBERT for FedSA (6) | 60 |
| Homogeneous seed 1042: FedNH, FedPLVM, FedSA, FedTGP, MP-FedCL, TFL (36 each); FedMRL partial (10: MLP 3, CNN 2, GRU 2, EXLSTM 2, DAGSNet 1) | 226 |
| Homogeneous seed 2042: CAFedCL, FedCD, FedLSA, FedMRL, FedNH, FedPLVM, FedSA, FedTGP, MP-FedCL, TFL (36 each) | 360 |
| Mixed K100: FedKD, FedMRL (r2), FedProto, FedSA, FedTGP, HC-FedIoV V4 (9 each) | 54 |
| Mixed K500: FedMRL, FedProto, FedSA, FedTGP (9 each) | 36 |
| Total | 736 |

Problem: in homogeneous fleets the binary seeds would not match across methods.
HC-FedIoV V4 would have binary results only at seed 42, while most baselines
would have them only at seeds 1042 / 2042 (their seed 42 ran on Kaggle and was
never in HPC_Backups). CAFedCL, FedCD, FedLSA would have only seed 2042;
FedAvg, FedProto, FedPCL, FPL (homogeneous) none. Mixed fleets are complete
(3 seeds for every method).

Smallest fair extension (common seeds 1042 + 2042 for HC-FedIoV V4 and the
ten six-backbone baselines): add HC-FedIoV V4 seeds 1042 / 2042 (72; packages
exist), CAFedCL / FedCD / FedLSA seed 1042 (108; clone the seed-2042 packages),
and the 26 remaining FedMRL seed-1042 cases. Total 942 runs.

## DECISION 2026-12-16: restore the deleted runs with the ORIGINAL 4-class label

The 736 runs listed in "Alternative scope" are re-run with the 4-class label
(not binary) to restore their checkpoints. Kaggle-run experiments are out of
scope. HC-FedIoV: V4 only. The binary re-run is not scheduled.

FedMRL seed 1042 (workstation part only, 10 cases): DAGSNet K10 a0.1;
EXLSTM K100 a0.5, K10 a0.01; Standard1DCNN K100 a0.1, K10 a0.1;
StandardGRU K100 a0.01, K10 a0.01; StandardMLP K100 a0.1, K100 a0.5, K10 a0.1.

Packaging notes: homogeneous packages validate a fixed 72-case scenarios.json
(CIC + Trust) and mixed packages a fixed 18-case suite, so a Trust-only
restore needs a scenario filter and relaxed case-count checks in the suite
scripts; method code (src/, run_case.py), data and maps stay byte-identical.
Keep the final-round checkpoint and final server state of every run.
