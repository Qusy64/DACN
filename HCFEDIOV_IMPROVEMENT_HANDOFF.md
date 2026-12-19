# HC-FedIoV improvement handoff

Updated 2026-12-06 (Asia/Saigon). Start here and read [AGENTS.md](AGENTS.md) for operational rules. [HANDOFF_2026-12-02.md](HANDOFF_2026-12-02.md) records the original implementation and deployment history. The completion and results in this file supersede the older status snapshots. The supervisor's method specification is [Huong_dan_10_thang_Federated_Continual_IoV_IDS.docx](Huong_dan_10_thang_Federated_Continual_IoV_IDS.docx), sections 2.1–3.9 and Algorithm 1.

## Objective and acceptance criteria

The user clarified the performance goals on 2026-12-06. Evaluate both datasets and prioritize K=100 and α=0.01 and 0.1. Keep α=0.5 in the comparison.

- **Homogeneous fleets.** Aim for repeatable final-round macro-F1 gains over FedNH and the strongest comparable baselines. Report the paired gap for each dataset, backbone, fleet size, and alpha across the three seeds, along with wins, ties, and losses. Compare like-for-like prediction scopes before attributing a gain to the method. Keep the historical FedNH global-model score visible and identify any client-level comparison separately.
- **Mixed fleets.** Improve over HC-FedIoV V1 and aim to consistently outperform the strongest compatible baselines on final-round fleet macro-F1. Treat **0.60 as aspirational**, especially under severe skew at α=0.01. Include lower absolute scores when they show repeatable gains against the baselines. Report by dataset, fleet size, and alpha, with a per-backbone breakdown. FedNH remains a source of design ideas and a homogeneous comparator.
- **Both regimes.** Aim for higher final scores and steadier learning than comparable methods across **rounds 1–10 on CIC-IoV2024** and **rounds 1–30 on Trust-IoV**. V1's smoother trajectories are a strength in several settings. Severe-skew runs that stalled or declined still need improvement. Judge consistency across seeds, datasets, backbones, and alpha settings. Show unfavorable cases alongside wins.

The next HC-FedIoV version may depart from the V1 roadmap and incorporate ideas from FedNH or other relevant methods. Ground design choices in the original papers or code, and document each change and its measured contribution. Keep V1 as the reference. The earlier `0.05` deficit criterion is historical context for this phase. Communication and computation cost optimization and analysis are deferred until after the performance and stability work.

For trajectory validation, compare the raw held-out macro-F1 of the candidate and baselines at every round. Report round-1-to-final gain, the number of decreases, the largest single-round drop, the largest peak-to-later-round decline, final score, and seed SD. Check each seed separately and disclose any decline even when the mean rises. Assess the size and persistence of setbacks alongside steady gains. A flat low curve provides little evidence of useful learning. Use actual final-round scores and retain the original unsmoothed metrics.

### Dataset-informed design and generalization

Use measurable training-data properties to motivate a change. Examples include class skew, missing labels, small client shards, or temporal dependence between windows. Prefer a shared mechanism with settings that carry over between CIC-IoV2024 and Trust-IoV. If an adaptation needs dataset-dependent settings, document the observed training-data property, the adaptation rule, and whether the improvement carries over to other settings. Compare a shared default with the adaptation and ablate the added mechanism before claiming benefit. Tune a bounded set of candidates on training-derived validation splits, with overlapping windows kept together or separated by a temporal gap. Freeze the method and settings before final testing, preserve the official partitions and holdouts, and report the full seed and alpha coverage.

## Fixed experimental context

| Setting | CIC-IoV2024 | Trust-IoV |
|---|---|---|
| Final round | 10 | 30 |
| Task | Six-class CAN intrusion detection | Four-class V2X trust classification |
| Window length | 16 | 16 |
| Train and test stride | 4 and 1 | 2 and 1 |

- Training seeds are **42, 1042, 2042**. Use the existing Dirichlet maps at **α = 0.01, 0.1, 0.5** across seeds. Preserve the canonical CSVs, feature handling, label mapping, window construction, and holdout. One seed activates 72 homogeneous cases and the three-seed K=100 mixed suite contains 18 cases.
- **Homogeneous** means all clients in a case have the same architecture. HC-FedIoV still maintains a separate trained model per client. Run all six backbones separately at K=10 and 100. Literal sharing of one set of model weights is a different protocol.
- **Mixed, K=100** uses all clients each round. Client IDs 0–15 use StandardMLP, 16–31 Standard1DCNN, 32–47 StandardGRU, 48–63 LightweightBERT, 64–79 EXLSTM, and 80–99 DAGSNet. Preserve the six backbone implementations and the 128-dimensional representation contract.
- **Mixed, K=500** is the scale-up track. The five baseline packages exist and passed sampled CPU pilots. The FedProto workstation job was reported running with two cases complete in the latest scheduler/log evidence supplied in this chat. No complete K=500 suite or HC-FedIoV K=500 release was found in the local inventory. Confirm later remote status with the user when needed. Use the six existing maps and the approved assignment in AGENTS.md when this stage is authorized. The K=500 results are pending evidence for refinement and scalability claims.
- For mixed fleets, report both fleet and per-backbone metrics. The V1 fleet headline averages individual client macro-F1 on the common held-out set, then averages the three seeds and reports sample SD. Keep evaluation scopes explicit. FedNH's historical homogeneous headline evaluates one aggregated global model, while HC-FedIoV evaluates private client predictors. A comparison of these reported numbers does not identify the size of a training-only effect. If the next version adds a new predictor or chooses a different scope, retain V1's rule for the V1 reference and label the new rule and scores explicitly.
- Preserve final-round summaries, complete trajectories, confusion matrices, JSON, and checkpoints. Keep the original notebooks and workstation packages intact. Follow AGENTS.md for laptop validation, HPC submission boundaries, and backup verification. The user controls remote access, upload and Slurm submission.

## Existing V1 implementation

The K=100 mixed entry point is [workstation/HCFedIoV_mixed_3seeds/src/hcfediov.py](workstation/HCFedIoV_mixed_3seeds/src/hcfediov.py). The homogeneous entry point is [workstation/HCFedIoV_seed42_all/src/hcfediov_benchmark.py](workstation/HCFedIoV_seed42_all/src/hcfediov_benchmark.py), with the shared training core in the same package's `src/hcfediov.py`. The associated builders are `hpc/prepare_hcfediov_mixed_3seeds.py` and `hpc/prepare_hcfediov_seed_all.py`.

- Clients retain their encoders and local classification heads. They upload class-mean embeddings and class supports. The server averages prototypes with per-class support weighting and broadcasts them. V1 uses the private head's argmax for headline scores. It also saves nearest-global-prototype scores under `diagnostic_nearest_prototype` in the result JSON.
- The local loss uses effective-number class-balanced cross-entropy (β=0.999), class-balanced local replay with a 200-window budget, KL to the same client's previous-round model, and cosine alignment of local class means. The three additional loss coefficients are 1.0 in V1. Fresh SGD each round uses learning rate 0.01 and momentum 0.5. Drift thresholds 0.05 and 0.20 select 1/1/2 local epochs and replay ratios of 0.25/0.5/1.0. See [the released settings](workstation/HCFedIoV_seed42_all/hcfediov_settings.json).
- Each case reuses its client data partition across rounds. The current benchmark measures static non-IID learning, so separate temporal streams and forgetting measurements are required for continual-learning claims. The historical squared-L2 prototype-loss variant at weight 1 diverged in a configured-batch CPU test, including with KD disabled. V1 used the specification's cosine alternative. See [the earlier validation record](HANDOFF_2026-12-02.md#3c-hc-fediov-v1-the-users-proposed-method).

## Verified performance

All three homogeneous V1 backups report **72/72 complete**, and the mixed K=100 backup reports **18/18 complete**. The tables below use final-round fleet macro-F1. Homogeneous rows give equal weight to the six separate backbone runs and the three seeds. The final rows in the homogeneous workbooks were reconciled with their trajectory sheets for both methods on both datasets. Mixed fleet means were recalculated from the three seeds and matched to each workbook's Overview.

| Dataset | K | α | HC-FedIoV V1 | FedNH |
|---|---:|---:|---:|---:|
| CIC-IoV2024 | 100 | 0.01 | 0.0507 | 0.3862 |
| CIC-IoV2024 | 100 | 0.1 | 0.1709 | 0.5459 |
| CIC-IoV2024 | 100 | 0.5 | 0.3723 | 0.6758 |
| CIC-IoV2024 | 10 | 0.01 | 0.1105 | 0.4657 |
| CIC-IoV2024 | 10 | 0.1 | 0.3403 | 0.6925 |
| CIC-IoV2024 | 10 | 0.5 | 0.7453 | 0.9022 |
| Trust-IoV | 100 | 0.01 | 0.0762 | 0.2639 |
| Trust-IoV | 100 | 0.1 | 0.1764 | 0.3339 |
| Trust-IoV | 100 | 0.5 | 0.2650 | 0.3634 |
| Trust-IoV | 10 | 0.01 | 0.1498 | 0.3475 |
| Trust-IoV | 10 | 0.1 | 0.3237 | 0.3988 |
| Trust-IoV | 10 | 0.5 | 0.4590 | 0.5078 |

FedNH finished higher in 104/108 CIC pairs and 96/108 Trust pairs, including 52/54 and 53/54 respectively at K=100. The median largest peak-to-later-round decline was smaller for HC-FedIoV across all matched cases on both datasets (CIC ~0.002 vs 0.034, Trust ~0.016 vs 0.054). At K=100 and α=0.01, HC-FedIoV's mean fell from about 0.058 to 0.051 on CIC, and from 0.102 to 0.076 on Trust. At K=100 and α=0.1 and 0.5, its average increased at every round on both datasets. Check per-backbone and per-seed trajectories before claiming monotonicity for any individual run.

| Mixed K=100 | α | HC-FedIoV V1 mean ± sample SD | Highest baseline mean | V1 minus baseline |
|---|---:|---:|---|---:|
| CIC-IoV2024 | 0.01 | 0.0586 ± 0.0014 | FedTGP 0.0770 | −0.0184 |
| CIC-IoV2024 | 0.1 | 0.1782 ± 0.0029 | FedMRL 0.1584 | +0.0198 |
| CIC-IoV2024 | 0.5 | 0.4030 ± 0.0109 | FedMRL 0.3423 | +0.0608 |
| Trust-IoV | 0.01 | 0.0783 ± 0.0005 | FedProto 0.1465 | −0.0682 |
| Trust-IoV | 0.1 | 0.1792 ± 0.0037 | FedMRL 0.2036 | −0.0244 |
| Trust-IoV | 0.5 | 0.2671 ± 0.0019 | FedMRL 0.3127 | −0.0457 |

At α=0.01, mixed CIC plateaued near 0.06 and mixed Trust fell early from 0.1050 to 0.0783 by round 30. Both datasets remain far from the absolute score target under severe skew. At α=0.1 and 0.5, both mixed CIC mean curves increased every round, and both mixed Trust mean curves had two small declines.

## Diagnosis and next work

1. **Severe label coverage is the clearest measured weakness.** At K=100 and α=0.01, 68 CIC clients and 85 Trust clients had a single class among their training windows. Reconstructed counts matched recorded prototype supports in the seed-42 audit. Private heads are evaluated on the full test taxonomy. Class weighting, local replay from a fixed shard, and previous-local-model distillation cannot supply new labeled examples for absent classes.
2. **The prediction rule explains part of the gap.** Re-scoring the same trained seed-42 encoders with V1's nearest-global-prototype diagnostic raised the K=100, α=0.01 six-backbone mean from 0.0519 to 0.0746 on CIC and from 0.0764 to 0.1480 on Trust. FedNH scored 0.3962 and 0.2812 in those cases. This diagnostic uses Euclidean nearest-prototype inference, while V1's training alignment uses cosine distance. Under looser skew the saved diagnostic sometimes underperformed the head. This argues for controlled tests of prediction and representation alignment, with selection on validation data.
3. **FedNH has stronger shared supervision.** Our FedNH benchmark broadcasts one same-architecture backbone and uses a shared normalized classifier with orthogonal initialization and smoothed prototype updates. HC-FedIoV starts independent encoders and exchanges only prototypes. FedNH already led at round 1 before V1 replay, teacher distillation, or prototype alignment affected training. This supports investigating initial feature-space alignment and shared class supervision. Existing evidence does not isolate the effects of weights, initialization, optimizer, or evaluation. See [FedNH aggregation and evaluation](federated_train_src/Src/FedNH.ipynb#L1346) and the [original FedNH paper](https://ojs.aaai.org/index.php/AAAI/article/view/25891).
4. **Start with controls and change one mechanism at a time.** Reproduce V1 on representative real-data slices in both fleet regimes and datasets, prioritizing K=100 and α=0.01. Test identical initialization within each architecture, compare prediction rules on saved checkpoints where feasible, and isolate the effects of the local loss components. One candidate to evaluate is a shared normalized class head or class anchors that supply the same class directions to different encoders. Shared representation updates within compatible architectures are also eligible. Record any architecture-specific training branch and test which gains carry over to mixed fleets. Select predictors and settings using the same validation protocol. Use per-class recall, local label coverage, and prototype geometry to explain changes.
5. **Stage the improvement.** Run small local tests through several rounds and evaluation-to-training transitions. Check finite metrics, checkpoint reload, repeatability, and Excel consistency. Then validate all 10 or 30 rounds in both regimes before preparing the full three-seed suite. Preserve V1 packages, reports, and released baselines as fixed references. Keep any existing cost logs as provenance for the later resource analysis.

## Where to find the evidence

Paths below are relative to the DACN root. Each suite keeps both dataset workbooks under `reports/`. The raw records and per-round checkpoints are under `runs/`. For homogeneous comparisons use `Overall` and the method-named trajectory tab. For mixed comparisons use `Overview` and `Round-by-Round`, with `Scope = Fleet` for fleet numbers. Workbook contents provide the scores; suite status alone is insufficient for comparison. No remote hash verification was performed in this handoff update.

| Run | Local backup base |
|---|---|
| HC-FedIoV homogeneous, seed 42 | `HPC_Backups/HCFedIoV_seed42_all/suite_seed42_all_20261202T090311Z_36e71b3c` |
| HC-FedIoV homogeneous, seed 1042 | `HPC_Backups/HCFedIoV_seed1042_all/suite_seed1042_all_20261202T102948Z_55bbcad5` |
| HC-FedIoV homogeneous, seed 2042 | `HPC_Backups/HCFedIoV_seed2042_all/suite_seed2042_all_20261203T031808Z_6896e224` |
| FedNH homogeneous, seed 42 | `federated_train_src/Report/` (`*_Federated_Report_seed42.xlsx`, FedNH rows/tab) |
| FedNH homogeneous, seed 1042 | `HPC_Backups/FedNH_seed1042_all/suite_seed1042_all_20261122T183312Z_8481671b` |
| FedNH homogeneous, seed 2042 | `HPC_Backups/FedNH_seed2042_all/suite_seed2042_all_20261127T070649Z_c0455cb8` |
| HC-FedIoV mixed K=100 | `HPC_Backups/HCFedIoV_mixed_3seeds/suite_mixed_20261202T044458Z_2e83cfaf` |
| FedProto mixed K=100 | `HPC_Backups/FedProto_mixed_3seeds/suite_mixed_20261130T155641Z_cf78a298` |
| FedTGP mixed K=100 | `HPC_Backups/FedTGP_mixed_3seeds/suite_mixed_20261130T170607Z_55598cfd` |
| FedSA mixed K=100 | `HPC_Backups/FedSA_mixed_3seeds/suite_mixed_20261130T180727Z_dfc5f36d` |
| FedMRL mixed K=100, corrected run | `HPC_Backups/FedMRL_mixed_3seeds_r2/suite_mixed_20261201T073402Z_dc7b22d3` |
| FedKD mixed K=100 | `HPC_Backups/FedKD_mixed_3seeds/suite_mixed_20261201T084715Z_5daa064b` (local CIC workbook may have the `_a.xlsx` suffix) |

