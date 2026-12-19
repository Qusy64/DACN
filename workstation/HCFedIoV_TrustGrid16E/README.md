# HC-FedIoV tier-16E Trust-IoV grid (episode partition) (research harness, validation split only)

Goal: find which Trust-IoV protocol changes and V4 mechanisms bring V4 closest to the same-recipe ceiling
(tier 13: MLP 0.756, mixed-fleet weighted 0.775). The pre-set selection rules are in `grid/CRITERIA.md`.
These are research runs on the validation split (last 20% of the train timeline); the official test set is not used.
Final paper numbers still need a full workstation package and every baseline under the chosen protocol.

## Scope
- 180 runs, seed 42, K=100, 30 rounds, 1 local epoch, train stride 1, 4-class label, EPISODE partition (Dirichlet over episodes, episode_len 3; tier 16E).
- Cells: MLP alpha 0.01 / 0.1 / 0.5, GRU alpha 0.1, mixed fleet alpha 0.1 (256 windows per client).
- Protocol factors (all methods): local batch 64 or 32; Consensus_Discrepancy off or on.
- V4 mechanisms (all 8 combinations): server momentum (1.0 / 0.9), FedRS (0.5), FedProx (mu 0.01).
- Baseline: plain FedNH on each protocol base.

## Resources (one Slurm job)
normal partition, one 2g.35gb slice, 8 CPUs, 32G RAM, 72h limit (the workstation maximum). Four harness processes share the GPU (2 CPU threads
each). Expected run time: about 10-20 hours (estimated from laptop CPU timings; GPU speed not yet measured, the job log
prints elapsed time after every run). Finished runs are skipped, so submitting again resumes after a stop or time-out.
To stop gracefully, create the file `STOP` in the package root; running runs finish, no new ones start.

## Job start checks
`check_gpu.py` stops the job if CUDA is missing, runs a 2-round MLP pilot on GPU and CPU (records the difference) and a
1-round mixed-fleet pilot on GPU (every backbone on the GPU). Pilot outputs: `results_pilot/`.

## Layout
- `scratch/hcfediov_v2/harness.py`, `compress.py`: research harness (device flag: models visit the GPU only for compute).
- `workstation/HCFedIoV_seed42_all/`: V1 backbones and loaders, Trust-IoV processed CSV files and K=100 Dirichlet maps.
- `grid/jobs.json` (180 runs), `grid/CRITERIA.md`, `grid/report.py`; `grid_runner.py`, `check_gpu.py`.
- `jobs/grid.sbatch`, `submit.sh` (REAL SUBMISSION), `private.env.sh`, `SHA256SUMS`.

## Outputs
`results/<run>.json` and `.log` per run; `logs/grid_<jobid>.out/.err`. Results are small (a few MB in total).
