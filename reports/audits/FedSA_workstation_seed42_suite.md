# FedSA/DAGSNet seed42: one-job suite extension

The user requested all twelve experiments in one Slurm job after reporting a
successful Python 3.12.13 import check with PyTorch 2.12.1+cu126 and CUDA build
12.6. The user controls SSH, upload and submission. Their dedicated environment
and work reside below /datastore/quyennh/VanQuy. No remote access was performed.

The four-file patch adds a suite coordinator, shell launcher, README and SHA256
list. All 55 original manifested files and the uploaded base archive remain
unchanged. In particular, the FedSA algorithm, DAGSNet, datasets, partitions,
native per-case runner and canonical Excel exporter are preserved. The supplied
Kaggle notebook is untouched. Private configuration and installed dependencies
are not included or overwritten by the patch.

Submission reuses the original Slurm resource/environment prefix. One job uses
normal, one 2g.35gb allocation, 8 CPUs, 64G requested RAM and a 72-hour maximum.
It executes twelve fresh child processes serially using original T10/T30,
batch64, seed42 and the three frozen Dirichlet modes. The coordinator supplies
only case selection and a nested output root. There is no GPU probe job,
parallel training, automatic resubmission, training resume or changed evaluation.

The two canonical dataset reports update after every completed case. Native
case artifacts and logs are retained. The suite stops on the first error;
already completed case results and the latest reports survive. Scheduler hard
kills may leave an application status RUNNING, so sacct remains authoritative.
The outer suite run is compatible with original recursive backup manifests and
verified-receipt cleanup. No remote copy or deletion happens automatically.

Local evidence: scratch/fedsa_workstation/suite_validation.json records eight
groups of checks. The actual coordinator spawned twelve fake child processes
against expanded reporting fixtures, preserved case ordering/production CLI,
reopened both workbooks with six final configurations and 60/180 trajectory
rows, checked matrix labels and Macro-F1, enforced failure on the third child,
refused overwrite/out-of-allocation execution, and passed one mocked sbatch,
hourly-spacing and unbacked-run guards. Existing sealing includes nested output;
cleanup without a verified laptop receipt is refused. The original 55 hashes
match. New shell syntax passed Git Bash -n without executing any job. Release
ZIP entry coverage, CRC and SHA256 are checked by publish_suite.py.

These are orchestration/reporting simulations, not new training experiments.
The unchanged case runner's earlier native local CPU evidence remains in
scratch/fedsa_workstation/latest_local_acceptance.json. No full-data GPU run,
HPC submission or duration estimate has been independently verified. A reported
under-24-hour Kaggle suite does not guarantee the H200 MIG suite duration.

Handoff: transfer only workstation/releases/FedSA_DAGSNet_seed42_suite_patch.zip
using the user's working WSL SSH authentication, extract in the existing package
root, then run bash submit_suite.sh when account submission limits permit.
