# HC-FedIoV V4 paired generator benchmark

Use the four dataset/fleet combinations in this package. Each is a separate
18-case campaign (two arms, three alphas, three seeds, 100 clients). The
homogeneous fleet uses StandardMLP. See CRITERIA.md for the full protocol.

This package includes the official train/test files, fixed CIC row maps and Trust
episode maps. Only five behavior features are passed to Trust-IoV models. The
generator reads each client's owned training windows. One Gaussian is fitted per
class, then clients draw from classes absent locally with an independent,
deterministic sampler. The target cohort and preprocessing match within each
pair. Gaussian samples are not clipped, matching the exploratory pilot. They can
fall outside the real feature ranges. Generator setup is repeated per case and
reported separately from ordinary V4 per-round communication.

## Preparation

Verify the release checksum before extracting. Use the already provisioned
Python interpreter listed in private.env.sh. The dry run verifies the package and
checks imports without contacting Slurm. From the package directory, for example:

    bash submit.sh --dry-run --dataset trustiov --fleet homogeneous

Available datasets are ciciov and trustiov. Available fleets are homogeneous and
mixed. The normal partition requests one 2g.35gb slice, eight CPUs, 32 GiB of host
memory, and 72 hours. These are initial resource allocations. CPU smoke tests
do not establish GPU runtime or peak memory. Slurm performs the CUDA test inside
the intended allocation.

The workstation operator controls real submission. Follow the university
procedure, the one-hour interval, account job limits, and the 60 GB workspace
budget. Back up completed campaigns and verify their contents before removing
any corresponding run data.

## Results

Inspect slurm.out, slurm.err, status.json, and coverage.json in the suite
directory. A complete suite has all 18 cases and both arm workbooks under
reports/control and reports/generator. Each workbook has Overview,
Round-by-Round, and Confusion Matrix sheets. reports/paired_final.json records
matched comparisons, decreasing rounds, and the largest decrease. Per-case
directories contain configuration, logs, results, and checkpoints.

If a job times out, retain the package and suite. After checking its Slurm state
and checkpoint consistency, the operator can resume using the same dataset and
fleet and the suite ID with the submit wrapper's --resume option. A completed
case is reused only if its configuration and checkpoint coverage match.
