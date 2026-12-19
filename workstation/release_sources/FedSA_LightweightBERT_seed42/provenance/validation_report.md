# FedSA + LightweightBERT seed42 workstation package

Date: 2026-11-20. Scope: prepare and package locally only. The user performs all
workstation operations. No SSH, upload, GPU benchmark, Slurm submission or change
to the already submitted DAGS job was performed.

## Prepared experiment and resources

Package: workstation/FedSA_LightweightBERT_seed42. It contains only the selected
FedSA/LightweightBERT experiment code, canonical exporter, four processed CSVs,
twelve existing partition maps, pinned requirements, integrity/environment
checks, Slurm script, serial suite coordinator, WSL backup helper and provenance.

The twelve cases cover both datasets, K10/K100 and alpha0.5/0.1/0.01 at seed42.
CIC uses T10/stride4; Trust T30/stride2. W16, test stride1, batch512, E1, lr0.001,
lambda1=0.1/lambda2=0.01/lambda3=1, alphaEMA0.9, FP32 and the original private
persistent Adam states, loss, clipping, prototypes and mean-fleet evaluation are
unchanged. The old DAGS-specific batch64 is not copied into these experiments.

Prepared allocation: normal, account uit, one2g.35gb slice, 4 CPUs, 16G host RAM,
maximum36h. These are planning estimates, not observed HPC requirements. They
respect the guide limits without requesting every maximum.36h provides margin
over the user-reported approximately15h Kaggle suite, without guaranteeing an
HPC completion time. No GPU memory or full-data timing was measured locally.

The package reuses the user-confirmed environment at
/datastore/quyennh/VanQuy/venv/bin/python and supplies its known account/path in
private.env.sh. There is no automatic environment creation or installation.
The actual original Kaggle notebook and existing DAGS release remain unchanged.

## Scientific preservation

hpc/prepare_fedsa_bert_seed42.py extracts the selected definitions from the
existing FedSA notebook. Every retained scientific definition except the run
dispatcher is byte-identical: LightweightBERT, FedSALoss, class balancing/focal
criterion, metrics, preprocessing, resolver, windows, client and server. The
simulation loop only loses unreachable DAGS-specific configuration/INT8 export
branches. Its remaining AST matches the original with those branches removed.
The factory retains only the original BERT constructor and the CLI gains the
previously validated explicit portable paths. The canonical exporter is exact.

This preserves the canonical benchmark, including its documented qualifications:
the BERT dimensions match the reduced encoder but numeric16-frame inputs,
projection128 and supervised initialization do not reproduce BPE/MLM pretraining.
The existing FedSA minibatch-prototype/focal/anchor-initialization and printed
equation differences remain documented, without retuning or scientific redesign.

Native round checkpoints preserve client0, anchors and fleet metrics. They are
not full-fleet inference or optimizer/RNG resume bundles. That original behavior
is stated explicitly in README and run metadata. All round files are retained.

## Local execution evidence

scratch/fedsa_workstation/bert_validation/validation.json records17 checks:

- Selected-source identity/specialization proof and compilation of all packaged
  Python code. No other classifier implementation is included.
- Twelve actual native CPU fixture executions, covering every dataset/fleet/
  split at original batch512 and seed42. K10 cases run two rounds; K100 cases
  run one round with all100 clients nonempty. Training, EMA, all-client test
  evaluation, JSON, representative checkpoints and Excel export pass.
- Four comparisons against the full unmodified native notebook implementation,
  one for every dataset/fleet group at alpha0.5. All JSON metrics and all six
  corresponding checkpoint pairs match exactly except elapsed time, including
  representative model tensors and anchors.
- Both final dataset workbooks were reopened and checked for every final metric,
  all six labeled confusion matrices and all raw matrix cells. Full T10/T30
  trajectory coverage60/180 rows uses explicitly expanded reporting fixtures,
  not full-length training. Incremental report generation was checked after
  every completed case.
- Mocked submission and original backup seal/cleanup checks; actual dependency
  imports pass. Real input audits validate all four CSVs,12maps, index coverage,
  client windows, taxonomies and canonical hashes without training on real data.

suite_validation.json separately runs the actual delivered coordinator with
twelve synthetic child processes, and an injected failure on case3. The complete
suite produces12results; the failed suite stops and retains two completed cases
and their report. Both nested payloads pass the existing backup manifest verifier.
Exactly one mocked submission per suite is made. A first test invocation of the
second fixture hit the intended shared one-hour guard; the fixture was corrected
to simulate a later hour in its disposable control record. Production code did
not change and the corrected test passed. This also exercises cross-package
spacing. No scheduler was contacted.

Git Bash -n passes for submit.sh, backup_to_laptop.sh and jobs/run.sbatch without
executing those scripts. The backup helper uses the laptop's WSL authentication,
copies and verifies all files, and never deletes remote files. Actual SSH/network
transfer is not tested. HPC GPU success and resource adequacy remain unverified.
Disposable fixture weights are removed; only small logs/JSON/report evidence is
retained outside the release.

## Section6 handoff

README follows the manual's five ordered steps. Resource assumptions and script
scope are explicit. Preparation checks do not submit work. submit.sh is clearly
labeled REAL SUBMISSION and is supplied for the user's later deliberate use,
not executed or requested in this delivery. Account-wide submission/concurrency
limits remain the user's responsibility; package-local/shared FedSA guard records
cannot discover unrelated account submissions. Monitoring and final log/sacct
review precede verified laptop backup and any separately authorized cleanup.
