"""Build the Trust-IoV restore bundles: one Slurm job per bundle, several member packages each.

Members are the homogeneous-fleet restore packages built by
hpc/prepare_trust_restore_4class.py. A bundle folder holds only the bundle
coordinator; the members are uploaded and extracted next to it unchanged.

Usage:
    python hpc/prepare_trust_restore_bundles.py build
"""
import argparse
import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DACN = Path(__file__).resolve().parents[1]
BUILD = DACN / 'scratch/trust_restore/build'
BACKUPS = DACN / 'HPC_Backups'
RELEASES = DACN / 'workstation/releases/trust_restore_4class'
TEMPLATE = DACN / 'hpc/templates/trust_restore_bundle.py'
SUFFIX = '_trust_restore'

PREFIX = 'TrustRestore_Chain_'

# One chain, run in seed order. Each part keeps its members' original GPU slice
# (small 1g.18gb or normal 2g.35gb); RAM/CPUs are the largest original request
# among its members. Wall time is about 1.5x the estimate from the original runs.
BUNDLES = [
    dict(name='P1', label='seed 42 (small GPU)', partition='small', gres='1g.18gb', cpus=4, mem='16G', hours=24,
         members=['HCFedIoV_V4_seed42_all', 'FedMRL_DAGSNet_seed42']),
    dict(name='P2', label='seed 42 (normal GPU)', partition='normal', gres='2g.35gb', cpus=8, mem='64G', hours=24,
         members=['FedSA_DAGSNet_seed42', 'FedSA_LightweightBERT_seed42', 'FedTGP_DAGSNet_seed42']),
    dict(name='P3', label='seed 1042', partition='small', gres='1g.18gb', cpus=4, mem='32G', hours=60,
         members=['FedSA_seed1042_all', 'FedNH_seed1042_all', 'FedTGP_seed1042_all', 'FedPLVM_seed1042_all',
                  'FedMRL_seed1042_all', 'MPFedCL_seed1042_all', 'TFL_seed1042_all']),
    dict(name='P4', label='seed 2042, part a', partition='small', gres='1g.18gb', cpus=4, mem='32G', hours=48,
         members=['FedSA_seed2042_all', 'FedNH_seed2042_all', 'FedTGP_seed2042_all', 'FedPLVM_seed2042_all']),
    dict(name='P5', label='seed 2042, part b', partition='small', gres='1g.18gb', cpus=4, mem='16G', hours=48,
         members=['FedMRL_seed2042_all', 'MPFedCL_seed2042_all', 'TFL_seed2042_all', 'FedLSA_seed2042_all',
                  'CAFedCL_seed2042_all', 'FedCD_seed2042_all']),
]
for _i, _b in enumerate(BUNDLES):
    _b['next'] = PREFIX + BUNDLES[_i + 1]['name'] if _i + 1 < len(BUNDLES) else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sbatch_value(text, key):
    match = re.search(rf'^#SBATCH --{key}=(\S+)', text, re.M)
    if not match:
        raise ValueError(f'missing #SBATCH --{key}')
    return match.group(1)


def member_info(name):
    package = BUILD / f'{name}{SUFFIX}'
    scope = json.loads((package / 'restore_scope.json').read_text(encoding='utf-8'))
    sbatch = (package / 'jobs/run.sbatch').read_text(encoding='utf-8')
    hours = 0.0
    for case_id in scope['case_ids']:
        found = list(BACKUPS.glob(f'{name}/*/runs/{case_id}/status.json'))
        if len(found) != 1:
            raise ValueError(f'{name}: no unique backup status for {case_id}')
        hours += json.loads(found[0].read_text(encoding='utf-8'))['elapsed_s'] / 3600
    return dict(package=package.name, cases=len(scope['case_ids']), cpus=int(sbatch_value(sbatch, 'cpus-per-task')),
                original_partition=sbatch_value(sbatch, 'partition'), original_gres=sbatch_value(sbatch, 'gres'),
                original_mem=sbatch_value(sbatch, 'mem'), estimated_hours=round(hours, 2)), package


def readme(spec, members):
    total = sum(m['cases'] for m in members)
    est = sum(m['estimated_hours'] for m in members)
    rows = '\n'.join(f"| {m['package']} | {m['cases']} | {m['cpus']} | {m['estimated_hours']:.1f} |" for m in members)
    parts = '\n'.join(f"| {PREFIX}{b['name']} | {b['label']} | {b['partition']} {b['gres']}, {b['cpus']} CPU, "
                      f"{b['mem']}, {b['hours']}h |" for b in BUNDLES)
    first = spec['name'] == BUNDLES[0]['name']
    nxt = f"`{spec['next']}` is submitted automatically when this part ends." if spec['next'] else 'This is the last part.'
    return f"""# {PREFIX}{spec['name']}: {spec['label']}

Part of ONE chain that re-runs the deleted Trust-IoV 4-class homogeneous-fleet runs
in seed order. {'Submit only this first part; ' if first else ''}each part, when it ends, submits the next
part itself (a normal submission: member checks and the one-hour rule apply).

| Part | Seeds | Slurm request |
|---|---|---|
{parts}

This part: one Slurm job ({spec['partition']}, gpu {spec['gres']}, {spec['cpus']} CPUs, {spec['mem']}, max {spec['hours']}h),
{len(members)} packages one after another, {total} cases, about {est:.1f} GPU hours estimated from the
original runs. {nxt}

| Package | Cases | Threads | Est. hours |
|---|---|---|---|
{rows}

## Layout on the workstation

Extract every chain part and every member ZIP in the SAME parent directory
(/datastore/quyennh/VanQuy/).

## Commands

Preflight of {'the whole chain' if first else 'this part and the parts after it'} (submits nothing):

```bash
bash submit.sh --dry-run
```

REAL SUBMISSION{' of the whole chain' if first else ''}:

```bash
bash submit.sh
```

Stop the chain after the running part (the next part is then not submitted):

```bash
touch /datastore/quyennh/VanQuy/STOP_TRUST_RESTORE_CHAIN
```

Re-submit only failed or timed-out members of a part (no chain hand-off):

```bash
bash submit.sh --members <package> [<package> ...]
```

## Outputs

- Part record: `runs/bundle_*/` (submission.json, status.json with `next_part`, slurm.out/err).
- Each member writes its normal suite folder under `<member>/runs/`, with its own
  slurm.out/slurm.err, reports and checkpoints, exactly as a separate submission.
- A failed member does not stop the next member or the chain; the part ends with
  status FINISHED_WITH_FAILURES. A Slurm time-out kills the job and stops the chain.
- If the hand-off fails, slurm.err says so; then submit the next part by hand.
- Keep at least the final-round checkpoint and final server state of every case.
"""


def build():
    RELEASES.mkdir(parents=True, exist_ok=True)
    out = []
    for spec in BUNDLES:
        members, packages = zip(*(member_info(n) for n in spec['members']))
        folder = BUILD / f"{PREFIX}{spec['name']}"
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir()
        shutil.copyfile(TEMPLATE, folder / 'bundle.py')
        env_source = next(p / 'private.env.sh' for p in packages if (p / 'private.env.sh').is_file())
        shutil.copyfile(env_source, folder / 'private.env.sh')
        if {m['original_gres'] for m in members} != {f"gpu:{spec['gres']}:1"}:
            raise ValueError(f"{spec['name']}: members need different GPU slices")
        bundle = dict(name=spec['name'], label=spec['label'], partition=spec['partition'], gres=spec['gres'],
                      cpus=spec['cpus'], mem=spec['mem'], hours=spec['hours'], next=spec['next'],
                      members=list(members))
        (folder / 'bundle.json').write_text(json.dumps(bundle, indent=2) + '\n', encoding='utf-8', newline='\n')
        (folder / 'submit.sh').write_bytes((
            '#!/bin/bash\n'
            'set -euo pipefail\n'
            'ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'source "$ROOT/private.env.sh"\n'
            ': "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"\n'
            ': "${DACN_SLURM_ACCOUNT:?Set DACN_SLURM_ACCOUNT in private.env.sh}"\n'
            'if [[ " ${*} " == *" --dry-run "* ]]; then\n'
            "    printf '%s\\n' 'PREFLIGHT ONLY. No Slurm job is submitted.'\n"
            'else\n'
            f"    printf '%s\\n' 'REAL SUBMISSION: Trust-IoV restore chain part {spec['name']} ({spec['label']}); "
            f"later parts are submitted automatically at the end of each part.'\n"
            'fi\n'
            '"$DACN_PYTHON" -B "$ROOT/bundle.py" submit --root "$ROOT" "$@"\n').encode('utf-8'))
        (folder / 'README.md').write_bytes(readme(spec, members).encode('utf-8'))
        sums = '\n'.join(f'{sha256(folder / n)}  {n}' for n in ('bundle.py', 'bundle.json', 'submit.sh', 'README.md'))
        (folder / 'BUNDLE.sha256').write_bytes((sums + '\n').encode('utf-8'))
        target = RELEASES / f'{folder.name}.zip'
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    zf.write(path, Path(folder.name) / path.relative_to(folder))
        digest = sha256(target)
        target.with_name(target.name + '.sha256').write_bytes(f'{digest}  {target.name}\n'.encode('utf-8'))
        est = sum(m['estimated_hours'] for m in members)
        out.append(dict(bundle=folder.name, members=[m['package'] for m in members],
                        cases=sum(m['cases'] for m in members), estimated_gpu_hours=round(est, 1), sha256=digest))
        print(f"{folder.name}: {len(members)} members, {out[-1]['cases']} cases, ~{est:.1f} h, {digest[:12]}")
    (RELEASES / 'CHAIN_INDEX.json').write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),
                                                                bundles=out), indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build'])
    parser.parse_args()
    build()


if __name__ == '__main__':
    main()
