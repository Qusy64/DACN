"""Build HC-FedIoV V4 (calibrated) Trust-IoV packages with the ORIGINAL binary label.

The 4-class Trust-IoV label is derived by the project pipeline from Trustor-ID lists.
The dataset itself only ships two Yes/No labels; `IsAttacking` is the per-row one.
These packages run HC-FedIoV V4 exactly as the Trust-IoV-only restore packages
(scratch/trust_restore/build/HCFedIoV_V4_*_trust_restore) do, with ONE change:
the Trust-IoV target is `IsAttacking` mapped Yes -> ATTACK, No -> BENIGN.

Unchanged: data files, the 7 features and their preprocessing, partition maps
(Dirichlet maps built on the 4-class label), windows, rounds (30), settings,
seeds, backbones, calibration and compression.

Usage:
    python hpc/prepare_hcfediov_v4_binary.py build [--no-zip]
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DACN = Path(__file__).resolve().parents[1]
SOURCE = DACN / 'scratch/trust_restore/build'
BUILD = DACN / 'scratch/hcfediov_v4_binary/build'
RELEASES = DACN / 'workstation/releases/hcfediov_v4_binary'

PACKAGES = {   # restore package (Trust-only, all Trust cases) -> binary package
    'HCFedIoV_V4_seed42_all_trust_restore': 'HCFedIoV_V4_binary_seed42_all',
    'HCFedIoV_V4_mixed_3seeds_trust_restore': 'HCFedIoV_V4_binary_mixed_3seeds',
}

HELPER = '''

# --- Trust-IoV binary label (2026-12-16) -------------------------------------
# The dataset ships two Yes/No labels; IsAttacking is the per-row one. These
# packages use it instead of the project-derived 4-class label.
TRUST_LABEL = 'binary'
TRUST_BINARY_TARGET = 'binary_is_attacking'
TRUST_BINARY_CLASSES = ['ATTACK', 'BENIGN']


def add_trust_binary_label(frame):
    """IsAttacking Yes -> ATTACK, No -> BENIGN; any other value is an error."""
    values = frame['IsAttacking'].astype(str).str.strip().map({'Yes': 'ATTACK', 'No': 'BENIGN'})
    if values.isna().any():
        raise ValueError('IsAttacking must be Yes or No in every row')
    frame[TRUST_BINARY_TARGET] = values
    return frame
'''

V4_PATCHES = [
    # place the helper after the imports block (before the first top-level def)
    ('\n\ndef atomic_checkpoint(path, content):', HELPER + '\n\ndef atomic_checkpoint(path, content):'),
    ("""        prefix, target = 'trust_iov', 'multiclass_attack_type'""",
     """        prefix, target = 'trust_iov', TRUST_BINARY_TARGET"""),
    ("""        for frame in (train, test):
            frame[target] = frame[target].astype(str).str.strip().replace({
                'ON_OFF_SELF_PROMOTING': 'SELF_PROMOTING', 'SELF_PROMO': 'SELF_PROMOTING',
            })
        train, test = (preprocess_trust_iov_df(frame, reference_df=train) for frame in (train, test))""",
     """        for frame in (train, test):
            add_trust_binary_label(frame)
        train, test = (preprocess_trust_iov_df(frame, reference_df=train) for frame in (train, test))"""),
    ("""    expected = (['BENIGN', 'DoS', 'GAS', 'RPM', 'SPEED', 'STEERING_WHEEL'] if dataset == 'ciciov'
                else ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING'])""",
     """    expected = (['BENIGN', 'DoS', 'GAS', 'RPM', 'SPEED', 'STEERING_WHEEL'] if dataset == 'ciciov'
                else TRUST_BINARY_CLASSES)"""),
]

BENCHMARK_PATCHES = [
    ("""                          subset_generator, transmit, update_anchors, window_labels)""",
     """                          subset_generator, transmit, update_anchors, window_labels,
                          TRUST_BINARY_CLASSES, TRUST_BINARY_TARGET, add_trust_binary_label)"""),
    ("""        target = 'multiclass_attack_type'
        columns = ['Trustor'""", """        target = TRUST_BINARY_TARGET
        columns = ['Trustor'"""),
    ("""        for frame in (train, test):
            frame[target] = frame[target].astype(str).str.strip().replace({
                'ON_OFF_SELF_PROMOTING': 'SELF_PROMOTING', 'SELF_PROMO': 'SELF_PROMOTING'})""",
     """        for frame in (train, test):
            add_trust_binary_label(frame)"""),
    ("""    expected = (['BENIGN', 'DoS', 'GAS', 'RPM', 'SPEED', 'STEERING_WHEEL'] if dataset == 'ciciov'
                else ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING'])""",
     """    expected = (['BENIGN', 'DoS', 'GAS', 'RPM', 'SPEED', 'STEERING_WHEEL'] if dataset == 'ciciov'
                else TRUST_BINARY_CLASSES)"""),
]

RUN_CASE_PATCHES = [   # result validator: Trust-IoV now has 2 classes
    ("    n = 6 if config['dataset'] == 'ciciov' else 4", "    n = 6 if config['dataset'] == 'ciciov' else 2"),
]

TEXT_REPLACEMENTS = [('Trust-IoV 4-class restore', 'Trust-IoV binary-label (IsAttacking)')]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')


def patch(path, patches):
    text = path.read_text(encoding='utf-8')
    for old, new in patches:
        if text.count(old) != 1:
            raise ValueError(f'{path.name}: expected one match for {old[:60]!r}, found {text.count(old)}')
        text = text.replace(old, new)
    path.write_bytes(text.encode('utf-8'))


def readme(name, source, scope, mixed):
    submit = 'bash submit.sh' if mixed else 'bash submit.sh all'
    preflight = 'bash submit.sh --dry-run' if mixed else '# (no dry-run mode in this suite; the checks above are the preflight)'
    return f"""# {name}: HC-FedIoV V4 (calibrated), Trust-IoV binary label

Runs every Trust-IoV case of `{source}` ({len(scope['case_ids'])} cases) with the
dataset's original per-row label `IsAttacking` (Yes -> ATTACK, No -> BENIGN)
instead of the project-derived 4-class label.

Only change versus `{source}`: `src/hcfediov_v4.py`{'' if mixed else ', `src/hcfediov_v4_benchmark.py`'}
build the Trust-IoV target from `IsAttacking` (helper `add_trust_binary_label`)
and expect the classes ['ATTACK', 'BENIGN']{'' if mixed else '; `run_case.py` validates 2 Trust classes instead of 4'}. Data files, features, preprocessing,
partition maps, windows, 30 rounds, settings, seeds, calibration and compression
are unchanged. The suite still runs only the cases in `restore_scope.json`.

Results are NOT comparable as "higher/lower" with the 4-class runs: the task differs.

## Commands (in this folder, after `unzip` next to the other packages)

```bash
source ./private.env.sh && "$DACN_PYTHON" tools/manage.py verify-package --root . && "$DACN_PYTHON" check_environment.py
{preflight}
```

REAL SUBMISSION ({len(scope['case_ids'])} Trust-IoV binary cases, one Slurm job; one-hour spacing applies):

```bash
{submit}
```
"""


def build_one(source_name, name):
    src = SOURCE / source_name
    dst = BUILD / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', 'runs', 'control'))
    mixed = (dst / 'suite.py').is_file()
    patch(dst / 'src/hcfediov_v4.py', V4_PATCHES)
    changed = ['src/hcfediov_v4.py']
    if not mixed:
        patch(dst / 'src/hcfediov_v4_benchmark.py', BENCHMARK_PATCHES)
        changed.append('src/hcfediov_v4_benchmark.py')
        patch(dst / 'run_case.py', RUN_CASE_PATCHES)
        changed.append('run_case.py')
    for script in ('submit.sh', 'submit_suite.sh'):
        path = dst / script
        if path.is_file():
            text = path.read_text(encoding='utf-8')
            for old, new in TEXT_REPLACEMENTS:
                text = text.replace(old, new)
            if text != path.read_text(encoding='utf-8'):
                path.write_bytes(text.encode('utf-8'))
                changed.append(script)
    scope = json.loads((dst / 'restore_scope.json').read_text(encoding='utf-8'))
    scope.update(purpose='HC-FedIoV V4 calibrated, Trust-IoV with the original binary IsAttacking label',
                 label='binary: IsAttacking Yes -> ATTACK, No -> BENIGN')
    write_json(dst / 'restore_scope.json', scope)
    (dst / 'RESTORE_README.md').unlink()
    (dst / 'BINARY_README.md').write_bytes(readme(name, source_name, scope, mixed).encode('utf-8'))
    manifest = json.loads((dst / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    shutil.copyfile(src / 'PACKAGE_MANIFEST.json', dst / 'provenance/TRUST_RESTORE_PACKAGE_MANIFEST.json')
    touched = set(changed) | {'restore_scope.json', 'BINARY_README.md',
                              'provenance/TRUST_RESTORE_PACKAGE_MANIFEST.json'}
    entries = [e for e in manifest['files'] if e['path'] != 'RESTORE_README.md' and e['path'] not in touched]
    for rel in sorted(touched):
        f = dst / rel
        entries.append(dict(path=rel, bytes=f.stat().st_size, sha256=sha256(f)))
    manifest['files'] = sorted(entries, key=lambda e: e['path'])
    manifest['binary_label'] = dict(created_utc=datetime.now(timezone.utc).isoformat(), source_package=source_name,
                                    label='IsAttacking Yes -> ATTACK, No -> BENIGN', changed_files=sorted(changed))
    write_json(dst / 'PACKAGE_MANIFEST.json', manifest)
    for e in manifest['files']:
        f = dst / e['path']
        if not f.is_file() or f.stat().st_size != e['bytes'] or sha256(f) != e['sha256']:
            raise ValueError(f'{name}: manifest mismatch {e["path"]}')
    listed = {e['path'] for e in manifest['files']}
    extra = [p.relative_to(dst).as_posix() for p in dst.rglob('*') if p.is_file()
             and p.relative_to(dst).as_posix() not in listed and p.name != 'PACKAGE_MANIFEST.json']
    return dst, len(scope['case_ids']), sorted(changed), extra


def zip_dir(directory, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.zip.partial')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(directory.rglob('*')):
            rel = path.relative_to(directory).parts
            if '__pycache__' in rel or rel[0] in ('runs', 'control'):
                continue
            if path.is_file():
                zf.write(path, Path(directory.name) / path.relative_to(directory))
    tmp.replace(target)
    digest = sha256(target)
    target.with_name(target.name + '.sha256').write_bytes(f'{digest}  {target.name}\n'.encode('utf-8'))
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build'])
    parser.add_argument('--no-zip', action='store_true')
    args = parser.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    for source_name, name in PACKAGES.items():
        dst, count, changed, extra = build_one(source_name, name)
        digest = None if args.no_zip else zip_dir(dst, RELEASES / f'{name}.zip')
        print(f'{name}: {count} cases, changed {changed}, unlisted files {extra}, '
              f'{digest[:12] if digest else "not zipped"}')


if __name__ == '__main__':
    main()
