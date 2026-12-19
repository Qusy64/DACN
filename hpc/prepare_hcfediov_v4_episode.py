"""Build HC-FedIoV V4 (calibrated) Trust-IoV packages with the EPISODE partition.

Episode partition ("type 2 by episodes", tested locally as tier 11, 2026-12-17):
  * training windows (W=16, stride 2, label = last row) are cut on the CONTIGUOUS
    train stream, exactly like the test windows;
  * windows are grouped into episodes: attack windows whose last-row Trustor is the
    same over consecutive timestamps (at most 3 timestamps); benign windows in
    blocks of 3 consecutive timestamps;
  * whole episodes are assigned to clients by the project's Dirichlet partitioner
    (provenance copy, seed 42), on the label used by the package.
A client trains only on the windows its map lists. The map is precomputed here and
shipped as data/federated_partitions/trustiov/k100/client_windows_dirichlet_alpha_<a>.json;
the loader checks it against the training data (row count, stride, per-client label counts).

Everything else is unchanged versus the source packages: method code, 30 rounds,
settings, seeds, backbones, calibration, compression, features, preprocessing, test set.
Scope: Trust-IoV K=100 only (user decision 2026-12-17; K=10 set aside).

Usage:
    python hpc/prepare_hcfediov_v4_episode.py build [--no-zip]
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DACN = Path(__file__).resolve().parents[1]
BUILD = DACN / 'scratch/hcfediov_v4_episode/build'
RELEASES = DACN / 'workstation/releases/hcfediov_v4_episode'
HARNESS = DACN / 'scratch/hcfediov_v2'
ALPHAS = ('0.01', '0.1', '0.5')
CLIENTS, WINDOW, STRIDE, EPISODE_LEN, MAP_SEED = 100, 16, 2, 3, 42

PACKAGES = {   # name -> (source package, label, family)
    'HCFedIoV_V4E_multi_seed42_k100': (DACN / 'scratch/trust_restore/build/HCFedIoV_V4_seed42_all_trust_restore',
                                       'multi', 'homog'),
    'HCFedIoV_V4E_binary_seed42_k100': (DACN / 'scratch/hcfediov_v4_binary/build/HCFedIoV_V4_binary_seed42_all',
                                        'binary', 'homog'),
    'HCFedIoV_V4E_multi_mixed_3seeds': (DACN / 'scratch/trust_restore/build/HCFedIoV_V4_mixed_3seeds_trust_restore',
                                        'multi', 'mixed'),
    'HCFedIoV_V4E_binary_mixed_3seeds': (DACN / 'scratch/hcfediov_v4_binary/build/HCFedIoV_V4_binary_mixed_3seeds',
                                         'binary', 'mixed'),
}

HELPER = '''

# --- Trust-IoV episode partition (2026-12-17) --------------------------------
# Clients own whole windows of the contiguous train stream (episodes assigned by
# the project's Dirichlet partitioner, seed 42). Maps are precomputed and checked.
TRUST_PARTITION = 'episode'


def load_episode_partition(path, full, num_clients, class_names, stride):
    """Per-client window views of `full` (a SlidingWindowDataset on the whole train stream)."""
    spec = json.loads(path.read_text(encoding='utf-8'))
    if spec.get('format') != 'episode_windows_v1':
        raise ValueError(f'{path.name}: not an episode window map')
    if spec['classes'] != list(class_names):
        raise ValueError(f'{path.name}: classes {spec["classes"]} differ from {list(class_names)}')
    if (spec['window_size'], spec['stride'], spec['train_rows']) != (full.window_size, stride, len(full.X)):
        raise ValueError(f'{path.name}: window size, stride or train rows differ from the data')
    if not np.array_equal(full.starts, np.arange(0, len(full.X) - full.window_size + 1, stride)):
        raise ValueError('Training windows are not a regular stride over the train stream')
    clients = spec['clients']
    if set(clients) != {str(client_id) for client_id in range(num_clients)}:
        raise ValueError(f'Expected exactly client IDs 0 through {num_clients - 1}')
    views = []
    for client_id in range(num_clients):
        starts = np.asarray(clients[str(client_id)], dtype=np.int64)
        if (len(starts) == 0 or np.any(starts % stride) or np.any(np.diff(starts) <= 0)
                or starts[0] < 0 or starts[-1] > full.starts[-1]):
            raise ValueError(f'Client {client_id}: invalid window starts')
        counts = np.bincount(full.y[starts + full.window_size - 1], minlength=len(class_names)).tolist()
        if counts != spec['label_counts'][str(client_id)]:
            raise ValueError(f'Client {client_id}: window labels differ from the map')
        view = copy.copy(full)          # shares X and y; only the window starts differ
        view.starts = starts
        views.append(view)
    return views
'''

V4_PATCHES = [
    ('\n\ndef atomic_checkpoint(path, content):', HELPER + '\n\ndef atomic_checkpoint(path, content):'),
    ("""    partition = root / f'data/federated_partitions/{dataset}/k100/client_indices_dirichlet_alpha_{config["alpha"]}.json'
    indices = json.loads(partition.read_text(encoding='utf-8'))
    if set(indices) != {str(client_id) for client_id in range(100)}:
        raise ValueError('Expected exactly client IDs 0 through 99')
    sources = []
    width = config['window_size']
    for client_id in range(100):
        frame = train.iloc[sorted(indices[str(client_id)])].reset_index(drop=True)
        source = SlidingWindowDataset(frame, columns, target, width, config['train_stride'], encoder)
        if len(source) == 0:""",
     """    if dataset != 'trustiov':
        raise ValueError('The episode partition is defined for Trust-IoV only')
    width = config['window_size']
    full = SlidingWindowDataset(train, columns, target, width, config['train_stride'], encoder)
    episode = load_episode_partition(
        root / f'data/federated_partitions/{dataset}/k100/client_windows_dirichlet_alpha_{config["alpha"]}.json',
        full, 100, class_names, config['train_stride'])
    sources = []
    for client_id in range(100):
        source = episode[client_id]
        if len(source) == 0:"""),
]

BENCHMARK_PATCHES = [
    ("""from .hcfediov_v4 import (""", """from .hcfediov_v4 import load_episode_partition
from .hcfediov_v4 import ("""),
    ("""    partition = Path(args.partition_dir) / f'client_indices_{mode}.json'
    indices = json.loads(partition.read_text(encoding='utf-8'))
    if set(indices) != {str(client_id) for client_id in range(args.clients)}:
        raise ValueError(f'Expected exactly client IDs 0 through {args.clients - 1}')
    sources = []
    for client_id in range(args.clients):
        frame = train.iloc[sorted(indices[str(client_id)])].reset_index(drop=True)
        source = SlidingWindowDataset(frame, columns, target, args.window_size, args.train_stride, encoder)
        if len(source) == 0:""",
     """    full = SlidingWindowDataset(train, columns, target, args.window_size, args.train_stride, encoder)
    episode = load_episode_partition(Path(args.partition_dir) / f'client_windows_{mode}.json',
                                     full, args.clients, classes, args.train_stride)
    sources = []
    for client_id in range(args.clients):
        source = episode[client_id]
        if len(source) == 0:"""),
]

RUN_CASE_PATCHES = [
    ("""        inputs = [train, test, partitions / f"client_indices_{config['mode']}.json"]""",
     """        inputs = [train, test, partitions / f"client_windows_{config['mode']}.json"]"""),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data, indent=2):
    path.write_text(json.dumps(data, indent=indent) + '\n', encoding='utf-8', newline='\n')


def patch(path, patches):
    text = path.read_text(encoding='utf-8')
    for old, new in patches:
        if text.count(old) != 1:
            raise ValueError(f'{path.name}: expected one match for {old[:60]!r}, found {text.count(old)}')
        text = text.replace(old, new)
    path.write_bytes(text.encode('utf-8'))


def make_maps():
    """Episode window maps for both labels, K=100, three alphas, on the full train stream."""
    sys.path.insert(0, str(HARNESS))
    import harness  # canonical preprocessing (same CSVs and code path as the packages)
    from sklearn.preprocessing import LabelEncoder
    base = harness.V1 / 'data/processed'
    train, _, cols, target, enc, classes = harness.load_data('trustiov', base / 'trust_iov_train.csv',
                                                             base / 'trust_iov_test.csv')
    partitioner = harness.dirichlet_partitioner()
    maps = {}
    for label in ('multi', 'binary'):
        frame, tgt, encoder, names = train, target, enc, classes
        if label == 'binary':
            flag = train['IsAttacking'].astype(str).str.strip()
            if not set(flag.unique()) <= {'Yes', 'No'}:
                raise ValueError('IsAttacking must be Yes or No')
            frame = train.copy()
            frame['binary_attack'] = np.where(flag == 'Yes', 'ATTACK', 'BENIGN')
            tgt = 'binary_attack'
            encoder = LabelEncoder().fit(frame[tgt])
            names = encoder.classes_.tolist()
        full = harness.SlidingWindowDataset(frame, cols, tgt, WINDOW, STRIDE, encoder)
        episodes, window_label = harness.episode_windows(frame, full, encoder, EPISODE_LEN)
        codes = np.array([code for code, _ in episodes])
        for alpha in ALPHAS:
            assignment = partitioner(codes, names, num_clients=CLIENTS, alpha=float(alpha), window_size=1,
                                     seed=MAP_SEED)
            clients, counts, sizes = {}, {}, []
            covered = np.zeros(len(frame), dtype=np.int32)
            for cid in range(CLIENTS):
                ids = sorted(j for e in assignment[cid] for j in episodes[e][1])
                starts = full.starts[ids].astype(int)
                clients[str(cid)] = starts.tolist()
                counts[str(cid)] = np.bincount(window_label[ids], minlength=len(names)).tolist()
                sizes.append(len(ids))
                held = np.zeros(len(frame), dtype=bool)          # rows this client holds (unique)
                for s in starts:
                    held[s:s + WINDOW] = True
                covered += held
            assigned = sorted(j for cid in range(CLIENTS) for e in assignment[cid] for j in episodes[e][1])
            if assigned != list(range(len(full))):
                raise ValueError(f'{label} alpha {alpha}: every window must be assigned exactly once')
            maps[(label, alpha)] = dict(
                format='episode_windows_v1', label=label, classes=names, window_size=WINDOW, stride=STRIDE,
                episode_len=EPISODE_LEN, seed=MAP_SEED, alpha=alpha, num_clients=CLIENTS,
                train_rows=int(len(frame)), windows=int(len(full)), episodes=len(episodes),
                windows_per_client_min=int(min(sizes)), windows_per_client_median=float(np.median(sizes)),
                clients_missing_a_class=int(sum(min(c) == 0 for c in counts.values())),
                row_duplication=float(covered.sum() / max(1, int((covered > 0).sum()))),
                label_counts=counts, clients=clients)
            print(f'map {label} alpha {alpha}: {len(episodes)} episodes, {len(full)} windows, '
                  f'min/median {min(sizes)}/{np.median(sizes):.0f}, '
                  f'missing a class {maps[(label, alpha)]["clients_missing_a_class"]}, '
                  f'dup {maps[(label, alpha)]["row_duplication"]:.2f}', flush=True)
    return maps


def readme(name, source, label, family, count):
    submit = 'bash submit.sh' if family == 'mixed' else 'bash submit.sh all'
    preflight = ('bash submit.sh --dry-run' if family == 'mixed'
                 else '# (no dry-run mode in this suite; the checks above are the preflight)')
    label_text = ('original per-row label IsAttacking (Yes -> ATTACK, No -> BENIGN)' if label == 'binary'
                  else 'project 4-class label (BENIGN, ON_OFF, OPPORTUNISTIC, SELF_PROMOTING)')
    return f"""# {name}: HC-FedIoV V4 (calibrated), Trust-IoV, episode partition

Runs {count} Trust-IoV K=100 cases of `{source}` with the {label_text}
and the EPISODE client partition instead of the row-level Dirichlet maps.

Episode partition: training windows (16 rows, stride 2, label of the last row) are
cut on the contiguous train stream, like the test windows. Windows are grouped into
episodes (attack: same attacking Trustor over at most 3 consecutive timestamps;
benign: blocks of 3 timestamps) and whole episodes are assigned to the 100 clients
by the project's Dirichlet partitioner (seed 42). Each client trains only on the
windows listed in `data/federated_partitions/trustiov/k100/client_windows_dirichlet_alpha_<a>.json`.
Consecutive windows overlap, so a train row can belong to windows held by more than
one client (`row_duplication` in each map).

Changed versus `{source}`: `src/hcfediov_v4.py` (map loader, client windows){'' if family == 'mixed' else ', `src/hcfediov_v4_benchmark.py`, `run_case.py` (input file name)'},
the window maps, and `restore_scope.json` (K=100 only). Method code, 30 rounds, settings, seeds,
backbones, calibration, compression, features, preprocessing and the test set are unchanged.

## Commands (in this folder, after `unzip` next to the other packages)

```bash
source ./private.env.sh && "$DACN_PYTHON" tools/manage.py verify-package --root . && "$DACN_PYTHON" check_environment.py
{preflight}
```

REAL SUBMISSION ({count} cases, one Slurm job; one-hour spacing applies):

```bash
{submit}
```
"""


def build_one(name, source, label, family, maps):
    dst = BUILD / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(source, dst, ignore=shutil.ignore_patterns('__pycache__', 'runs', 'control'))
    patch(dst / 'src/hcfediov_v4.py', V4_PATCHES)
    changed = ['src/hcfediov_v4.py']
    if family == 'homog':
        patch(dst / 'src/hcfediov_v4_benchmark.py', BENCHMARK_PATCHES)
        patch(dst / 'run_case.py', RUN_CASE_PATCHES)
        changed += ['src/hcfediov_v4_benchmark.py', 'run_case.py']
    map_dir = dst / 'data/federated_partitions/trustiov/k100'
    added = []
    for alpha in ALPHAS:
        path = map_dir / f'client_windows_dirichlet_alpha_{alpha}.json'
        path.write_text(json.dumps(maps[(label, alpha)], separators=(',', ':')) + '\n', encoding='utf-8',
                        newline='\n')
        added.append(path.relative_to(dst).as_posix())
    scope = json.loads((dst / 'restore_scope.json').read_text(encoding='utf-8'))
    if 'cases' in scope:   # homogeneous suite: keep K=100 only
        scope['cases'] = [c for c in scope['cases'] if int(c['clients']) == 100]
        scope['case_ids'] = [c['id'] for c in scope['cases']]
    elif not all('_k100_' in c for c in scope['case_ids']):
        raise ValueError('Mixed-fleet scope must contain K=100 cases only')
    scope.update(purpose='HC-FedIoV V4 calibrated, Trust-IoV K=100, episode partition',
                 label=('binary: IsAttacking Yes -> ATTACK, No -> BENIGN' if label == 'binary' else '4-class'),
                 partition='episode windows (episode_len 3, Dirichlet seed 42), see EPISODE_README.md')
    write_json(dst / 'restore_scope.json', scope)
    removed = [r for r in ('RESTORE_README.md', 'BINARY_README.md') if (dst / r).is_file()]
    for r in removed:
        (dst / r).unlink()
    (dst / 'EPISODE_README.md').write_bytes(
        readme(name, source.name, label, family, len(scope['case_ids'])).encode('utf-8'))
    manifest = json.loads((dst / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    touched = set(changed) | set(added) | {'restore_scope.json', 'EPISODE_README.md'}
    entries = [e for e in manifest['files'] if e['path'] not in removed and e['path'] not in touched]
    for rel in sorted(touched):
        f = dst / rel
        entries.append(dict(path=rel, bytes=f.stat().st_size, sha256=sha256(f)))
    manifest['files'] = sorted(entries, key=lambda e: e['path'])
    manifest['episode_partition'] = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                                         source_package=source.name, label=label, changed_files=sorted(changed),
                                         added_files=added, scope='Trust-IoV K=100')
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
    maps = make_maps()
    for name, (source, label, family) in PACKAGES.items():
        dst, count, changed, extra = build_one(name, source, label, family, maps)
        digest = None if args.no_zip else zip_dir(dst, RELEASES / f'{name}.zip')
        print(f'{name}: {count} cases, changed {changed}, unlisted files {extra}, '
              f'{digest[:12] if digest else "not zipped"}', flush=True)


if __name__ == '__main__':
    main()
