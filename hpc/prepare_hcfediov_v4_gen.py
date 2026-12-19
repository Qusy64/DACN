"""Stage and release a standalone, paired HC-FedIoV V4 generator benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from prepare_hcfediov_v4_episode import HELPER, V4_PATCHES


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'workstation/HCFedIoV_V4_mixed_3seeds'
TEMPLATE = ROOT / 'hpc/templates/hcfediov_v4_gen'
NAME = 'HCFedIoV_V4Gen_3seeds'
DEST = ROOT / 'workstation' / NAME
RELEASES = ROOT / 'workstation/releases'


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Adapter anchor missing or ambiguous: {before[:140]!r}')
    return source.replace(before, after, 1)


def patch(path, edits):
    content = path.read_text(encoding='utf-8')
    for before, after in edits:
        content = replace_once(content, before, after)
    path.write_text(content, encoding='utf-8', newline='\n')


def patch_simulator(stage):
    row_loader, episode_loader = V4_PATCHES[1]
    # Reuse the reviewed episode loader while retaining the original CIC branch.
    row_body = row_loader[:row_loader.index('        if len(source) == 0:')]
    setup, client_loop = row_body.split('    sources = []\n')
    _, make_source = client_loop.split('    for client_id in range(100):\n')
    episode_body = episode_loader[
        episode_loader.index('    full = SlidingWindowDataset'):episode_loader.index('    sources = []')
    ]
    indented = lambda content: ''.join('    ' + line for line in content.splitlines(keepends=True))
    combined = ('    width = config["window_size"]\n    if dataset == "trustiov":\n'
                + indented(episode_body) + '    else:\n'
                + indented(setup.removesuffix('    width = config[\'window_size\']\n'))
                + '    sources = []\n    for client_id in range(100):\n'
                + '        if dataset == "trustiov":\n            source = episode[client_id]\n'
                + '        else:\n' + indented(make_source) + '        if len(source) == 0:')
    patch(stage / 'src/hcfediov_v4.py', [
        ('from .backbones import build_model',
         'from .backbones import build_model\nfrom .window_generator import fit_generators, sample_batch'),
        ('\n\ndef atomic_checkpoint(path, content):', HELPER + '\n\ndef atomic_checkpoint(path, content):'),
        ("    if spec.get('format') != 'episode_windows_v1':",
         "    if spec.get('format') != 'episode_windows_v1' or (spec['episode_len'], spec['seed']) != (3, 42):"),
        ("    return views\n", """    owned = np.concatenate([view.starts for view in views])
    if not np.array_equal(np.sort(owned), full.starts):
        raise ValueError(f'{path.name}: each training window must have exactly one owner')
    return views
"""),
        ('Canonical preprocessing and K=100 client windows (identical to the V3 package).',
         'Canonical CIC row maps and Trust behavior-only episode windows.'),
        ("""        columns = ['Trustor', 'Trustee', 'Experience of Interaction', 'Frequency of Interaction',""",
         """        columns = ['Experience of Interaction', 'Frequency of Interaction',"""),
        ('        train, test = (preprocess_trust_iov_df(frame, reference_df=train) for frame in (train, test))',
         """        feature_frames = tuple(frame[[*columns, target]] for frame in (train, test))
        train, test = (preprocess_trust_iov_df(frame, reference_df=feature_frames[0]) for frame in feature_frames)"""),
        (row_loader, combined),
        ('def local_train(model, loader, anchors, weights, settings, round_number, device):',
         """def local_train(model, loader, anchors, weights, settings, round_number, device,
                generators=None, absent=None, augmentation=None, rng=None):"""),
        ('    losses, steps, windows = [], 0, 0\n',
         '    losses, steps, windows, synthetic_windows = [], 0, 0, 0\n'),
        ('            x, y = x.to(device), y.to(device)\n            singleton_norms',
         """            real_count = len(y)
            if absent is not None:
                x, y = sample_batch(x, y, generators, absent, augmentation['ratio'], rng)
                synthetic_windows += len(y) - real_count
            x, y = x.to(device), y.to(device)
            singleton_norms"""),
        ("            loss = (weights[y] * F.cross_entropy(logits, y, reduction='none')).mean()",
         """            real_labels = y[:real_count]
            loss = (weights[real_labels] * F.cross_entropy(logits[:real_count], real_labels, reduction='none')).mean()
            if len(y) > real_count:
                loss = loss + augmentation['loss_weight'] * F.cross_entropy(logits[real_count:], y[real_count:])"""),
        ('            windows += x.shape[0]\n', '            windows += real_count\n'),
        ('    return float(torch.stack(losses).mean()), steps, windows, lr\n',
         '    return float(torch.stack(losses).mean()), steps, windows, lr, synthetic_windows\n'),
        ("    test_batches = list(DataLoader(test_set, batch_size=config['eval_batch_size']))",
         """    augmentation = config['augmentation']
    generators, generator_setup = None, None
    absent_classes = [None] * len(assignments)
    if augmentation['enabled']:
        generators, generator_setup = fit_generators(sources, len(classes), augmentation)
        for client_id, supports in enumerate(full_supports):
            missing = sorted(set(range(len(classes))) - set(supports))
            if missing:
                absent_classes[client_id] = torch.tensor(missing, dtype=torch.long)
        print(f'  Generator setup: {generator_setup}', flush=True)
    test_batches = list(DataLoader(test_set, batch_size=config['eval_batch_size']))"""),
        ("'local_steps': 0, 'train_windows': 0, 'prototype_windows': 0,",
         "'local_steps': 0, 'train_windows': 0, 'synthetic_windows': 0, 'prototype_windows': 0,"),
        ("""                    loss, steps, windows, lr = local_train(model, loader, anchors, weights[client_id], settings,
                                                           round_number, device)""",
         """                    rng = None
                    if absent_classes[client_id] is not None:
                        rng = torch.Generator().manual_seed(
                            config['seed'] * 1000003 + round_number * 1009 + 2 * client_id + int(key == AUX))
                    loss, steps, windows, lr, synthetic = local_train(
                        model, loader, anchors, weights[client_id], settings, round_number, device,
                        generators, absent_classes[client_id], augmentation, rng)"""),
        ("                record['train_windows'] += windows",
         "                record['train_windows'] += windows\n                record['synthetic_windows'] += synthetic"),
        ("                                             'class_names': classes, 'round_history': history})",
         """                                             'class_names': classes, 'round_history': history,
                                             'generator_setup': generator_setup})"""),
    ])


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8', newline='\n')


def stage_package():
    DEST.mkdir()
    for folder in ('data', 'jobs', 'provenance', 'src', 'tools'):
        shutil.copytree(BASE / folder, DEST / folder, ignore=shutil.ignore_patterns('__pycache__'))
    for filename in ('check_environment.py', 'private.env.sh', 'requirements.txt', 'requirements-torch.txt',
                     'suite.py', 'suite.json', 'submit.sh'):
        shutil.copyfile(BASE / filename, DEST / filename)
    for filename in ('README.md', 'CRITERIA.md', 'paired_reports.py'):
        shutil.copyfile(TEMPLATE / filename, DEST / filename)
    shutil.copyfile(TEMPLATE / 'window_generator.py', DEST / 'src/window_generator.py')
    patch_simulator(DEST)
    from hcfediov_v4_gen_suite import patch_suite
    patch_suite(DEST, patch, TEMPLATE)
    subprocess.run([sys.executable, '-B', str(TEMPLATE / 'build_episode_maps.py'), str(DEST)], check=True)
    write_json(DEST / 'provenance/generator_source.json', {
        'baseline_manifest_sha256': digest(BASE / 'PACKAGE_MANIFEST.json'),
        'validation_harness_sha256': digest(ROOT / 'scratch/hcfediov_v2/harness.py'),
        'episode_builder_sha256': digest(TEMPLATE / 'build_episode_maps.py'),
        'criteria_sha256': digest(DEST / 'CRITERIA.md'),
    })
    paths = sorted(path for path in DEST.rglob('*') if path.is_file())
    write_json(DEST / 'PACKAGE_MANIFEST.json', {'package': NAME, 'files': [
        {'path': path.relative_to(DEST).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest(path)}
        for path in paths
    ]})


def release():
    subprocess.run([sys.executable, '-B', str(DEST / 'tools/manage.py'), 'verify-package', '--root', str(DEST)],
                   check=True)
    RELEASES.mkdir(exist_ok=True)
    archive = RELEASES / f'{NAME}.zip'
    manifest = json.loads((DEST / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    paths = sorted([item['path'] for item in manifest['files']] + ['PACKAGE_MANIFEST.json'])
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as stream:
        for name in paths:
            stream.write(DEST / name, f'{NAME}/{name}')
    archive.with_suffix('.zip.sha256').write_text(f'{digest(archive)}  {archive.name}\n',
                                                  encoding='ascii', newline='\n')
    print(archive)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['stage', 'release'])
    args = parser.parse_args()
    (stage_package if args.action == 'stage' else release)()
