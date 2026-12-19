"""Build the HC-FedIoV V3 homogeneous-fleet seed suites (seeds 42, 1042, 2042).

Each package mirrors workstation/FedTGP_seed1042_all: same layout, 72 scenarios,
data, exporter and Slurm/coordinator flow. The method core is the byte-identical
module of workstation/HCFedIoV_V3_mixed_3seeds. Seed packages differ only in seed
text. The V1 and V2 packages are left untouched.

Usage (from the DACN root):
    python hpc/prepare_hcfediov_v3_seed_all.py render    # (re)write packages and manifests
    python hpc/prepare_hcfediov_v3_seed_all.py release   # render, then ZIP and .sha256 per seed
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

DACN = Path(__file__).resolve().parents[1]
WORKSTATION = DACN / 'workstation'
TEMPLATE = DACN / 'hpc' / 'templates' / 'hcfediov_v3_seed_all'
SEED_SUITE = WORKSTATION / 'FedTGP_seed1042_all'
MIXED = WORKSTATION / 'HCFedIoV_V3_mixed_3seeds'
SEEDS = (42, 1042, 2042)
FROM_SEED_SUITE = ['check_environment.py', 'tools/manage.py', 'tools/audit_inputs.py', 'private.env.sh',
                   'requirements.txt', 'requirements-torch.txt', 'provenance/environment_versions.json',
                   'src/export_reports.py']
FROM_MIXED = ['src/hcfediov_v3.py', 'src/backbones.py', 'src/benchmark.py']
RENDERED = ['README.md', 'run_case.py', 'suite_seed{{SEED}}.py', 'submit.sh', 'jobs/run.sbatch',
            'backup_to_laptop.sh', 'src/hcfediov_v3_benchmark.py', 'hcfediov_v3_settings.json']
WALL_HOURS = {'StandardMLP': 36, 'Standard1DCNN': 36, 'StandardGRU': 36,
              'LightweightBERT': 72, 'EXLSTM': 48, 'DAGSNet': 72}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if digest(source) != digest(target):
        raise ValueError(f'Copy mismatch: {target}')


def scenarios(seed):
    reference = json.loads((SEED_SUITE / 'scenarios.json').read_text(encoding='utf-8'))
    if reference['wall_hours'] != WALL_HOURS or len(reference['scenarios']) != 72:
        raise ValueError('Reference seed suite changed')
    keep = ('id', 'dataset', 'clients', 'alpha', 'rounds', 'model', 'batch_size')
    return {'seed': seed, 'method': 'HC-FedIoV V3', 'wall_hours': WALL_HOURS,
            'scenarios': [dict({k: case[k] for k in keep}, seed=seed) for case in reference['scenarios']]}


def render(seed):
    name = f'HCFedIoV_V3_seed{seed}_all'
    package = WORKSTATION / name
    package.mkdir(exist_ok=True)
    for relative in FROM_SEED_SUITE:
        copy(SEED_SUITE / relative, package / relative)
    for relative in FROM_MIXED:
        copy(MIXED / relative, package / relative)
    for source in sorted((SEED_SUITE / 'data').rglob('*')):
        if source.is_file():
            target = package / source.relative_to(SEED_SUITE)
            if not target.is_file() or digest(target) != digest(source):
                copy(source, target)
    for relative in RENDERED:
        text = (TEMPLATE / relative).read_text(encoding='utf-8').replace('{{SEED}}', str(seed))
        if '{{' in text and relative != 'src/hcfediov_v3_benchmark.py':
            raise ValueError(f'Unrendered placeholder in {relative}')
        target = package / relative.replace('{{SEED}}', str(seed))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8', newline='\n')
    (package / 'scenarios.json').write_text(json.dumps(scenarios(seed), indent=2) + '\n', encoding='utf-8', newline='\n')
    build = {'method': 'HC-FedIoV V3', 'seed': seed,
             'method_specification': ('workstation/HCFedIoV_V3_mixed_3seeds/README.md (V2 rule A-E; V3 auxiliary '
                                      'rule disables E for one architecture; compression; deployment EMA)'),
             'method_selection': 'scratch/hcfediov_v2 Stage 1 and tier-1/2 validation on training-derived splits',
             'method_core_sha256': digest(package / 'src/hcfediov_v3.py'),
             'method_core_source': 'workstation/HCFedIoV_V3_mixed_3seeds/src/hcfediov_v3.py (byte-identical)',
             'simulator_sha256': digest(package / 'src/hcfediov_v3_benchmark.py'),
             'settings_sha256': digest(package / 'hcfediov_v3_settings.json'),
             'settings_match_mixed_suite': True,
             'reference_suite': 'workstation/FedTGP_seed1042_all (layout, scenarios, data, exporter, tools)',
             'changes': ['HC-FedIoV V3 method core from the V3 mixed-fleet package',
                         'Homogeneous-fleet simulator: compressed uploads and broadcasts with error feedback, '
                         'deployment-EMA global model on shared anchors, raw-global and final-round local diagnostics',
                         'HC-FedIoV V3 checkpoint validation', 'Seed-only text differences across the three suites']}
    settings = json.loads((package / 'hcfediov_v3_settings.json').read_text(encoding='utf-8'))['hcfediov_v3']
    if settings != json.loads((MIXED / 'suite.json').read_text(encoding='utf-8'))['hcfediov_v3']:
        raise ValueError('Homogeneous V3 settings differ from the mixed-fleet suite')
    (package / 'provenance/source_build.json').write_text(json.dumps(build, indent=2) + '\n', encoding='utf-8', newline='\n')
    files = sorted(p.relative_to(package).as_posix() for p in package.rglob('*')
                   if p.is_file() and '__pycache__' not in p.parts and p.name != 'PACKAGE_MANIFEST.json'
                   and p.parts[len(package.parts)] not in ('runs', 'control'))
    manifest = {'campaign': name, 'files': [{'path': f, 'bytes': (package / f).stat().st_size,
                                             'sha256': digest(package / f)} for f in files]}
    (package / 'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'{name}: {len(files)} manifest files')
    return package, files


def release(package, files):
    target = WORKSTATION / 'releases' / f'{package.name}.zip'
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(files + ['PACKAGE_MANIFEST.json']):
            archive.write(package / relative, f'{package.name}/{relative}')
    sidecar = target.with_name(target.name + '.sha256')
    sidecar.write_bytes(f'{digest(target)}  {target.name}\n'.encode('ascii'))
    print(sidecar.read_text(encoding='ascii').strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['render', 'release'])
    action = parser.parse_args().action
    for seed in SEEDS:
        package, files = render(seed)
        if action == 'release':
            release(package, files)
