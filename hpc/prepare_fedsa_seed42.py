"""Build only the user-selected FedSA seed42 upload package from its notebook."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hpc.build import build, sha

PACKAGE = ROOT / 'workstation/FedSA_DAGSNet_seed42'


def seal():
    excluded = {'runs', 'control', 'environments', 'receipts', '__pycache__', 'generated'}
    files = []
    for path in sorted(PACKAGE.rglob('*')):
        relative = path.relative_to(PACKAGE)
        if path.is_file() and not (set(relative.parts) & excluded) and path.name not in {'PACKAGE_MANIFEST.json', 'private.env.sh'} and path.suffix != '.pyc':
            files.append(dict(path=relative.as_posix(), bytes=path.stat().st_size, sha256=sha(path)))
    (PACKAGE / 'PACKAGE_MANIFEST.json').write_text(json.dumps(dict(campaign='FedSA_DAGSNet_seed42', files=files), indent=2) + '\n')
    release = ROOT / 'workstation/releases'
    release.mkdir(exist_ok=True)
    path = release / 'FedSA_DAGSNet_seed42.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for entry in files + [dict(path='PACKAGE_MANIFEST.json')]:
            archive.write(PACKAGE / entry['path'], 'FedSA_DAGSNet_seed42/' + entry['path'])
    digest = sha(path)
    path.with_suffix('.zip.sha256').write_text(digest + '  ' + path.name + '\n')
    print(json.dumps(dict(archive=str(path), bytes=path.stat().st_size, sha256=digest, files=len(files))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seal-only', action='store_true')
    args = p.parse_args()
    if args.seal_only:
        seal()
        return
    notebook = ROOT / 'federated_train_src/Src/FedSA.ipynb'
    original_hash = sha(notebook)
    generated = build('FedSA', destination=PACKAGE / 'generated')
    src = PACKAGE / 'src'
    src.mkdir(exist_ok=True)
    for origin, target in [('simulator.py', 'fedsa.py'), ('export_reports.py', 'export_reports.py')]:
        shutil.copyfile(generated / origin, src / target)
    provenance = PACKAGE / 'provenance'
    provenance.mkdir(exist_ok=True)
    shutil.copyfile(generated / 'build.json', provenance / 'source_build.json')
    shutil.copyfile(notebook, provenance / 'FedSA.ipynb')
    shutil.copyfile(ROOT / 'reports/audits/FedSA_DAGSNet_implementation.md', provenance / 'inherited_method_qualifications.md')
    versions = {name: importlib.metadata.version(name) for name in
                ['torch', 'numpy', 'pandas', 'scikit-learn', 'matplotlib', 'openpyxl', 'scipy']}
    (provenance / 'environment_versions.json').write_text(json.dumps(dict(python=sys.version, packages=versions), indent=2) + '\n')
    for name in ['ciciov2024_train.csv', 'ciciov2024_test.csv', 'trust_iov_train.csv', 'trust_iov_test.csv']:
        output = PACKAGE / 'data/processed' / name
        output.parent.mkdir(parents=True, exist_ok=True)
        source = ROOT / 'Data_Clients/processed' / name
        if not output.exists() or sha(source) != sha(output):
            shutil.copyfile(source, output)
    scenarios = []
    for dataset, rounds in [('ciciov', 10), ('trustiov', 30)]:
        for clients in [10, 100]:
            for alpha in ['0.5', '0.1', '0.01']:
                name = f'client_indices_dirichlet_alpha_{alpha}.json'
                rel = Path(dataset) / f'k{clients}' / name
                output = PACKAGE / 'data/federated_partitions' / rel
                output.parent.mkdir(parents=True, exist_ok=True)
                source = ROOT / 'Data_Clients/federated_partitions' / rel
                if not output.exists() or sha(source) != sha(output):
                    shutil.copyfile(source, output)
                job = f'{dataset}_k{clients}_alpha_{alpha}'
                content = '#!/bin/bash\nset -euo pipefail\nROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"\nbash "$ROOT/submit.sh" --dataset ' + dataset + ' --clients ' + str(clients) + ' --alpha ' + alpha + '\n'
                (PACKAGE / 'jobs' / f'{job}.sh').write_text(content, newline='\n')
                scenarios.append(dict(id=job, dataset=dataset, clients=clients, alpha=alpha, rounds=rounds,
                                      model='DAGSNet', seed=42, batch_size=64, state='NOT_RUN'))
    (PACKAGE / 'scenarios.json').write_text(json.dumps(dict(method='FedSA', seed=42, scenarios=scenarios), indent=2) + '\n')
    assert sha(notebook) == original_hash
    print(json.dumps(dict(prepared=str(PACKAGE), notebook_unchanged=True, notebook_sha256=original_hash, scenarios=len(scenarios))))


if __name__ == '__main__':
    main()
