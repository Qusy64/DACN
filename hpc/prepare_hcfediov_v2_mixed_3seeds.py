"""Build the HC-FedIoV V2 mixed-fleet workstation package, manifest and ZIP.

The package mirrors workstation/FedProto_mixed_3seeds. Shared files must stay
byte-identical to that package; only the method module, settings and labels differ.
The V1 package (HCFedIoV_mixed_3seeds) is left untouched.

Usage (from the DACN root):
    python hpc/prepare_hcfediov_v2_mixed_3seeds.py manifest   # write PACKAGE_MANIFEST.json
    python hpc/prepare_hcfediov_v2_mixed_3seeds.py release    # manifest, ZIP and .sha256 sidecar
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

DACN = Path(__file__).resolve().parents[1]
NAME = 'HCFedIoV_V2_mixed_3seeds'
PACKAGE = DACN / 'workstation' / NAME
REFERENCE = DACN / 'workstation' / 'FedProto_mixed_3seeds'
RELEASES = DACN / 'workstation' / 'releases'
SHARED = ['check_environment.py', 'tools/manage.py', 'src/backbones.py', 'src/benchmark.py',
          'src/report_style.py', 'provenance/environment_versions.json', 'requirements.txt',
          'requirements-torch.txt', 'private.env.sh']
METHOD_FILES = ['README.md', 'jobs/run.sbatch', 'src/export_reports.py', 'src/hcfediov_v2.py',
                'submit.sh', 'suite.json', 'suite.py']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def package_files():
    data = sorted(p.relative_to(PACKAGE).as_posix() for p in (PACKAGE / 'data').rglob('*') if p.is_file())
    files = sorted(SHARED + METHOD_FILES + data, key=str.casefold)
    actual = sorted((p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.name != 'PACKAGE_MANIFEST.json'),
                    key=str.casefold)
    if actual != files:
        raise ValueError(f'Unexpected package contents: {sorted(set(actual) ^ set(files))}')
    return files, data


def check_shared(data):
    for relative in SHARED + data:
        if digest(PACKAGE / relative) != digest(REFERENCE / relative):
            raise ValueError(f'Shared file differs from the FedProto package: {relative}')


def write_manifest():
    files, data = package_files()
    check_shared(data)
    manifest = {'package': NAME, 'files': [
        {'path': relative, 'bytes': (PACKAGE / relative).stat().st_size, 'sha256': digest(PACKAGE / relative)}
        for relative in files]}
    (PACKAGE / 'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Manifest: {len(files)} files; {len(SHARED) + len(data)} shared files match FedProto byte for byte')
    return files


def write_release():
    files = write_manifest()
    RELEASES.mkdir(exist_ok=True)
    target = RELEASES / f'{NAME}.zip'
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(files + ['PACKAGE_MANIFEST.json'], key=str.casefold):
            archive.write(PACKAGE / relative, f'{NAME}/{relative}')
    sidecar = target.with_name(target.name + '.sha256')
    sidecar.write_bytes(f'{digest(target)}  {target.name}\n'.encode('ascii'))
    print(sidecar.read_text(encoding='ascii').strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['manifest', 'release'])
    if parser.parse_args().action == 'manifest':
        write_manifest()
    else:
        write_release()
