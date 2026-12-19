import argparse

from datetime import datetime, timezone

import hashlib

import json

import os

from pathlib import Path, PurePosixPath

import re

import shutil

import subprocess

import time

import uuid

TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY',
            'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def utc():
    return datetime.now(timezone.utc).isoformat()

def inventory(directory, excluded=()):
    result = []
    for path in sorted(Path(directory).rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Symlinks are not allowed in sealed payloads: {path}')
        if path.is_file() and path.name not in excluded and '__pycache__' not in path.parts:
            result.append(dict(path=path.relative_to(directory).as_posix(),
                               bytes=path.stat().st_size, sha256=digest(path)))
    return result

def verify(directory, manifest_name='BACKUP_MANIFEST.json'):
    directory = Path(directory).resolve()
    manifest = read_json(directory / manifest_name)
    names = set()
    for entry in manifest['files']:
        relative = PurePosixPath(entry['path'])
        if relative.is_absolute() or any(x in {'..', '.'} for x in relative.parts) or '\\' in entry['path'] or ':' in entry['path']:
            raise ValueError('Unsafe manifest path')
        key = entry['path'].casefold()
        if key in names:
            raise ValueError('Duplicate manifest path')
        names.add(key)
        path = directory.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(directory) or path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing or unsafe backup file: {relative}')
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'Checksum mismatch: {relative}')
    actual = inventory(directory, excluded=(manifest_name,))
    if {e['path'] for e in actual} != {e['path'] for e in manifest['files']}:
        raise ValueError('Backup file coverage differs from the manifest')
    return dict(run_id=manifest.get('run_id'), manifest_sha256=digest(directory / manifest_name),
                verified_utc=utc(), files=len(actual), bytes=sum(e['bytes'] for e in actual), verified=True)

def run_path(root, run_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', run_id):
        raise ValueError('Invalid run ID')
    base = Path(root).resolve() / 'runs'
    path = base / run_id
    if base.is_symlink() or path.is_symlink() or path.resolve().parent != base.resolve():
        raise ValueError('Unsafe run directory')
    return path

def scheduler_finished(path):
    submission = read_json(path / 'submission.json')
    if submission.get('state') == 'SUBMISSION_FAILED' and not submission.get('job_id'):
        return 'SUBMISSION_FAILED'
    if submission.get('local_fixture'):
        status = read_json(path / 'status.json')
        if status['state'] not in {'COMPLETE', 'FAILED'}:
            raise ValueError('Local fixture is still active')
        return 'LOCAL_FIXTURE_' + status['state']
    job_id = str(submission['job_id'])
    if not re.fullmatch(r'\d+', job_id):
        raise ValueError('Missing scheduler job ID; inspect submission failure manually')
    result = subprocess.run(['sacct', '-X', '-n', '-P', '-j', job_id, '--format=JobIDRaw,State'],
                            text=True, capture_output=True, check=True)
    states = [line.split('|')[1].split()[0].rstrip('+') for line in result.stdout.splitlines()
              if line.split('|')[0] == job_id and len(line.split('|')) >= 2]
    if len(states) != 1 or states[0] not in TERMINAL:
        raise ValueError('Job is not confirmed terminal by sacct; wait before backup/cleanup')
    return states[0]

def seal(root, run_id):
    path = run_path(root, run_id)
    state = scheduler_finished(path)
    (Path(root) / 'receipts').mkdir(exist_ok=True)
    if (path / 'BACKUP_MANIFEST.json').exists():
        return verify(path)
    write_json(path / 'scheduler_terminal.json', dict(state=state, checked_utc=utc()))
    entries = inventory(path, excluded=('BACKUP_MANIFEST.json',))
    write_json(path / 'BACKUP_MANIFEST.json', dict(run_id=run_id, created_utc=utc(),
               scheduler_state=state, files=entries))
    return verify(path)

def clean(root, run_id, expected_sha):
    path = run_path(root, run_id)
    scheduler_finished(path)
    receipt = read_json(Path(root) / 'receipts' / f'{run_id}.json')
    result = verify(path)
    if not (receipt.get('verified') is True and receipt.get('run_id') == run_id
            and receipt.get('manifest_sha256') == expected_sha == result['manifest_sha256']
            and receipt.get('files') == result['files'] and receipt.get('bytes') == result['bytes']):
        raise ValueError('Verified laptop receipt does not match this exact run')
    # Only this verified child of runs/ can be removed. Keep the receipt.
    shutil.rmtree(path)
    return dict(cleaned=run_id, retained_receipt=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['verify-package','seal','verify','clean'])
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--run-id')
    p.add_argument('--directory',type=Path)
    p.add_argument('--receipt',type=Path)
    p.add_argument('--manifest-sha256')
    a=p.parse_args()
    if a.action=='verify-package':
        manifest=read_json(a.root/'PACKAGE_MANIFEST.json')
        for e in manifest['files']:
            f=a.root/e['path']
            if f.is_symlink() or not f.resolve().is_relative_to(a.root.resolve()) or not f.is_file() or f.stat().st_size!=e['bytes'] or digest(f)!=e['sha256']:
                raise ValueError('Package mismatch: '+e['path'])
        result=dict(package_verified=True,files=len(manifest['files']))
    elif a.action=='seal': result=seal(a.root,a.run_id)
    elif a.action=='verify':
        result=verify(a.directory)
        if a.receipt: write_json(a.receipt,result)
    else: result=clean(a.root,a.run_id,a.manifest_sha256)
    print(json.dumps(result))

if __name__=='__main__': main()
