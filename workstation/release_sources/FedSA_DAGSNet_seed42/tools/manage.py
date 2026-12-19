"""Storage-safe package verification, submission, sealing and verified cleanup.

This standard-library tool never connects to another machine. Run it on the
workstation yourself, or locally to verify a downloaded backup.
"""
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

ROOT = Path(__file__).resolve().parents[1]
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


def submit(root, dataset, clients, alpha, pilot=False):
    root = Path(root).resolve()
    account = os.environ.get('DACN_SLURM_ACCOUNT', '')
    python = os.environ.get('DACN_PYTHON', '')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', account) or 'REPLACE' in account:
        raise ValueError('Set your private DACN_SLURM_ACCOUNT locally')
    if not python or not Path(python).is_file():
        raise ValueError('Set DACN_PYTHON to your GPU environment Python executable')
    if dataset not in {'ciciov', 'trustiov'} or clients not in {10, 100} or alpha not in {'0.5', '0.1', '0.01'}:
        raise ValueError('Unsupported scenario')
    if shutil.disk_usage(root).free < 10 * 1024 ** 3:
        raise ValueError('Less than 10 GiB free; back up and clear verified runs first')
    state_dir = root / 'control'
    state_dir.mkdir(exist_ok=True)
    lock = state_dir / 'submit.lock'
    lock.mkdir()  # Atomic; concurrent submissions fail instead of racing.
    try:
        last = state_dir / 'last_submission.json'
        if last.exists() and time.time() - read_json(last)['epoch'] < 3600:
            raise ValueError('University policy: wait at least one hour between submissions')
        for path in (root / 'runs').glob('*'):
            if path.is_dir():
                receipt_path = root / 'receipts' / f'{path.name}.json'
                manifest_path = path / 'BACKUP_MANIFEST.json'
                if not receipt_path.is_file() or not manifest_path.is_file():
                    raise ValueError(f'Back up and verify the previous execution first: {path.name}')
                receipt = read_json(receipt_path)
                if receipt.get('verified') is not True or receipt.get('run_id') != path.name or receipt.get('manifest_sha256') != digest(manifest_path):
                    raise ValueError(f'Invalid backup receipt: {path.name}')
        run_id = f'{dataset}_k{clients}_a{alpha}_seed42_' + ('pilot_' if pilot else '') + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]
        path = run_path(root, run_id)
        path.mkdir(parents=True)
        config = dict(dataset=dataset, clients=clients, alpha=alpha, seed=42, pilot=pilot,
                      run_id=run_id, created_utc=utc(), state='PREPARED')
        write_json(path / 'submission.json', config)
        command = ['sbatch', '--parsable', '--account', account, '--chdir', str(root),
                   '--output', str(path / 'slurm.out'), '--error', str(path / 'slurm.err'),
                   str(root / 'jobs/run.sbatch'), run_id, dataset, str(clients), alpha,
                   'pilot' if pilot else 'production']
        try:
            completed = subprocess.run(command, text=True, capture_output=True, check=True)
        except (subprocess.CalledProcessError, OSError) as error:
            write_json(path / 'submission.json', {**config, 'state': 'SUBMISSION_FAILED',
                       'error': str(error), 'stderr': getattr(error, 'stderr', None)})
            raise
        job_id = completed.stdout.strip().split(';')[0]
        if not job_id.isdigit():
            raise ValueError(f'Unexpected sbatch response: {completed.stdout}')
        write_json(path / 'submission.json', {**config, 'state': 'SUBMITTED', 'job_id': job_id})
        write_json(last, dict(epoch=time.time(), run_id=run_id, job_id=job_id))
        return dict(run_id=run_id, job_id=job_id)
    finally:
        lock.rmdir()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['submit', 'seal', 'verify', 'clean', 'verify-package'])
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--run-id')
    p.add_argument('--directory', type=Path)
    p.add_argument('--receipt', type=Path)
    p.add_argument('--manifest-sha256')
    p.add_argument('--dataset', choices=['ciciov', 'trustiov'], default='ciciov')
    p.add_argument('--clients', type=int, choices=[10, 100], default=10)
    p.add_argument('--alpha', choices=['0.5', '0.1', '0.01'], default='0.5')
    p.add_argument('--pilot', action='store_true')
    a = p.parse_args()
    if a.action == 'verify-package':
        manifest = read_json(a.root / 'PACKAGE_MANIFEST.json')
        for entry in manifest['files']:
            file = a.root / entry['path']
            if file.is_symlink() or not file.resolve().is_relative_to(a.root.resolve()) or not file.is_file() or digest(file) != entry['sha256'] or file.stat().st_size != entry['bytes']:
                raise ValueError(f'Package mismatch: {entry["path"]}')
        result = dict(package_verified=True, files=len(manifest['files']))
    elif a.action == 'verify':
        result = verify(a.directory)
        if a.receipt:
            write_json(a.receipt, result)
    elif a.action == 'seal':
        result = seal(a.root, a.run_id)
    elif a.action == 'clean':
        result = clean(a.root, a.run_id, a.manifest_sha256)
    else:
        result = submit(a.root, a.dataset, a.clients, a.alpha, a.pilot)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
