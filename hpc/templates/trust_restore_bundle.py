"""Run several Trust-IoV restore packages sequentially inside ONE Slurm job.

Members are unchanged restore packages extracted next to this bundle folder
(same parent directory). For every member this coordinator performs the same
preparation its own suite `submit` performs (package verification, environment
check, scope check, run folder, source snapshot, submission record), then one
`sbatch` starts this file's `_run` action, which executes each member's own
suite `_run` entry point in turn, in the member's own package root.

Chain: bundle.json may name a `next` bundle folder (same parent directory). When
a full (not --members) submission of this bundle finishes inside Slurm, it
submits the next bundle with that bundle's own submit.sh, so one REAL SUBMISSION
of the first part runs every part in order. Each hand-off is a normal
submission: the shared one-hour rule and all member checks apply. The chain
stops when a STOP_TRUST_RESTORE_CHAIN file exists in the parent directory, when
the next bundle already has a submission, or when the job is killed (time-out).

Actions:
  submit [--dry-run] [--members A B ...] [--no-chain]   prepare members, submit one job
  _run --run-id ID                         (inside Slurm only) execute members
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')
    tmp.replace(path)


STOP_FILE = 'STOP_TRUST_RESTORE_CHAIN'


def chain_roots(root):
    """This bundle and every later bundle reachable through `next`."""
    roots, seen = [root], {root}
    while True:
        nxt = read_json(roots[-1] / 'bundle.json').get('next')
        if not nxt:
            return roots
        path = (root.parent / nxt).resolve()
        if path in seen or not (path / 'bundle.json').is_file():
            raise ValueError(f'Broken bundle chain at {nxt}')
        seen.add(path)
        roots.append(path)


def bundle_spec(root):
    spec = read_json(root / 'bundle.json')
    if not spec.get('members') or len({m['package'] for m in spec['members']}) != len(spec['members']):
        raise ValueError('bundle.json must list unique member packages')
    return spec


def member_root(root, member):
    path = (root.parent / member['package']).resolve()
    if not (path / 'restore_scope.json').is_file():
        raise ValueError(f'Member package not found next to the bundle: {path}')
    return path


def load_suite(path):
    suites = sorted(path.glob('suite_seed*.py'))
    if len(suites) != 1:
        raise ValueError(f'{path.name}: expected one suite_seed*.py')
    spec = importlib.util.spec_from_file_location(f'bundle_member_{path.name}', suites[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return suites[0], module


def member_cases(module, path, helper):
    # The restore wrapper forwards to the original builder: cases(root, helper, model)
    # for the all-backbone suites, cases(root, helper) for single-backbone suites.
    all_mode = len(inspect.signature(module._restore_original_cases).parameters) >= 3
    result = module.cases(path, helper, 'all') if all_mode else module.cases(path, helper)
    return (result[0] if isinstance(result, tuple) else result), all_mode


def check_member(path, python, member):
    subprocess.run([python, str(path / 'tools/manage.py'), 'verify-package', '--root', str(path)], check=True)
    subprocess.run([python, str(path / 'check_environment.py')], check=True)
    patch_sums = path / 'SUITE_PATCH.sha256'
    if patch_sums.is_file():      # FedSA_DAGSNet_seed42: suite extension files are hashed here
        for line in patch_sums.read_text(encoding='utf-8').splitlines():
            expected, name = line.split(maxsplit=1)
            if digest(path / name.strip()) != expected:
                raise ValueError(f'{path.name}: SUITE_PATCH mismatch for {name}')
    suite, module = load_suite(path)
    helper = module.helpers(path)
    selected, all_mode = member_cases(module, path, helper)
    scope = read_json(path / 'restore_scope.json')
    ids = [c['id'] for c in selected]
    if sorted(ids) != sorted(scope['case_ids']) or len(ids) != member['cases']:
        raise ValueError(f'{path.name}: selected cases differ from restore_scope.json / bundle.json')
    for status in (path / 'runs').glob('*/status.json'):
        if read_json(status).get('state') == 'COMPLETE':
            raise ValueError(f'{path.name}: already has a COMPLETE run ({status.parent.name}); '
                             'drop it from this bundle with --members')
    if shutil.disk_usage(path).free < 10 * 1024 ** 3:
        raise ValueError('Less than 10 GiB free; refusing submission')
    return suite, module, helper, selected, all_mode


def prepare_member(path, suite, helper, selected, all_mode, bundle_id, stamp):
    document = read_json(path / 'scenarios.json')
    models = sorted({c['model'] for c in selected})
    model = 'all' if all_mode else models[0]
    run_id = f"{suite.stem}{'_all' if all_mode else ''}_{stamp}_{uuid.uuid4().hex[:8]}"
    directory = helper.run_path(path, run_id)
    directory.mkdir(parents=True)
    source = directory / 'source'
    source.mkdir()
    shutil.copyfile(suite, source / suite.name)
    original = (path / 'jobs/run.sbatch').read_text(encoding='utf-8')
    prefix = original.split('RUN_ID="$1"', 1)[0]
    if prefix == original:
        raise ValueError(f'{path.name}: original Slurm template no longer matches')
    script = source / 'suite.sbatch'
    script.write_text(prefix + f'"$DACN_PYTHON" -u "$ROOT/runs/$1/source/{suite.name}" '
                      '_run --root "$ROOT" --run-id "$1"\n', encoding='utf-8', newline='\n')
    metadata = dict(state='PREPARED', run_id=run_id, suite=True, method=document['method'],
                    model=model, seed=document['seed'], scenarios=selected, created_utc=utc(),
                    coordinator_sha256=digest(source / suite.name),
                    slurm_script_sha256=digest(script), bundle_run_id=bundle_id)
    write_json(directory / 'submission.json', metadata)
    return run_id, directory, metadata


def check_bundle(root, python, only=None):
    spec = bundle_spec(root)
    members = [m for m in spec['members'] if not only or m['package'] in only]
    if only and len(members) != len(set(only)):
        raise ValueError('Unknown member in --members')
    checked = []
    for member in members:
        path = member_root(root, member)
        checked.append((member, path) + check_member(path, python, member))
    plan = dict(bundle=spec['name'], members=[(m['package'], m['cases']) for m in members],
                cases=sum(m['cases'] for m in members), partition=spec['partition'], gres=spec['gres'],
                cpus=spec['cpus'], mem=spec['mem'], wall_hours=spec['hours'],
                estimated_gpu_hours=round(sum(m['estimated_hours'] for m in members), 1),
                next=spec.get('next'))
    return spec, checked, plan


def submit(root, dry_run, only, chain=True):
    root = root.resolve()
    python = os.environ.get('DACN_PYTHON', '')
    account = os.environ.get('DACN_SLURM_ACCOUNT', '')
    if not python or not Path(python).is_file():
        raise ValueError('Set DACN_PYTHON to the existing venv interpreter')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', account) or 'REPLACE' in account:
        raise ValueError('Set DACN_SLURM_ACCOUNT in private.env.sh')
    chain = chain and not only and bool(bundle_spec(root).get('next'))
    spec, checked, plan = check_bundle(root, python, only)
    plan['chain'] = chain
    later = []
    if chain:   # check every later part now, so a broken part is found before anything runs
        for path in chain_roots(root)[1:]:
            if any((path / 'runs').glob('bundle_*')):
                raise ValueError(f'{path.name} already has a submission; submit with --no-chain')
            later.append(check_bundle(path, python)[2])
    if dry_run:
        print(json.dumps(dict(plan, dry_run=True), indent=2))
        for item in later:
            print(json.dumps(dict(item, dry_run=True, submitted_by='previous part at its end'), indent=2))
        if later:
            total = plan['estimated_gpu_hours'] + sum(i['estimated_gpu_hours'] for i in later)
            print(f"CHAIN: {1 + len(later)} parts, {plan['cases'] + sum(i['cases'] for i in later)} cases, "
                  f"about {total:.1f} GPU hours plus queue time between parts")
        return
    control = root.parent / '.fedsa_submission_control'
    control.mkdir(exist_ok=True)
    lock = control / 'submit.lock'
    lock.mkdir()
    try:
        last = control / 'last_submission.json'
        legacy = root.parent / 'FedSA_DAGSNet_seed42/control/last_submission.json'
        for marker in (last, legacy):
            if marker.exists() and time.time() - read_json(marker)['epoch'] < 3600:
                raise ValueError('University policy: wait at least one hour between submissions')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        bundle_id = f"bundle_{spec['name']}_{stamp}_{uuid.uuid4().hex[:8]}"
        directory = root / 'runs' / bundle_id
        directory.mkdir(parents=True)
        source = directory / 'source'
        source.mkdir()
        shutil.copyfile(Path(__file__), source / 'bundle.py')
        shutil.copyfile(root / 'bundle.json', source / 'bundle.json')
        prepared = []
        for member, path, suite, module, helper, selected, all_mode in checked:
            run_id, run_dir, metadata = prepare_member(path, suite, helper, selected, all_mode, bundle_id, stamp)
            prepared.append(dict(package=member['package'], root=str(path), run_id=run_id,
                                 suite=suite.name, cpus=member['cpus'], cases=len(selected)))
        script = source / 'bundle.sbatch'
        script.write_text('\n'.join([
            '#!/bin/bash',
            f"#SBATCH --job-name=trust_restore_{spec['name']}",
            f"#SBATCH --partition={spec['partition']}",
            f"#SBATCH --gres=gpu:{spec['gres']}:1",
            '#SBATCH --ntasks=1',
            f"#SBATCH --cpus-per-task={spec['cpus']}",
            f"#SBATCH --mem={spec['mem']}",
            f"#SBATCH --time={spec['hours']}:00:00",
            '',
            'set -euo pipefail',
            ': "${DACN_PYTHON:?Set DACN_PYTHON in private.env.sh}"',
            'export PYTHONUNBUFFERED=1',
            'export PYTHONDONTWRITEBYTECODE=1',
            '"$DACN_PYTHON" -u "$1" _run --root "$2" --run-id "$3"',
            '']), encoding='utf-8', newline='\n')
        record = dict(state='PREPARED', bundle_run_id=bundle_id, plan=plan, members=prepared, chain=chain,
                      created_utc=utc(), coordinator_sha256=digest(source / 'bundle.py'),
                      slurm_script_sha256=digest(script))
        write_json(directory / 'submission.json', record)
        command = ['sbatch', '--parsable', '--account', account, '--chdir', str(root),
                   '--output', str(directory / 'slurm.out'), '--error', str(directory / 'slurm.err'),
                   str(script), str(source / 'bundle.py'), str(root), bundle_id]
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True)
        except (subprocess.CalledProcessError, OSError) as error:
            write_json(directory / 'submission.json', dict(record, state='SUBMISSION_FAILED', error=str(error),
                                                           stderr=getattr(error, 'stderr', None)))
            raise
        job_id = result.stdout.strip().split(';')[0]
        if not job_id.isdigit():
            raise ValueError(f'Unexpected sbatch response: {result.stdout}')
        for item in prepared:
            member_sub = Path(item['root']) / 'runs' / item['run_id'] / 'submission.json'
            write_json(member_sub, dict(read_json(member_sub), state='SUBMITTED', job_id=job_id))
        write_json(directory / 'submission.json', dict(record, state='SUBMITTED', job_id=job_id))
        write_json(last, dict(epoch=time.time(), run_id=bundle_id, job_id=job_id))
        print(json.dumps(dict(plan, job_id=job_id, bundle_run_id=bundle_id,
                              member_runs=[(p['package'], p['run_id']) for p in prepared]), indent=2))
    finally:
        lock.rmdir()


def execute(root, bundle_id):
    root = root.resolve()
    directory = root / 'runs' / bundle_id
    record = read_json(directory / 'submission.json')
    if not os.environ.get('SLURM_JOB_ID', '').isdigit():
        raise ValueError('The bundle must execute inside its Slurm allocation')
    if (directory / 'status.json').exists():
        raise ValueError('Bundle attempt already started; refusing to overwrite it')
    if digest(Path(__file__)) != record['coordinator_sha256']:
        raise ValueError('Bundle coordinator checksum differs from submission')
    results = []
    start = time.time()

    def status(state, active=None):
        write_json(directory / 'status.json', dict(state=state, bundle_run_id=bundle_id,
                   job_id=os.environ.get('SLURM_JOB_ID'), members=results, active=active,
                   updated_utc=utc(), elapsed_s=time.time() - start))

    status('RUNNING')
    for item in record['members']:
        path = Path(item['root'])
        run_dir = path / 'runs' / item['run_id']
        env = dict(os.environ)
        threads = str(item['cpus'])      # keep each member's original thread count
        env.update(SLURM_CPUS_PER_TASK=threads, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                   MPLCONFIGDIR=str(path / 'control/matplotlib'), XDG_CACHE_HOME=str(path / 'control/cache'),
                   PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
        (path / 'control/matplotlib').mkdir(parents=True, exist_ok=True)
        (path / 'control/cache').mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', str(run_dir / 'source' / item['suite']), '_run',
                   '--root', str(path), '--run-id', item['run_id']]
        status('RUNNING', active=item['package'])
        print(f"BUNDLE: start {item['package']} ({item['cases']} cases) run {item['run_id']}", flush=True)
        began = time.time()
        with (run_dir / 'slurm.out').open('a', encoding='utf-8') as out, \
                (run_dir / 'slurm.err').open('a', encoding='utf-8') as err:
            code = subprocess.run(command, cwd=path, env=env, stdout=out, stderr=err).returncode
        member_status = run_dir / 'status.json'
        state = read_json(member_status).get('state') if member_status.is_file() else 'NO_STATUS'
        results.append(dict(package=item['package'], run_id=item['run_id'], returncode=code,
                            state=state, elapsed_s=time.time() - began))
        print(f"BUNDLE: end {item['package']} rc={code} state={state}", flush=True)
        status('RUNNING')
    failed = [r for r in results if r['returncode'] != 0 or r['state'] != 'COMPLETE']
    final = 'COMPLETE' if not failed else 'FINISHED_WITH_FAILURES'
    status(final)
    print(f"BUNDLE DONE: {len(results) - len(failed)}/{len(results)} members complete", flush=True)
    if record.get('chain'):
        hand_off = submit_next(root)
        write_json(directory / 'status.json', dict(read_json(directory / 'status.json'), next_part=hand_off))
    if failed:
        sys.exit(1)


def submit_next(root):
    """Submit the next bundle of the chain with its own submit.sh (a normal submission)."""
    nxt = (root.parent / bundle_spec(root)['next']).resolve()
    if (root.parent / STOP_FILE).exists():
        print(f'CHAIN: {STOP_FILE} found; {nxt.name} NOT submitted', flush=True)
        return dict(state='STOPPED_BY_FILE', bundle=nxt.name)
    if any((nxt / 'runs').glob('bundle_*')):
        print(f'CHAIN: {nxt.name} already has a submission; not submitted again', flush=True)
        return dict(state='ALREADY_SUBMITTED', bundle=nxt.name)
    last = root.parent / '.fedsa_submission_control/last_submission.json'
    if last.exists():   # one-hour rule: wait inside the job only if the last submission is < 1 h old
        wait = 3600 + 60 - (time.time() - read_json(last)['epoch'])
        if wait > 0:
            print(f'CHAIN: waiting {wait:.0f}s for the one-hour submission interval', flush=True)
            time.sleep(wait)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('SLURM_', 'SBATCH_', 'SRUN_'))}
    command = ['bash', str(nxt / 'submit.sh')]
    print(f'CHAIN: submitting {nxt.name}', flush=True)
    result = subprocess.run(command, cwd=nxt, env=env, capture_output=True, text=True)
    print(result.stdout, flush=True)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr, flush=True)
        print(f'CHAIN: FAILED to submit {nxt.name}. Submit it by hand: cd {nxt} && bash submit.sh',
              file=sys.stderr, flush=True)
        return dict(state='SUBMISSION_FAILED', bundle=nxt.name, returncode=result.returncode,
                    stderr=result.stderr[-4000:])
    return dict(state='SUBMITTED', bundle=nxt.name, stdout=result.stdout[-4000:], utc=utc())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', '_run'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--run-id')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--members', nargs='+')
    parser.add_argument('--no-chain', action='store_true', help='do not submit the next part at the end')
    args = parser.parse_args()
    if args.action == 'submit':
        submit(args.root, args.dry_run, args.members, chain=not args.no_chain)
    else:
        if not args.run_id:
            parser.error('--run-id is required')
        execute(args.root, args.run_id)


if __name__ == '__main__':
    main()
