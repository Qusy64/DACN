"""Prepare, submit, or execute the 18-case mixed-fleet HC-FedIoV V4 benchmark."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from tools.manage import digest, read_json, run_path, utc, write_json


ROOT = Path(__file__).resolve().parent
PARTITION = 'small'


def campaign(root):
    spec = read_json(root / 'suite.json')
    assignment = [name for name, count in spec['backbones'].items() for _ in range(count)]
    method = spec['hcfediov_v4']
    if (spec['method'] != 'HC-FedIoV V4' or len(assignment) != 100 or spec['local_epochs'] != 1
            or method['local_epochs'] != 1 or method['aux_min_groups'] < 2 or 'deploy_ema' in method
            or method['compression']['mode'] not in ('none', 'int8', 'int8_topk')
            or not 0 < method['compression']['topk_fraction'] <= 1
            or not 0 < method['prototype_pass']['fraction'] <= 1 or method['prototype_pass']['min_per_class'] < 1
            or method['calibration']['samples_per_class'] < 1 or method['calibration']['steps'] < 1
            or not method['calibration']['lr'] > 0):
        raise ValueError('Invalid mixed-fleet training settings')
    base = {key: spec[key] for key in ('method', 'local_epochs', 'window_size', 'eval_batch_size',
                                      'hcfediov_v4')}
    batch_sizes = {name: spec['dagsnet_batch_size' if name == 'DAGSNet' else 'batch_size']
                   for name in spec['backbones']}
    cases = [dict(base, id=f'{dataset}_k100_alpha_{alpha}_seed{seed}', dataset=dataset, alpha=alpha, seed=seed,
                  assignment=assignment, batch_sizes=batch_sizes, **settings)
             for seed in spec['seeds'] for dataset, settings in spec['datasets'].items() for alpha in spec['alphas']]
    if len(cases) != 18 or len({case['id'] for case in cases}) != 18:
        raise ValueError('Expected 18 unique dataset/alpha/seed cases')
    return spec, cases


def submit(root, resume, hours, dry_run):
    spec, cases = campaign(root)
    account = os.environ.get('DACN_SLURM_ACCOUNT', '')
    python = Path(os.environ.get('DACN_PYTHON', ''))
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', account) or not python.is_file():
        raise ValueError('Configure the assigned account and existing DACN_PYTHON in private.env.sh')
    subprocess.run([str(python), str(root / 'tools/manage.py'), 'verify-package', '--root', str(root)], check=True)
    subprocess.run([str(python), str(root / 'check_environment.py')], check=True)
    plan = {'method': spec['method'], 'cases': len(cases), 'seeds': spec['seeds'], 'partition': PARTITION,
            'gpu': '1g.18gb', 'cpus': 4, 'ram': '16G', 'wall_hours': hours, 'resume': resume}
    if dry_run:
        print(json.dumps(plan, indent=2))
        return
    control = root.parent / '.fedsa_submission_control'
    control.mkdir(exist_ok=True)
    lock = control / 'submit.lock'
    lock.mkdir()
    try:
        last = control / 'last_submission.json'
        legacy = root.parent / 'FedSA_DAGSNet_seed42/control/last_submission.json'
        for path in (last, legacy):
            if path.exists() and time.time() - read_json(path)['epoch'] < 3600:
                raise ValueError('Wait one hour after the previous submission')
        pending = subprocess.check_output(['squeue', '-h', '-u', os.environ['USER'], '-n', 'hcfv4_mix3'], text=True)
        if pending.strip():
            raise ValueError('An HC-FedIoV V4 mixed-fleet job is already queued or running')
        if resume is None and any(path.is_file() and read_json(path).get('state') == 'SUBMITTED'
                                  and not (path.parent / 'status.json').is_file()
                                  for path in (root / 'runs').glob('suite_mixed_*/submission.json')):
            raise ValueError('An earlier HC-FedIoV V4 submission has no suite status; inspect its job ID first')
        if resume:
            directory = run_path(root, resume)
            metadata = read_json(directory / 'submission.json')
            if not metadata.get('suite') or metadata.get('method') != 'HC-FedIoV V4':
                raise ValueError('Run ID does not identify an HC-FedIoV V4 submission')
            if metadata.get('manifest_sha256') != digest(root / 'PACKAGE_MANIFEST.json'):
                raise ValueError('Cannot resume with a different package')
            status = directory / 'status.json'
            if status.is_file() and read_json(status).get('state') == 'COMPLETE':
                raise ValueError('This suite is already complete')
        else:
            timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            directory = run_path(root, f'suite_mixed_{timestamp}_{uuid4().hex[:8]}')
            directory.mkdir(parents=True)
            source = directory / 'source'
            source.mkdir()
            shutil.copytree(root / 'src', source / 'src', ignore=shutil.ignore_patterns('__pycache__'))
            for name in ('suite.py', 'suite.json', 'PACKAGE_MANIFEST.json', 'jobs/run.sbatch'):
                shutil.copyfile(root / name, source / Path(name).name)
            metadata = {'suite': True, 'method': 'HC-FedIoV V4', 'run_id': directory.name, 'submissions': [],
                        'manifest_sha256': digest(root / 'PACKAGE_MANIFEST.json')}
        metadata.update(state='PREPARED', plan=plan)
        write_json(directory / 'submission.json', metadata)
        command = ['sbatch', '--parsable', '--account', account, '--chdir', str(root),
                   '--time', f'{hours}:00:00', '--open-mode', 'append',
                   '--output', str(directory / 'slurm.out'), '--error', str(directory / 'slurm.err'),
                   str(directory / 'source/run.sbatch'), directory.name]
        try:
            output = subprocess.check_output(command, text=True).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            write_json(directory / 'submission.json', dict(metadata, state='SUBMISSION_FAILED', error=str(error)))
            raise
        job_id = output.split(';')[0]
        if not job_id.isdigit():
            raise ValueError(f'Unexpected sbatch output: {output}')
        write_json(last, {'epoch': time.time(), 'run_id': directory.name, 'job_id': job_id})
        metadata['submissions'].append({'job_id': job_id, 'time_utc': utc(), 'wall_hours': hours})
        metadata.update(state='SUBMITTED', job_id=job_id)
        write_json(directory / 'submission.json', metadata)
        print(json.dumps(dict(plan, job_id=job_id, run_id=directory.name, output_directory=str(directory))))
    finally:
        lock.rmdir()


def execute(root, directory, pilot, rounds, threads):
    from src.export_reports import export_reports

    spec, cases = campaign(root)
    device = 'cpu' if pilot else 'cuda'
    directory.mkdir(parents=True, exist_ok=True)
    submission = directory / 'submission.json'
    if not pilot and (not submission.is_file() or not os.environ.get('SLURM_JOB_ID', '').isdigit()):
        raise ValueError('The full benchmark requires an intended Slurm allocation')
    if not pilot and read_json(submission)['manifest_sha256'] != digest(root / 'PACKAGE_MANIFEST.json'):
        raise ValueError('Slurm run requires its verified package')
    identity = {'pilot_windows_per_client': pilot, 'pilot_rounds': rounds if pilot else 0,
                'manifest_sha256': digest(root / 'PACKAGE_MANIFEST.json')}
    config_path = directory / 'suite_configuration.json'
    if config_path.exists() and read_json(config_path) != identity:
        raise ValueError('This output directory belongs to a different suite configuration')
    write_json(config_path, identity)
    completed = []
    status = {'state': 'RUNNING', 'method': 'HC-FedIoV V4', 'seeds': spec['seeds'], 'total': len(cases)}
    for case in cases:
        case_dir = directory / 'runs' / case['id']
        case_dir.mkdir(parents=True, exist_ok=True)
        write_json(case_dir / 'configuration.json', case)
        write_json(directory / 'status.json', dict(status, completed=len(completed), active_case=case['id']))
        expected_rounds = rounds if pilot else case['rounds']
        result_path = case_dir / 'results.json'
        if not result_path.is_file():
            command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'case',
                       '--root', str(root), '--output', str(case_dir), '--threads', str(threads),
                       '--pilot-windows', str(pilot), '--pilot-rounds', str(rounds), '--device', device]
            try:
                with (case_dir / 'case.log').open('a', encoding='utf-8') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError as error:
                write_json(directory / 'status.json', dict(status, state='FAILED', completed=len(completed),
                           active_case=case['id'], error=str(error)))
                raise RuntimeError(f'{case["id"]} failed. See {case_dir / "case.log"}') from error
        result = read_json(result_path)
        if result['config'] != case or result['pilot'] != pilot or len(result['round_history']) != expected_rounds:
            raise ValueError(f'Invalid case results: {case["id"]}')
        if not (case_dir / 'checkpoints/server_state_latest.pt').is_file() or any(
                not (case_dir / f'checkpoints/round_{r:02d}.pt').is_file() for r in range(1, expected_rounds + 1)):
            raise ValueError(f'Missing checkpoints: {case["id"]}')
        completed.append(result)
        export_reports(directory / 'reports', completed, spec['seeds'])
        write_json(directory / 'coverage.json', {'completed': [item['config']['id'] for item in completed],
                                                  'expected': [item['id'] for item in cases]})
        print(f'[{len(completed)}/{len(cases)}] {case["id"]} complete', flush=True)
    write_json(directory / 'status.json', dict(status, state='COMPLETE', completed=len(completed), active_case=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'local', 'submit', 'run', 'case'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume')
    parser.add_argument('--hours', type=int, choices=range(1, 73), default=48, metavar='1..72')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--pilot-windows', type=int, default=4)
    parser.add_argument('--pilot-rounds', type=int, default=2)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'plan':
        _, cases = campaign(root)
        print('\n'.join(case['id'] for case in cases))
    elif args.action == 'submit':
        submit(root, args.resume, args.hours, args.dry_run)
    elif args.action in ('local', 'run'):
        if args.output is None or (args.action == 'local' and args.pilot_windows < 2):
            parser.error('Use --output and at least two pilot windows per client')
        execute(root, args.output.resolve(), args.pilot_windows if args.action == 'local' else 0,
                args.pilot_rounds, args.threads)
    else:
        import torch
        from src.hcfediov_v4 import run_case

        config = read_json(args.output / 'configuration.json')
        if not args.pilot_windows and (args.device != 'cuda' or not os.environ.get('SLURM_JOB_ID', '').isdigit()):
            parser.error('Full cases run only on CUDA in the intended Slurm allocation')
        torch.set_num_threads(args.threads)
        rounds = args.pilot_rounds if args.pilot_windows else config['rounds']
        run_case(root, args.output, config, args.device, args.pilot_windows, rounds)


if __name__ == '__main__':
    main()
