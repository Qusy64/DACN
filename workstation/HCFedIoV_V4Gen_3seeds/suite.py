"""Prepare, submit, or execute the paired HC-FedIoV V4 window-generator benchmark."""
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
PARTITION = 'normal'
EXPERIMENT = 'HC-FedIoV V4 window generator'
FLEETS = ('homogeneous', 'mixed')


def campaign(root, dataset_filter=None, fleet_filter=None):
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
    cases = []
    for dataset, settings in spec['datasets'].items():
        if dataset_filter and dataset_filter != dataset:
            continue
        for fleet in FLEETS:
            if fleet_filter and fleet_filter != fleet:
                continue
            models = assignment if fleet == 'mixed' else ['StandardMLP'] * 100
            batches = batch_sizes if dataset == 'ciciov' else dict.fromkeys(batch_sizes, 64)
            for seed in spec['seeds']:
                for alpha in spec['alphas']:
                    for arm in ('control', 'generator'):
                        case_id = f'{dataset}_{fleet}_{arm}_k100_alpha_{alpha}_seed{seed}'
                        cases.append(dict(base, id=case_id, dataset=dataset, alpha=alpha, seed=seed, fleet=fleet,
                                          arm=arm, assignment=models, batch_sizes=batches, **settings,
                                          augmentation=dict(spec['augmentation'], enabled=arm == 'generator')))
    expected = 18 * (1 if dataset_filter else 2) * (1 if fleet_filter else 2)
    if len(cases) != expected or len({case['id'] for case in cases}) != expected:
        raise ValueError(f'Expected {expected} unique paired benchmark cases')
    return spec, cases


def submit(root, resume, dry_run, dataset, fleet):
    spec, cases = campaign(root, dataset, fleet)
    hours = 72
    job_name = f"hcfg_{dataset}_{fleet[:3]}"
    account = os.environ.get('DACN_SLURM_ACCOUNT', '')
    python = Path(os.environ.get('DACN_PYTHON', ''))
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', account) or not python.is_file():
        raise ValueError('Configure the assigned account and existing DACN_PYTHON in private.env.sh')
    subprocess.run([str(python), str(root / 'tools/manage.py'), 'verify-package', '--root', str(root)], check=True)
    subprocess.run([str(python), str(root / 'check_environment.py')], check=True)
    plan = {'method': EXPERIMENT, 'dataset': dataset, 'fleet': fleet, 'cases': len(cases),
            'seeds': spec['seeds'], 'partition': PARTITION, 'gpu': '2g.35gb', 'cpus': 8,
            'ram': '32G', 'wall_hours': hours, 'resume': resume}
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
        pending = subprocess.check_output(['squeue', '-h', '-u', os.environ['USER'], '-n', job_name], text=True)
        if pending.strip():
            raise ValueError('This generator benchmark job is already queued or running')
        if resume is None and any(path.is_file() and read_json(path).get('state') == 'SUBMITTED'
                                  and read_json(path).get('plan', {}).get('dataset') == dataset
                                  and read_json(path).get('plan', {}).get('fleet') == fleet
                                  and not (path.parent / 'status.json').is_file()
                                  for path in (root / 'runs').glob('suite_mixed_*/submission.json')):
            raise ValueError('An earlier HC-FedIoV V4 submission has no suite status; inspect its job ID first')
        if resume:
            directory = run_path(root, resume)
            metadata = read_json(directory / 'submission.json')
            if (not metadata.get('suite') or metadata.get('method') != EXPERIMENT
                    or metadata['plan']['dataset'] != dataset or metadata['plan']['fleet'] != fleet):
                raise ValueError('Resume requires the original dataset and fleet')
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
            for name in ('suite.py', 'suite.json', 'paired_reports.py', 'CRITERIA.md', 'PACKAGE_MANIFEST.json', 'jobs/run.sbatch'):
                shutil.copyfile(root / name, source / Path(name).name)
            metadata = {'suite': True, 'method': EXPERIMENT, 'run_id': directory.name, 'submissions': [],
                        'manifest_sha256': digest(root / 'PACKAGE_MANIFEST.json')}
        metadata.update(state='PREPARED', plan=plan)
        write_json(directory / 'submission.json', metadata)
        command = ['sbatch', '--parsable', '--job-name', job_name, '--account', account, '--chdir', str(root),
                   '--time', f'{hours}:00:00', '--open-mode', 'append',
                   '--output', str(directory / 'slurm.out'), '--error', str(directory / 'slurm.err'),
                   str(directory / 'source/run.sbatch'), directory.name, dataset, fleet]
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


def execute(root, directory, pilot, rounds, threads, dataset, fleet, pilot_alpha):
    from paired_reports import export_completed

    spec, cases = campaign(root, dataset, fleet)
    if pilot:
        cases = [case for case in cases if case['seed'] == spec['seeds'][0] and case['alpha'] == pilot_alpha]
    else:
        plan = read_json(directory / 'submission.json')['plan']
        if (plan['dataset'], plan['fleet']) != (dataset, fleet):
            raise ValueError('Slurm run does not match the submitted dataset and fleet')
    device = 'cpu' if pilot else 'cuda'
    directory.mkdir(parents=True, exist_ok=True)
    submission = directory / 'submission.json'
    if not pilot and (not submission.is_file() or not os.environ.get('SLURM_JOB_ID', '').isdigit()):
        raise ValueError('The full benchmark requires an intended Slurm allocation')
    if not pilot and read_json(submission)['manifest_sha256'] != digest(root / 'PACKAGE_MANIFEST.json'):
        raise ValueError('Slurm run requires its verified package')
    identity = {'pilot_windows_per_client': pilot, 'pilot_rounds': rounds if pilot else 0,
                'dataset': dataset, 'fleet': fleet, 'pilot_alpha': pilot_alpha if pilot else None,
                'manifest_sha256': digest(root / 'PACKAGE_MANIFEST.json')}
    config_path = directory / 'suite_configuration.json'
    if config_path.exists() and read_json(config_path) != identity:
        raise ValueError('This output directory belongs to a different suite configuration')
    write_json(config_path, identity)
    completed = []
    status = {'state': 'RUNNING', 'method': EXPERIMENT, 'dataset': dataset, 'fleet': fleet,
              'seeds': spec['seeds'][:1] if pilot else spec['seeds'], 'total': len(cases)}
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
        export_completed(directory / 'reports', completed, spec['seeds'], case['arm'], case['fleet'])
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
    parser.add_argument('--dataset', choices=('ciciov', 'trustiov'))
    parser.add_argument('--fleet', choices=FLEETS)
    parser.add_argument('--pilot-alpha', choices=('0.01', '0.1', '0.5'), default='0.01')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--pilot-windows', type=int, default=4)
    parser.add_argument('--pilot-rounds', type=int, default=2)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action in ('submit', 'run', 'local') and not (args.dataset and args.fleet):
        parser.error('Specify both --dataset and --fleet')
    if args.action == 'plan':
        _, cases = campaign(root, args.dataset, args.fleet)
        print('\n'.join(case['id'] for case in cases))
    elif args.action == 'submit':
        submit(root, args.resume, args.dry_run, args.dataset, args.fleet)
    elif args.action in ('local', 'run'):
        if args.output is None or (args.action == 'local' and args.pilot_windows < 2):
            parser.error('Use --output and at least two pilot windows per client')
        execute(root, args.output.resolve(), args.pilot_windows if args.action == 'local' else 0,
                args.pilot_rounds, args.threads, args.dataset, args.fleet, args.pilot_alpha)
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
