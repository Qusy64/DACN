"""Run exactly one FedSA/DAGSNet/seed42 scenario with isolated artifacts."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'tools'))
from manage import digest, read_json, run_path, utc, write_json


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def export(records, dataset, directory):
    """Reuse canonical sheet builders; discovery is restricted to this run."""
    import openpyxl
    exporter = load(ROOT / 'src/export_reports.py', 'canonical_fedsa_exporter')
    structured = {'FedSA': {next(iter(records.values()))['num_clients']: {'DAGSNet': records}}}
    book = openpyxl.Workbook()
    exporter.build_overall_sheet(book.active, dataset, structured)
    exporter.build_method_sheet(book.create_sheet(), 'FedSA', structured['FedSA'], dataset)
    exporter.build_confusion_matrix_sheet(book.create_sheet(), dataset, structured)
    label = 'CIC-IoV2024' if dataset == 'ciciov' else 'Trust-IoV'
    path = directory / f'{label}_Federated_Report.xlsx'
    book.save(path)
    reopened = openpyxl.load_workbook(path, read_only=True)
    assert reopened.sheetnames == ['Overall', 'FedSA', 'Confusion Matrix']
    assert reopened['Overall'].max_row == 4 + len(records)
    assert reopened['FedSA'].max_row == 4 + sum(len(r['round_history']) for r in records.values())
    assert reopened['Overall'].cell(5, 2).value == 'DAGSNet'
    reopened.close()
    return path


def validate_results(records, expected, directory):
    import math
    import torch
    if set(records) != {expected['mode']}:
        raise ValueError('Unexpected result split coverage')
    record = records[expected['mode']]
    run = record.get('classifier_run', {})
    for key, value in {'dataset': expected['dataset'], 'model': 'DAGSNet', 'clients': expected['clients'],
                       'seed': 42, 'rounds': expected['rounds'], 'batch_size': 64}.items():
        if run.get(key) != value:
            raise ValueError(f'Result setting mismatch: {key}')
    history = record['round_history']
    if [r['round'] for r in history] != list(range(1, expected['rounds'] + 1)) or history[-1] != record['final_metrics']:
        raise ValueError('Incomplete final-round result')
    required = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision',
                'weighted_recall', 'weighted_f1', 'micro_precision', 'micro_recall', 'micro_f1',
                'mcc', 'loss', 'train_loss', 'elapsed_s']
    size = 6 if expected['dataset'] == 'ciciov' else 4
    for metrics in history:
        if not all(math.isfinite(metrics[k]) for k in required):
            raise ValueError('Missing or nonfinite metric')
        cm = metrics['confusion_matrix']
        if len(cm) != size or any(len(row) != size or any(not math.isfinite(x) or x < 0 for x in row) for row in cm):
            raise ValueError('Invalid confusion matrix')
        if len(metrics['per_class']) != size:
            raise ValueError('Missing matrix class labels')
    ckpt_dir = directory / 'checkpoints/DAGSNet' / f'{expected["mode"]}_k{expected["clients"]}'
    for r in range(1, expected['rounds'] + 1):
        state = torch.load(ckpt_dir / f'round_{r:02d}.pt', map_location='cpu', weights_only=False)
        if state['round'] != r or state['eval_metrics'] != history[r - 1] or state['method_config']['seed'] != 42:
            raise ValueError('Checkpoint/final-history mismatch')
        if not state['model_state_dict'] or not all(torch.isfinite(t).all() for t in state['model_state_dict'].values()):
            raise ValueError('Invalid representative model state')
    fleet = torch.load(ckpt_dir / 'final_dagsnet_int8.pt', map_location='cpu', weights_only=False)
    if fleet['round'] != expected['rounds'] or len(fleet['client_models']) != expected['clients'] or fleet['eval_metrics'] != history[-1]:
        raise ValueError('Incomplete final fleet bundle')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['ciciov', 'trustiov'], required=True)
    parser.add_argument('--clients', type=int, choices=[10, 100], required=True)
    parser.add_argument('--alpha', choices=['0.5', '0.1', '0.01'], required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--pilot', action='store_true', help='One round, explicitly excluded from final benchmark coverage')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--runs-root', type=Path, default=ROOT, help='Local fixture testing only; contains runs/ subdirectory')
    args = parser.parse_args()
    if args.device == 'cpu' and not args.pilot:
        parser.error('CPU execution is limited to labeled one-round local pilots')
    job = run_path(args.runs_root, args.run_id)
    job.mkdir(parents=True, exist_ok=True)
    if (job / 'status.json').exists():
        parser.error('Attempt already exists; select a new run ID instead of overwriting')
    rounds = 1 if args.pilot else (10 if args.dataset == 'ciciov' else 30)
    mode = f'dirichlet_alpha_{args.alpha}'
    config = dict(dataset=args.dataset, clients=args.clients, mode=mode, seed=42, model='DAGSNet', method='FedSA',
                  rounds=rounds, batch_size=64, device=args.device, pilot=args.pilot,
                  benchmark_eligible=not args.pilot, run_id=args.run_id)
    write_json(job / 'status.json', dict(state='RUNNING', started_utc=utc(), **config))
    start = time.time()
    try:
        if shutil.disk_usage(job).free < 10 * 1024 ** 3:
            raise ValueError('Less than 10 GiB free; refusing to start training')
        subprocess.run([sys.executable, str(ROOT / 'tools/manage.py'), 'verify-package', '--root', str(ROOT)], check=True)
        import torch
        import importlib.metadata
        expected_versions = read_json(ROOT / 'provenance/environment_versions.json')['packages']
        actual = {name: importlib.metadata.version(name) for name in expected_versions}
        for name, version in actual.items():
            if version.split('+')[0] != expected_versions[name].split('+')[0]:
                raise ValueError(f'Environment mismatch for {name}: expected {expected_versions[name]}, got {version}')
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA unavailable; CPU fallback is disabled')
        if 'SLURM_CPUS_PER_TASK' in os.environ:
            threads = int(os.environ['SLURM_CPUS_PER_TASK'])
            torch.set_num_threads(threads)
        gpu = torch.cuda.get_device_name(0) if args.device == 'cuda' else None
        environment = dict(python=sys.version, platform=platform.platform(), packages=actual, cuda=torch.version.cuda,
                           gpu=gpu, slurm_job_id=os.environ.get('SLURM_JOB_ID'), recorded_utc=utc())
        write_json(job / 'environment.json', environment)
        for name, src in [('simulator.py', ROOT / 'src/fedsa.py'), ('export_reports.py', ROOT / 'src/export_reports.py'),
                          ('run_case.py', Path(__file__)), ('run.sbatch', ROOT / 'jobs/run.sbatch')]:
            target = job / 'source' / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, target)
        raw = args.data_root.resolve()
        prefix = 'ciciov2024' if args.dataset == 'ciciov' else 'trust_iov'
        train, test = [raw / 'processed' / f'{prefix}_{kind}.csv' for kind in ['train', 'test']]
        partitions = raw / 'federated_partitions' / args.dataset / f'k{args.clients}'
        partition_file = partitions / f'client_indices_{mode}.json'
        if not train.is_file() or not test.is_file() or not partition_file.is_file():
            raise FileNotFoundError('Missing scenario data')
        if args.device == 'cuda':
            with (job / 'nvidia-smi.txt').open('w') as stream:
                subprocess.run(['nvidia-smi'], stdout=stream, stderr=subprocess.STDOUT, check=True)
            torch.cuda.reset_peak_memory_stats()
        write_json(job / 'configuration.json', {**config, 'source_sha256': digest(ROOT / 'src/fedsa.py'),
                   'inputs': {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in [train, test, partition_file]},
                   'note': 'FedSA metrics derive from the mean client confusion matrix; ordinary checkpoints represent client 0, not training resume.'})
        # Importing the generated module preserves every native training definition.
        simulator = load(ROOT / 'src/fedsa.py', 'portable_fedsa')
        output = job / 'results'
        sys.argv = ['fedsa.py', '--dataset', args.dataset, '--model', 'DAGSNet', '--clients', str(args.clients),
                    '--rounds', str(rounds), '--batch_size', '64', '--lr', '0.001', '--local_epochs', '1',
                    '--lambda_1', '0.1', '--lambda_2', '0.01', '--lambda_3', '1.0', '--alpha_ema', '0.9',
                    '--window_size', '16', '--test_stride', '1', '--seed', '42', '--modes', mode, '--device', args.device,
                    '--train_csv', str(train), '--test_csv', str(test), '--partition_dir', str(partitions), '--output_dir', str(output)]
        write_json(job / 'command.json', dict(argv=sys.argv))
        simulator.main()
        result_path = output / 'dagsnet_compact_v2' / f'fedsa_benchmark_results_dagsnet_k{args.clients}.json'
        records = read_json(result_path)
        validate_results(records, config, result_path.parent)
        reports = job / 'reports'
        reports.mkdir()
        export(records, args.dataset, reports)
        if args.device == 'cuda':
            write_json(job / 'gpu_memory.json', dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(), total_bytes=torch.cuda.get_device_properties(0).total_memory))
        write_json(job / 'status.json', dict(state='COMPLETE', completed_utc=utc(), elapsed_s=time.time() - start, **config))
    except BaseException as error:
        (job / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        write_json(job / 'status.json', dict(state='FAILED', completed_utc=utc(), elapsed_s=time.time() - start,
                   error=f'{type(error).__name__}: {error}', **config))
        raise


if __name__ == '__main__':
    main()
