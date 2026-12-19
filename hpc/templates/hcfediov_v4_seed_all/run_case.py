"""Run one HC-FedIoV V4 homogeneous-fleet benchmark case."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from manage import digest, read_json, run_path, utc, write_json
from check_environment import check

SOURCES = ['src/hcfediov_v4_benchmark.py', 'src/hcfediov_v4.py', 'src/backbones.py', 'src/benchmark.py',
           'src/export_reports.py', 'run_case.py', 'check_environment.py', 'hcfediov_v4_settings.json',
           'PACKAGE_MANIFEST.json']


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(records, dataset, destination, model):
    import openpyxl
    exporter = load(ROOT / 'src/export_reports.py', 'canonical_case_exporter')
    clients = next(iter(records.values()))['num_clients']
    structured = {'HC-FedIoV V4': {clients: {model: records}}}
    book = openpyxl.Workbook()
    exporter.build_overall_sheet(book.active, dataset, structured)
    exporter.build_method_sheet(book.create_sheet(), 'HC-FedIoV V4', structured['HC-FedIoV V4'], dataset)
    exporter.build_confusion_matrix_sheet(book.create_sheet(), dataset, structured)
    label = 'CIC-IoV2024' if dataset == 'ciciov' else 'Trust-IoV'
    book.save(destination / f'{label}_Federated_Report.xlsx')
    book.close()
    book = openpyxl.load_workbook(destination / f'{label}_Federated_Report.xlsx', read_only=True)
    try:
        assert book.sheetnames == ['Overall', 'HC-FedIoV V4', 'Confusion Matrix']
        assert book['Overall'].max_row == 5
        assert book['HC-FedIoV V4'].max_row == 4 + len(next(iter(records.values()))['round_history'])
    finally:
        book.close()


def validate(records, config, output, settings):
    import torch
    if set(records) != {config['mode']}:
        raise ValueError('Unexpected JSON split coverage')
    record = records[config['mode']]
    for k, v in dict(dataset=config['dataset'], method='HC-FedIoV V4', model=config['model'],
                     num_clients=config['clients'], seed=config['seed']).items():
        if record.get(k) != v:
            raise ValueError('Result metadata mismatch: ' + k)
    history = record['round_history']
    if [r['round'] for r in history] != list(range(1, config['rounds'] + 1)) or record['final_metrics'] != history[-1]:
        raise ValueError('Incomplete final-round history')
    n = 6 if config['dataset'] == 'ciciov' else 4
    keys = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision', 'weighted_recall',
            'weighted_f1', 'micro_precision', 'micro_recall', 'micro_f1', 'mcc', 'loss', 'train_loss', 'elapsed_s']
    for row in history:
        if not all(math.isfinite(row[k]) for k in keys):
            raise ValueError('Nonfinite/missing metric')
        matrix = row['confusion_matrix']
        if len(matrix) != n or any(len(r) != n or any(not math.isfinite(x) or x < 0 for x in r) for r in matrix):
            raise ValueError('Invalid confusion matrix')
        if len(row['per_class']) != n or row['client_count'] != config['clients'] or len(row['costs']) != config['clients']:
            raise ValueError('Missing class labels or client records')
    directory = output / 'checkpoints' / config['model'] / f"{config['mode']}_k{config['clients']}"
    identifiers = dict(method='HC-FedIoV V4', model_name=config['model'], dataset=config['dataset'],
                       mode=config['mode'], num_clients=config['clients'], seed=config['seed'])
    for r, metrics in enumerate(history, 1):
        state = torch.load(directory / f'round_{r:02d}.pt', map_location='cpu', weights_only=True)
        if (state['round'] != r or state['eval_metrics'] != metrics
                or any(state[k] != v for k, v in identifiers.items()) or len(state['class_names']) != n):
            raise ValueError('Checkpoint/metric mismatch')
        if state['state_representation'] != 'global_model_calibrated_head_and_class_anchors':
            raise ValueError('Unexpected server checkpoint representation')
        anchors = state['anchors']
        if anchors.shape != (n, 128) or not torch.isfinite(anchors).all() or not torch.allclose(
                anchors.norm(dim=1), torch.ones(n), atol=1e-4):
            raise ValueError('Invalid class anchors')
        if not all(torch.isfinite(t).all() for t in state['global_model_state_dict'].values() if t.is_floating_point()):
            raise ValueError('Nonfinite global model')
        head = state['calibrated_head']
        if (head['weight'].shape != (n, 128) or head['bias'].shape != (n,)
                or not torch.isfinite(head['weight']).all() or not torch.isfinite(head['bias']).all()):
            raise ValueError('Invalid calibrated head')
        if 'diagnostic_anchor_head' not in metrics or metrics['aux_active']:
            raise ValueError('Unexpected HC-FedIoV V4 evaluation scopes')
        if any(not 0 < cost['prototype_windows'] <= cost['train_windows'] for cost in metrics['costs']):
            raise ValueError('The prototype pass must read a subset of the fully trained local windows')
        method_config = state['method_config']
        for key in ('seed', 'window_size', 'train_stride', 'test_stride', 'local_epochs',
                    'batch_size', 'eval_batch_size'):
            if method_config[key] != config[key]:
                raise ValueError(f'Checkpoint configuration differs: {key}')
        if (method_config['lr'], method_config['momentum']) != (config['lr'], config['momentum']):
            raise ValueError('Checkpoint optimizer differs from the case configuration')
        if any(method_config[key] != value for key, value in settings['hcfediov_v4'].items()):
            raise ValueError('Checkpoint HC-FedIoV V4 settings differ from hcfediov_v4_settings.json')
    if 'diagnostic_private_local' not in history[-1] or 'diagnostic_private_local' in history[0] and len(history) > 1:
        raise ValueError('The local-model diagnostic belongs to the final round only')
    latest = torch.load(directory / 'server_state_latest.pt', map_location='cpu', weights_only=True)
    if (latest['round'] != config['rounds'] or latest['class_names'] != state['class_names']
            or any(latest[k] != v for k, v in identifiers.items())
            or not torch.equal(latest['anchors'], state['anchors'])
            or latest['global_model_state_dict'].keys() != state['global_model_state_dict'].keys()
            or any(not torch.equal(latest['global_model_state_dict'][k], v)
                   for k, v in state['global_model_state_dict'].items())
            or any(not torch.equal(latest['calibrated_head'][k], v) for k, v in state['calibrated_head'].items())):
        raise ValueError('Latest server state does not match the final server round')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['ciciov', 'trustiov'], required=True)
    scenarios = read_json(ROOT / 'scenarios.json')
    p.add_argument('--model', choices=scenarios['wall_hours'], required=True)
    p.add_argument('--clients', type=int, choices=[10, 100], required=True)
    p.add_argument('--alpha', choices=['0.5', '0.1', '0.01'], required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--runs-root', type=Path, default=ROOT)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--smoke', action='store_true', help='Local sampled CPU test only; excluded from benchmark coverage')
    p.add_argument('--smoke-rounds', type=int, choices=[1, 2, 3], default=3)
    p.add_argument('--smoke-windows', type=int, default=4)
    a = p.parse_args()
    scenario, = (case for case in scenarios['scenarios']
                 if (case['model'], case['dataset'], case['clients'], case['alpha']) ==
                 (a.model, a.dataset, a.clients, a.alpha))
    if a.device == 'cpu' and not a.smoke:
        p.error('CPU execution requires the explicitly labeled --smoke option')
    settings = read_json(ROOT / 'hcfediov_v4_settings.json')
    directory = run_path(a.runs_root, a.run_id)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'status.json').exists():
        p.error('Attempt exists; refusing to overwrite')
    rounds = a.smoke_rounds if a.smoke else scenario['rounds']
    config = dict(method='HC-FedIoV V4', model=a.model, dataset=a.dataset, clients=a.clients,
                  mode='dirichlet_alpha_' + a.alpha, rounds=rounds, batch_size=scenario['batch_size'],
                  eval_batch_size=settings['eval_batch_size'], seed=scenario['seed'], device=a.device,
                  local_epochs=1, lr=settings['lr'], momentum=settings['momentum'],
                  window_size=16, train_stride=4 if a.dataset == 'ciciov' else 2, test_stride=1,
                  pilot=a.smoke, benchmark_eligible=not a.smoke, run_id=a.run_id)
    start = time.time()
    write_json(directory / 'status.json', dict(state='RUNNING', started_utc=utc(), **config))
    try:
        if shutil.disk_usage(directory).free < 10 * 1024 ** 3:
            raise ValueError('Less than 10 GiB free')
        subprocess.run([sys.executable, str(ROOT / 'tools/manage.py'), 'verify-package', '--root', str(ROOT)], check=True)
        environment = check(gpu=a.device == 'cuda')
        import torch
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
        write_json(directory / 'environment.json', environment)
        prefix = 'ciciov2024' if a.dataset == 'ciciov' else 'trust_iov'
        data = ROOT / 'data'
        train, test = [data / 'processed' / f'{prefix}_{split}.csv' for split in ['train', 'test']]
        partitions = data / 'federated_partitions' / a.dataset / f'k{a.clients}'
        inputs = [train, test, partitions / f"client_indices_{config['mode']}.json"]
        if not all(f.is_file() for f in inputs):
            raise FileNotFoundError('Missing scenario inputs')
        write_json(directory / 'configuration.json', dict(
            **config, hcfediov_v4=settings['hcfediov_v4'], source_sha256=digest(ROOT / 'src/hcfediov_v4.py'),
            simulator_sha256=digest(ROOT / 'src/hcfediov_v4_benchmark.py'),
            inputs={f.name: dict(bytes=f.stat().st_size, sha256=digest(f)) for f in inputs},
            evaluation_scope='global_model_with_server_calibrated_head_deployed_by_every_client; mean_client_metrics',
            prediction=('global_model_server_calibrated_head_argmax; global model on the shared anchors each round and '
                        'final_round_local_models recorded as diagnostics'),
            checkpoint_scope='server_global_model_calibrated_head_and_anchors_each_round'))
        source = directory / 'source'
        source.mkdir()
        for name in SOURCES:
            shutil.copyfile(ROOT / name, source / Path(name).name)
        if a.device == 'cuda':
            with (directory / 'nvidia-smi.txt').open('w') as log:
                subprocess.run(['nvidia-smi'], stdout=log, stderr=subprocess.STDOUT, check=True)
            torch.cuda.reset_peak_memory_stats()
        output = directory / 'results'
        arguments = ['hcfediov_v4_benchmark.py', '--dataset', a.dataset, '--model', a.model,
                     '--clients', str(a.clients), '--rounds', str(rounds), '--batch_size', str(config['batch_size']),
                     '--eval_batch_size', str(config['eval_batch_size']), '--lr', str(config['lr']),
                     '--momentum', str(config['momentum']), '--window_size', '16',
                     '--train_stride', str(config['train_stride']), '--test_stride', '1',
                     '--seed', str(config['seed']), '--modes', config['mode'], '--device', a.device,
                     '--settings', str(ROOT / 'hcfediov_v4_settings.json'),
                     '--max_windows', str(a.smoke_windows if a.smoke else 0),
                     '--train_csv', str(train), '--test_csv', str(test), '--partition_dir', str(partitions),
                     '--output_dir', str(output)]
        write_json(directory / 'command.json', dict(argv=arguments))
        import src.hcfediov_v4_benchmark as module
        old = sys.argv
        try:
            sys.argv = arguments
            module.main()
        finally:
            sys.argv = old
        records = read_json(output / f'hcfediov_v4_benchmark_results_{a.model.lower()}_k{a.clients}.json')
        validate(records, config, output, settings)
        reports = directory / 'reports'
        reports.mkdir()
        export(records, a.dataset, reports, a.model)
        if a.device == 'cuda':
            write_json(directory / 'gpu_memory.json', dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       total_bytes=torch.cuda.get_device_properties(0).total_memory))
        write_json(directory / 'status.json', dict(state='COMPLETE', completed_utc=utc(), elapsed_s=time.time() - start, **config))
    except BaseException as error:
        (directory / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        write_json(directory / 'status.json', dict(state='FAILED', error=f'{type(error).__name__}: {error}',
                   completed_utc=utc(), elapsed_s=time.time() - start, **config))
        raise


if __name__ == '__main__':
    main()
