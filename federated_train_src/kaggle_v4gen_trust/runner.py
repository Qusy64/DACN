"""Execute one Trust-IoV V4Gen case or collect completed cases."""
import argparse
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import traceback

import torch

ROOT = Path(__file__).resolve().parent
SUPPORT = ROOT / 'hcfediov_v4gen_src'
# EMBEDDED_FILES

from paired_reports import export_completed
from src.hcfediov_v4 import run_case
from tools.manage import digest, read_json, write_json


# CANONICAL_RESOLVER

DATASET = 'trustiov'
ARMS = ('control', 'generator')
SPEC = read_json(SUPPORT / 'suite.json')
BACKBONES = tuple(SPEC['backbones'])
CLASSES = ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING']


def partition_file(directory, alpha):
    mode = f'dirichlet_alpha_{alpha}'
    exact = directory / f'client_windows_{mode}.json'
    if exact.is_file():
        return exact
    matches = sorted(directory.glob(f'*client_windows_{mode}*.json'))
    if not matches:
        raise FileNotFoundError(exact)
    return matches[0]


def resolve_inputs(clients, alpha):
    train, test, partitions, _ = resolve_paths(DATASET, clients)
    inputs = dict(train=train.resolve(), test=test.resolve(),
                  partition=partition_file(partitions, alpha).resolve())
    manifest = read_json(SUPPORT / 'INPUTS.json')
    expected = dict(manifest['csv'], partition=manifest['partitions'][str(clients)][alpha])
    for name, path in inputs.items():
        if digest(path) != expected[name]:
            raise ValueError(f'Unexpected content for {name}: {path}. Attach the verified benchmark files.')
        print(f'  {name}: {path}', flush=True)
    return inputs, expected


def campaign():
    base = {key: SPEC[key] for key in ('method', 'local_epochs', 'window_size', 'eval_batch_size', 'hcfediov_v4')}
    dataset = SPEC['datasets'][DATASET]
    # As in the frozen release suite.py: Trust-IoV trains every backbone with batch 64.
    batches = dict.fromkeys(BACKBONES, 64)
    # Trust-IoV benchmark scope (CRITERIA.md): 100 StandardMLP clients, and the 100-client mixed fleet.
    families = [('homogeneous', 100, 'StandardMLP'), ('mixed', 100, None)]
    cases = {}
    for fleet, clients, model in families:
        models = ([model] * clients if model else
                  [name for name, count in SPEC['backbones'].items() for _ in range(count * (clients // 100))])
        scope = f'{fleet}_k{clients}' + (f'_{model.lower()}' if model else '')
        for alpha in SPEC['alphas']:
            for seed in SPEC['seeds']:
                for arm in ARMS:
                    case_id = f'{DATASET}_{scope}_alpha_{alpha}_seed{seed}_{arm}'
                    cases[case_id] = dict(base, id=case_id, dataset=DATASET, fleet=fleet, alpha=alpha, seed=seed,
                                          arm=arm, assignment=models, batch_sizes=batches, **dataset,
                                          augmentation=dict(SPEC['augmentation'], enabled=arm == 'generator'))
    return cases


def select_case(fleet, clients, backbone, alpha, seed, arm):
    for case in campaign().values():
        models = case['assignment']
        if (case['fleet'], len(models), models[0] if fleet == 'homogeneous' else None, case['alpha'],
                case['seed'], case['arm']) == (fleet, clients, backbone, alpha, seed, arm):
            return case
    raise ValueError(f'Unsupported experiment cell: {(fleet, clients, backbone, alpha, seed, arm)}')


def code_identity():
    paths = (Path(__file__), ROOT / 'export_reports.py', *(SUPPORT / name for name in (
        'paired_reports.py', 'suite.json', 'INPUTS.json', 'CRITERIA.md',
        'src/backbones.py', 'src/benchmark.py', 'src/hcfediov_v4.py', 'src/report_style.py',
        'src/window_generator.py', 'tools/manage.py')))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}


def read_bundle(directory, case, identity=None):
    status = read_json(directory / 'status.json')
    if (status['state'] not in ('COMPLETE', 'PAUSED') or status['case_id'] != case['id']
            or read_json(directory / 'configuration.json') != case):
        raise ValueError(f'Case is not a committed segment of {case["id"]}: {directory}')
    recorded = read_json(directory / 'run_identity.json')
    if identity is not None and recorded != identity:
        raise ValueError(f'Source, inputs or execution settings changed: {directory}')
    number = status['completed_round']
    checkpoints = directory / 'checkpoints'
    if not 1 <= number <= recorded['rounds'] or ((number == recorded['rounds']) != (status['state'] == 'COMPLETE')):
        raise ValueError(f'Invalid completed round: {directory}')
    missing = [r for r in range(1, number + 1) if not (checkpoints / f'round_{r:02d}.pt').is_file()]
    if missing or not (checkpoints / 'server_state_latest.pt').is_file():
        raise ValueError(f'Missing round checkpoints: {directory} ({missing})')
    if status['state'] == 'PAUSED' and not (checkpoints / 'client_residuals_latest.pt').is_file():
        raise ValueError(f'Missing error-feedback checkpoint: {directory}')
    return status, recorded


def checked_result(directory, case, number, pilot):
    result = read_json(directory / 'results.json')
    history = result['round_history']
    if (result['config'] != case or result['pilot'] != pilot or result['class_names'] != CLASSES
            or [record['round'] for record in history] != list(range(1, number + 1))):
        raise ValueError(f'Result does not match configuration and trajectory: {directory}')
    final = torch.load(directory / 'checkpoints' / f'round_{number:02d}.pt', weights_only=True, map_location='cpu')
    if (final['round'] != number or final['seed'] != case['seed'] or final['class_names'] != CLASSES
            or not final['server_states'] or final['eval_metrics'] != history[-1]['fleet']):
        raise ValueError(f'Final checkpoint and results disagree: {directory}')
    return result


def import_segment(source, directory, case, identity):
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary) / 'segment'
        staging.mkdir()
        shutil.copytree(source / 'checkpoints', staging / 'checkpoints')
        for name in ('configuration.json', 'run_identity.json', 'status.json', 'case.log'):
            shutil.copyfile(source / name, staging / name)
        staging.replace(directory)


class CaseLog:
    def __init__(self, stream):
        self.stream = stream
        self.console = sys.stdout

    def write(self, message):
        self.console.write(message)
        return self.stream.write(message)

    def flush(self):
        self.console.flush()
        self.stream.flush()


def execute(args, case):
    inputs, expected = resolve_inputs(len(case['assignment']), case['alpha'])
    if args.pilot and (args.device != 'cpu' or args.pilot < 2 or not 1 <= args.pilot_rounds <= case['rounds']):
        raise ValueError('Use a CPU pilot with at least two windows and a valid round count')
    if not args.pilot and args.device != 'cuda':
        raise ValueError('A formal notebook case requires CUDA')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Select a Kaggle GPU accelerator before running a formal case')
    rounds = args.pilot_rounds if args.pilot else case['rounds']
    target = args.stop_after if args.stop_after is not None else rounds
    if not 1 <= target <= rounds:
        raise ValueError(f'Segment must end at a round between 1 and {rounds}')
    directory = args.output / ('pilots' if args.pilot else 'runs') / case['id']
    identity = dict(source=code_identity(), inputs=expected, pilot=args.pilot, rounds=rounds,
                    device=args.device, threads=args.threads,
                    versions={name: version(name) for name in ('torch', 'numpy', 'pandas', 'scikit-learn')})
    directory.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume_from:
        previous, _ = read_bundle(args.resume_from, case, identity)
        start = previous['completed_round']
        if previous['state'] != 'PAUSED' or start >= target:
            raise ValueError('Requested end round must advance the resumed case')
        import_segment(args.resume_from, directory, case, identity)
    else:
        directory.mkdir(exist_ok=False)
    torch.set_num_threads(args.threads)
    write_json(directory / 'configuration.json', case)
    write_json(directory / 'run_identity.json', identity)
    status = dict(case_id=case['id'], state='RUNNING', completed_round=start, final_round=rounds,
                  pilot=args.pilot, resumed_from=str(args.resume_from) if args.resume_from else None,
                  gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None)
    write_json(directory / 'status.json', status)
    with (directory / 'case.log').open('a', encoding='utf-8', buffering=1) as stream:
        with redirect_stdout(CaseLog(stream)):
            print('=' * 80)
            print(f'  {case["id"]} | {args.device} | {start + 1}-{target}/{rounds}', flush=True)
            try:
                run_case(ROOT, directory, case, args.device, args.pilot, rounds, inputs, target)
                if target == rounds:
                    result = checked_result(directory, case, rounds, args.pilot)
                    export_completed(directory / 'reports', [result], SPEC['seeds'], case['arm'], case['fleet'])
            except Exception:
                traceback.print_exc(file=stream)
                write_json(directory / 'status.json', dict(status, state='FAILED'))
                raise
    state = 'COMPLETE' if target == rounds else 'PAUSED'
    write_json(directory / 'status.json', dict(status, state=state, completed_round=target))
    print(f'{state}: {directory} (round {target}/{rounds})', flush=True)


def collect(source, output):
    plan, results = campaign(), {}
    source_identity = code_identity()
    manifest = read_json(SUPPORT / 'INPUTS.json')
    for path in sorted(source.rglob('status.json')):
        status = read_json(path)
        if not status.get('case_id', '').startswith('trustiov_') or status.get('state') != 'COMPLETE' or status['pilot']:
            continue
        case = plan[status['case_id']]
        _, identity = read_bundle(path.parent, case)
        rounds = case['rounds']
        inputs = dict(manifest['csv'], partition=manifest['partitions'][str(len(case['assignment']))][case['alpha']])
        if (identity['source'] != source_identity or identity['inputs'] != inputs or identity['pilot']
                or identity['device'] != 'cuda' or identity['rounds'] != rounds):
            raise ValueError(f'This is not a matching final benchmark case: {path.parent}')
        if case['id'] in results:
            raise ValueError(f'Duplicate completed case: {case["id"]}. Select a single result before collecting.')
        results[case['id']] = checked_result(path.parent, case, rounds, 0)
    if not results:
        raise ValueError('No completed formal cases found')
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    for result in results.values():
        case = result['config']
        scope = f'{case["fleet"]}_k{len(case["assignment"])}'
        if case['fleet'] == 'homogeneous':
            scope += f'_{case["assignment"][0].lower()}'
        groups.setdefault(scope, []).append(result)
    for scope, records in groups.items():
        for arm in ARMS:
            export_completed(output / scope, records, SPEC['seeds'], arm, records[0]['config']['fleet'])
    write_json(output / 'coverage.json', dict(completed=sorted(results), missing=sorted(set(plan) - results.keys())))
    print(f'Exported {len(results)}/{len(plan)} completed cases to {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'plan', 'collect'))
    parser.add_argument('--fleet', choices=('homogeneous', 'mixed'), default='homogeneous')
    parser.add_argument('--clients', type=int, default=100)
    parser.add_argument('--backbone', choices=BACKBONES)
    parser.add_argument('--alpha', choices=SPEC['alphas'], default='0.01')
    parser.add_argument('--seed', type=int, choices=SPEC['seeds'], default=42)
    parser.add_argument('--arm', choices=ARMS, default='generator')
    parser.add_argument('--output', type=Path, default=ROOT / 'hcfediov_v4gen_trustiov')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--threads', type=int, choices=(1, 2, 3, 4, 8), default=4)
    parser.add_argument('--pilot', type=int, default=0)
    parser.add_argument('--pilot-rounds', type=int, default=2)
    args = parser.parse_args()
    if args.action == 'plan':
        print('\n'.join(campaign()))
    elif args.action == 'collect':
        if args.source is None:
            parser.error('collect requires --source')
        collect(args.source, args.output)
    else:
        case = select_case(args.fleet, args.clients, args.backbone, args.alpha, args.seed, args.arm)
        if args.action == 'audit':
            print(f'Case: {case["id"]}')
            resolve_inputs(args.clients, args.alpha)
        else:
            execute(args, case)


if __name__ == '__main__':
    main()
