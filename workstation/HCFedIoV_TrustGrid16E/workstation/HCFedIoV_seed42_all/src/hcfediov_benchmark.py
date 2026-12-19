"""Homogeneous-fleet HC-FedIoV V1 benchmark simulator (one backbone, K clients, one split).

The method logic is imported unchanged from `src/hcfediov.py`, the module validated
in the HC-FedIoV mixed-fleet package. This file only builds a fleet that shares one
backbone type, runs the rounds, evaluates every private client on the common held-out
set, and writes the canonical seed-suite JSON and checkpoints read by `run_case.py`
and `src/export_reports.py`.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .backbones import build_model
from .benchmark import SlidingWindowDataset, metrics_from_confusion_matrix, preprocess_trust_iov_df
from .hcfediov import (LEVELS, aggregate_prototypes, download_bytes, initial_state, memory_tensors,
                       refresh_memory, train_client, upload_bytes, window_labels)

MODELS = ['StandardMLP', 'Standard1DCNN', 'StandardGRU', 'LightweightBERT', 'EXLSTM', 'DAGSNet']
SCALARS = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision', 'weighted_recall',
           'weighted_f1', 'micro_precision', 'micro_recall', 'micro_f1', 'mcc', 'macro_fpr', 'macro_fnr']


def load_data(dataset, train_csv, test_csv):
    """Canonical preprocessing, identical to the seed-suite and mixed-fleet simulators."""
    if dataset == 'ciciov':
        target = 'specific_class'
        columns = [f'DATA_{index}' for index in range(8)]
        train = pd.read_csv(train_csv, low_memory=False).fillna(0)
        test = pd.read_csv(test_csv, low_memory=False).fillna(0)
    else:
        target = 'multiclass_attack_type'
        columns = ['Trustor', 'Trustee', 'Experience of Interaction', 'Frequency of Interaction',
                   'Timeliness of Interaction', 'Quality of Received Message', 'Total Trust']
        train, test = (pd.read_csv(path, low_memory=False) for path in (train_csv, test_csv))
        for frame in (train, test):
            frame[target] = frame[target].astype(str).str.strip().replace({
                'ON_OFF_SELF_PROMOTING': 'SELF_PROMOTING', 'SELF_PROMO': 'SELF_PROMOTING'})
        train, test = (preprocess_trust_iov_df(frame, reference_df=train) for frame in (train, test))
    encoder = LabelEncoder().fit(train[target].astype(str))
    classes = encoder.classes_.tolist()
    expected = (['BENIGN', 'DoS', 'GAS', 'RPM', 'SPEED', 'STEERING_WHEEL'] if dataset == 'ciciov'
                else ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING'])
    if classes != expected:
        raise ValueError(f'Unexpected training taxonomy: {classes}')
    return train, test, columns, target, encoder, classes


def summarize(client_metrics, classes, with_loss=True):
    """Fleet metrics: equal-weight mean of client scores and a mean count confusion matrix."""
    keys = SCALARS + (['loss'] if with_loss else [])
    fleet = {key: float(np.mean([m[key] for m in client_metrics])) for key in keys}
    fleet['per_class'] = {label: {
        **{key: float(np.mean([m['per_class'][label][key] for m in client_metrics]))
           for key in ('precision', 'recall', 'f1-score', 'FPR', 'FNR')},
        'support': int(client_metrics[0]['per_class'][label]['support'])} for label in classes}
    fleet['confusion_matrix'] = np.mean([m['confusion_matrix'] for m in client_metrics], axis=0).tolist()
    fleet['client_count'] = len(client_metrics)
    return fleet


def evaluate_client(model, batches, prototypes, classes, device):
    """Headline: local IDS argmax g_i with its cross-entropy. Diagnostic: nearest global prototype."""
    model.to(device).eval()  # Device transfers stay outside the no-grad block.
    class_ids = torch.tensor(list(prototypes), device=device)
    vectors = torch.stack(list(prototypes.values())).to(device)
    size = len(classes)
    head_cm = torch.zeros(size ** 2, dtype=torch.long, device=device)
    proto_cm = torch.zeros(size ** 2, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), device=device)
    with torch.no_grad():
        for x, y in batches:
            y = y.to(device)
            features = model.extract_features(x.to(device))
            logits = model.head(features)
            distances = torch.cdist(features, vectors)
            if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(distances).all()):
                raise FloatingPointError('Nonfinite HC-FedIoV inference output')
            loss_sum += F.cross_entropy(logits, y)
            head_cm += torch.bincount(y * size + logits.argmax(dim=1), minlength=head_cm.numel())
            proto_cm += torch.bincount(y * size + class_ids[distances.argmin(dim=1)], minlength=proto_cm.numel())
    model.cpu()
    head = metrics_from_confusion_matrix(head_cm.view(size, size).cpu(), classes)
    head['loss'] = float(loss_sum) / max(1, len(batches))
    return head, metrics_from_confusion_matrix(proto_cm.view(size, size).cpu(), classes)


def simulate(args, settings, train, test, columns, target, encoder, classes, mode):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    partition = Path(args.partition_dir) / f'client_indices_{mode}.json'
    indices = json.loads(partition.read_text(encoding='utf-8'))
    if set(indices) != {str(client_id) for client_id in range(args.clients)}:
        raise ValueError(f'Expected exactly client IDs 0 through {args.clients - 1}')
    config = {'hcfediov': settings['hcfediov'], 'lr': args.lr, 'momentum': args.momentum}
    sources = []
    for client_id in range(args.clients):
        frame = train.iloc[sorted(indices[str(client_id)])].reset_index(drop=True)
        source = SlidingWindowDataset(frame, columns, target, args.window_size, args.train_stride, encoder)
        if len(source) == 0:
            raise ValueError(f'Client {client_id} has no training windows')
        if args.max_windows:
            source = Subset(source, np.linspace(0, len(source) - 1, min(args.max_windows, len(source)), dtype=int).tolist())
        sources.append(source)
    test_set = SlidingWindowDataset(test, columns, target, args.window_size, args.test_stride, encoder)
    if args.max_windows:
        labels = test_set.y[test_set.starts + args.window_size - 1]
        test_set = Subset(test_set, sorted(int(i) for c in range(len(classes))
                                           for i in np.flatnonzero(labels == c)[:args.max_windows]))
    models = [build_model(args.model, args.window_size, len(columns), len(classes))[0] for _ in range(args.clients)]
    loaders = [DataLoader(source, batch_size=args.batch_size, shuffle=True) for source in sources]
    prototype_loaders = [DataLoader(source, batch_size=args.batch_size) for source in sources]
    states = [initial_state(source, len(classes), settings['hcfediov']['cb_beta']) for source in sources]
    test_batches = list(DataLoader(test_set, batch_size=args.eval_batch_size))
    checkpoint_dir = Path(args.output_dir) / 'checkpoints' / args.model / f'{mode}_k{args.clients}'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    method_config = dict(settings['hcfediov'], lr=args.lr, momentum=args.momentum, local_epochs=1,
                         batch_size=args.batch_size, eval_batch_size=args.eval_batch_size, window_size=args.window_size,
                         train_stride=args.train_stride, test_stride=args.test_stride, seed=args.seed,
                         feature_dim=128, prediction='local_classifier_argmax',
                         diagnostic='nearest_global_prototype')
    print(f'  Active Clients: {args.clients} | Model: {args.model} | Train Windows: {sum(map(len, sources)):,} | '
          f'Test Windows: {len(test_set):,}', flush=True)
    prototypes, history = {}, []
    for round_number in range(1, args.rounds + 1):
        started = time.time()
        uploads, losses, costs = [], [], []
        for client_id, (model, loader, proto_loader, state) in enumerate(
                zip(models, loaders, prototype_loaders, states, strict=True)):
            client_started = time.time()
            try:
                upload, supports, loss, record = train_client(model, loader, proto_loader, state, prototypes, config,
                                                              args.device)
            except FloatingPointError as error:
                raise FloatingPointError(f'Round {round_number}, client {client_id}: {error}') from error
            state['memory'] = refresh_memory(window_labels(sources[client_id]), settings['hcfediov']['memory_budget'])
            state['memory_tensors'] = memory_tensors(sources[client_id], state['memory'])
            state['history'] = (state['history'] + [upload])[-2:]
            state['trained'] = True
            uploads.append((upload, supports))
            losses.append(loss)
            costs.append({'client_id': client_id, 'upload_bytes': upload_bytes(upload), **record,
                          'client_train_s': time.time() - client_started - record['prototype_extraction_s']})
        server_started = time.time()
        prototypes = aggregate_prototypes(uploads)
        server_s = time.time() - server_started
        heads, protos = [], []
        for client_id, model in enumerate(models):
            eval_started = time.time()
            head, proto = evaluate_client(model, test_batches, prototypes, classes, args.device)
            heads.append(head)
            protos.append(proto)
            costs[client_id].update(download_bytes=download_bytes(prototypes), client_eval_s=time.time() - eval_started)
        metrics = summarize(heads, classes)
        metrics.update(round=round_number, train_loss=float(np.mean(losses)), elapsed_s=time.time() - started,
                       server_aggregation_s=server_s,
                       diagnostic_nearest_prototype=summarize(protos, classes, with_loss=False),
                       client_scores=[{key: m[key] for key in SCALARS + ['loss']} for m in heads], costs=costs)
        history.append(metrics)
        torch.save({'round': round_number, 'method': 'HC-FedIoV', 'model_name': args.model, 'seed': args.seed,
                    'dataset': args.dataset, 'mode': mode, 'num_clients': args.clients, 'class_names': classes,
                    'client_model_state_dicts': {i: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                                                 for i, m in enumerate(models)},
                    'client_states': {i: {'history': s['history'], 'memory': s['memory'], 'trained': s['trained']}
                                      for i, s in enumerate(states)}},
                   checkpoint_dir / 'client_models_latest.pt')
        torch.save({'round': round_number, 'seed': args.seed, 'method': 'HC-FedIoV', 'model_name': args.model,
                    'dataset': args.dataset, 'mode': mode, 'num_clients': args.clients, 'eval_metrics': metrics,
                    'class_names': classes, 'state_representation': 'server_global_prototypes',
                    'global_prototypes': {c: p.cpu().clone() for c, p in prototypes.items()},
                    'client_state_file': 'client_models_latest.pt',
                    'client_state_policy': 'latest_only; check bundle round before pairing',
                    'method_config': method_config}, checkpoint_dir / f'round_{round_number:02d}.pt')
        levels = [cost['drift_level'] for cost in costs]
        print(f'  Round {round_number:>2}/{args.rounds} ({metrics["elapsed_s"]:.1f}s) | Loss: {metrics["loss"]:.4f} | '
              f'Acc: {metrics["accuracy"] * 100:.2f}% | Macro-F1: {metrics["macro_f1"]:.4f} | MCC: {metrics["mcc"]:.4f} | '
              f'Drift L/M/H: {"/".join(str(levels.count(level)) for level in LEVELS)}', flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['ciciov', 'trustiov'], required=True)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--clients', type=int, choices=[10, 100], required=True)
    parser.add_argument('--rounds', type=int, required=True)
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--eval_batch_size', type=int, required=True)
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--momentum', type=float, required=True)
    parser.add_argument('--window_size', type=int, required=True)
    parser.add_argument('--train_stride', type=int, required=True)
    parser.add_argument('--test_stride', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--modes', nargs='+', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    parser.add_argument('--settings', required=True, help='hcfediov_settings.json')
    parser.add_argument('--max_windows', type=int, default=0, help='Smoke tests only: windows per client and per test class')
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--test_csv', required=True)
    parser.add_argument('--partition_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    settings = json.loads(Path(args.settings).read_text(encoding='utf-8'))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train, test, columns, target, encoder, classes = load_data(args.dataset, args.train_csv, args.test_csv)
    print(f'  HC-FedIoV V1 | {args.dataset.upper()} | {args.model} | K={args.clients} | seed={args.seed} | '
          f'rounds={args.rounds}', flush=True)
    results = {}
    for mode in args.modes:
        history = simulate(args, settings, train, test, columns, target, encoder, classes, mode)
        results[mode] = {'dataset': args.dataset, 'method': 'HC-FedIoV', 'model': args.model,
                         'num_clients': args.clients, 'seed': args.seed, 'final_macro_f1': history[-1]['macro_f1'],
                         'final_metrics': history[-1], 'round_history': history}
        path = output / f'hcfediov_benchmark_results_{args.model.lower()}_k{args.clients}.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')
        temp.replace(path)
        print(f'  [SUCCESS] Saved Summary JSON -> {path}', flush=True)


if __name__ == '__main__':
    main()
