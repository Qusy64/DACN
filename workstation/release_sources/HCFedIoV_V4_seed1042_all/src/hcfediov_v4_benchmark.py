"""Homogeneous-fleet HC-FedIoV V4 benchmark simulator (one backbone, K clients, one split).

The method logic is imported unchanged from `src/hcfediov_v4.py`, the module shared
with the HC-FedIoV V4 mixed-fleet package, and the settings block is the same. The
registered fleet has one architecture, so the V3 rule (`auxiliary_active`) turns the
shared auxiliary model off and group averaging is fleet-wide averaging. Uploads and
broadcasts use the V3 compression with client and server error feedback. Every client
trains on all of its windows every round; only the prototype pass after training reads
a class-stratified subset (V4.4), and it also measures the class statistics for the
server-side calibrated head (V4.5). Every client deploys the latest global model with
the calibrated head; the same model on the shared anchors is a diagnostic. This file
builds the fleet, runs the rounds, evaluates on the common held-out set, and writes the
canonical seed-suite JSON and checkpoints read by `run_case.py` and
`src/export_reports.py`.
"""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Subset

from .backbones import build_model
from .benchmark import SlidingWindowDataset, preprocess_trust_iov_df
from .hcfediov_v4 import (architecture_groups, auxiliary_active, average_states, calibrate_head,
                          class_balanced_weights, evaluate, head_bytes, local_prototypes, local_train,
                          orthogonal_anchors, prototype_bytes, prototype_subset, state_bytes, statistics_bytes,
                          subset_generator, transmit, update_anchors, window_labels)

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


def simulate(args, settings, train, test, columns, target, encoder, classes, mode):
    method = settings['hcfediov_v4']
    compression, proto_pass = method['compression'], method['prototype_pass']
    if method['local_epochs'] != 1:
        raise ValueError('HC-FedIoV V4 uses one local epoch')
    if (args.lr, args.momentum) != (method['lr'], method['momentum']):
        raise ValueError('Command-line optimizer settings differ from hcfediov_v4_settings.json')
    # V3 rule: the auxiliary model is active only with two or more registered architecture groups.
    groups = architecture_groups([args.model] * args.clients)
    if auxiliary_active(groups, method['aux_min_groups']):
        raise ValueError('The homogeneous simulator expects the auxiliary model to be disabled')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    partition = Path(args.partition_dir) / f'client_indices_{mode}.json'
    indices = json.loads(partition.read_text(encoding='utf-8'))
    if set(indices) != {str(client_id) for client_id in range(args.clients)}:
        raise ValueError(f'Expected exactly client IDs 0 through {args.clients - 1}')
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
    model = build_model(args.model, args.window_size, len(columns), len(classes))[0]
    if model.latent_dim != method['feature_dim']:
        raise ValueError('Backbone feature width differs from the anchor dimension')
    server = copy.deepcopy(model.state_dict())
    anchors = orthogonal_anchors(len(classes), method['feature_dim'], args.seed)
    anchor_bytes = anchors.numel() * anchors.element_size()
    loaders = [DataLoader(source, batch_size=args.batch_size, shuffle=True) for source in sources]
    labels = [window_labels(source) for source in sources]
    full_supports = [{c: int(n) for c, n in enumerate(np.bincount(y, minlength=len(classes))) if n} for y in labels]
    weights = [class_balanced_weights(np.bincount(y, minlength=len(classes)), method['cb_beta']) for y in labels]
    test_batches = list(DataLoader(test_set, batch_size=args.eval_batch_size))
    calibration_generator = torch.Generator().manual_seed(args.seed + method['calibration']['seed_offset'])
    checkpoint_dir = Path(args.output_dir) / 'checkpoints' / args.model / f'{mode}_k{args.clients}'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    method_config = dict(method, local_epochs=1, batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
                         window_size=args.window_size, train_stride=args.train_stride, test_stride=args.test_stride,
                         seed=args.seed, aux_active=False,
                         prediction='global_model_server_calibrated_head_argmax',
                         diagnostic=('global_model_shared_anchor_head_each_round; '
                                     'final_round_local_models_before_aggregation_on_anchors'))
    print(f'  Active Clients: {args.clients} | Model: {args.model} | Groups: {len(groups)} | Shared aux: None | '
          f'Compression: {compression["mode"]} (top-k {compression["topk_fraction"]}) | '
          f'Prototype pass: {proto_pass["fraction"]} (min {proto_pass["min_per_class"]}/class) | '
          f'Server calibration: {method["calibration"]["samples_per_class"]}/class, '
          f'{method["calibration"]["steps"]} steps | '
          f'Train Windows: {sum(map(len, sources)):,} | Test Windows: {len(test_set):,}', flush=True)
    history, client_residuals, server_residual = [], [{} for _ in range(args.clients)], {}
    for round_number in range(1, args.rounds + 1):
        started = time.time()
        final = round_number == args.rounds
        states, uploads, entries, losses, costs, private = [], [], [], [], [], []
        for client_id in range(args.clients):
            model.load_state_dict(server)
            subset = prototype_subset(labels[client_id], proto_pass['fraction'], proto_pass['min_per_class'],
                                      subset_generator(args.seed, round_number, client_id))
            source = sources[client_id]
            prototype_loader = DataLoader(source if len(subset) == len(source) else Subset(source, subset),
                                          batch_size=args.batch_size)
            try:
                t0 = time.perf_counter()
                loss, steps, windows, lr = local_train(model, loaders[client_id], anchors, weights[client_id], method,
                                                       round_number, args.device)
                t1 = time.perf_counter()
                prototypes, measured, stats = local_prototypes(model, prototype_loader, len(classes), args.device)
                t2 = time.perf_counter()
            except FloatingPointError as error:
                raise FloatingPointError(f'Round {round_number}, client {client_id}: {error}') from error
            model.cpu()
            # Uploaded supports are the full local class counts, not the measured subset sizes.
            supports = {label: full_supports[client_id][label] for label in prototypes}
            t3 = time.perf_counter()
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            received, model_bytes = transmit(server, state, client_residuals[client_id], compression, round_number)
            t4 = time.perf_counter()
            states.append(received)
            uploads.append((prototypes, supports))
            entries.append((prototypes, supports, stats))
            losses.append(loss)
            if final:
                # Diagnostic scope: this client's locally trained model before compression and aggregation.
                private.append(evaluate([(model, anchors, 1.0)], test_batches, method['scale'], classes, args.device))
            extra = prototype_bytes(prototypes) + statistics_bytes(stats)
            costs.append({'client_id': client_id, 'upload_bytes': model_bytes + extra,
                          'upload_model_bytes': model_bytes, 'upload_prototype_bytes': prototype_bytes(prototypes),
                          'upload_statistics_bytes': statistics_bytes(stats),
                          'upload_fp32_model_bytes': state_bytes(state),
                          'local_steps': steps, 'train_windows': windows, 'prototype_windows': sum(measured.values()),
                          'lr': lr, 'client_local_training_s': t1 - t0, 'client_prototype_pass_s': t2 - t1,
                          'client_compression_s': t4 - t3, 'client_train_s': (t2 - t0) + (t4 - t3)})
        server_started = time.time()
        server, download_model_bytes = transmit(server, average_states(states), server_residual, compression,
                                                round_number)
        anchors = update_anchors(anchors, uploads, method['rho'])
        server_s = time.time() - server_started
        calibration_started = time.time()
        head = calibrate_head(anchors, entries, method, calibration_generator)
        calibration_s = time.time() - calibration_started
        eval_started = time.time()
        model.load_state_dict(server)
        headline = evaluate([(model, head, 1.0)], test_batches, method['scale'], classes, args.device)
        anchor_head = evaluate([(model, anchors, 1.0)], test_batches, method['scale'], classes, args.device)
        for cost in costs:
            cost.update(download_bytes=download_model_bytes + head_bytes(head) + anchor_bytes,
                        download_model_bytes=download_model_bytes, download_head_bytes=head_bytes(head),
                        download_fp32_model_bytes=state_bytes(server))
        # Every client deploys the same global model with the same calibrated head.
        metrics = summarize([headline] * args.clients, classes)
        metrics['diagnostic_anchor_head'] = summarize([anchor_head] * args.clients, classes)
        metrics.update(round=round_number, train_loss=float(np.mean(losses)), elapsed_s=time.time() - started,
                       server_aggregation_s=server_s, server_calibration_s=calibration_s,
                       evaluation_s=time.time() - eval_started,
                       evaluation_scope='global_model_with_server_calibrated_head_deployed_by_every_client',
                       aux_active=False,
                       upload_bytes_mean=float(np.mean([c['upload_bytes'] for c in costs])),
                       download_bytes_mean=float(np.mean([c['download_bytes'] for c in costs])),
                       client_scores=[{key: headline[key] for key in SCALARS + ['loss']}] * args.clients,
                       costs=costs)
        for key in ('client_train_s', 'client_local_training_s', 'client_prototype_pass_s', 'client_compression_s'):
            metrics[f'{key}_mean'] = float(np.mean([c[key] for c in costs]))
        if final:
            metrics['diagnostic_private_local'] = summarize(private, classes)
            metrics['diagnostic_private_local']['client_scores'] = [{key: m[key] for key in SCALARS + ['loss']}
                                                                    for m in private]
        history.append(metrics)
        calibrated = {'weight': head[0].clone(), 'bias': head[1].clone()}
        torch.save({'round': round_number, 'method': 'HC-FedIoV V4', 'model_name': args.model, 'seed': args.seed,
                    'dataset': args.dataset, 'mode': mode, 'num_clients': args.clients, 'class_names': classes,
                    'global_model_state_dict': {k: v.clone() for k, v in server.items()},
                    'calibrated_head': calibrated, 'anchors': anchors.clone()},
                   checkpoint_dir / 'server_state_latest.pt')
        torch.save({'round': round_number, 'seed': args.seed, 'method': 'HC-FedIoV V4', 'model_name': args.model,
                    'dataset': args.dataset, 'mode': mode, 'num_clients': args.clients, 'eval_metrics': metrics,
                    'class_names': classes, 'state_representation': 'global_model_calibrated_head_and_class_anchors',
                    'global_model_state_dict': {k: v.clone() for k, v in server.items()},
                    'calibrated_head': calibrated, 'anchors': anchors.clone(), 'method_config': method_config},
                   checkpoint_dir / f'round_{round_number:02d}.pt')
        print(f'  Round {round_number:>2}/{args.rounds} ({metrics["elapsed_s"]:.1f}s) | Loss: {metrics["loss"]:.4f} | '
              f'Acc: {metrics["accuracy"] * 100:.2f}% | Macro-F1: {metrics["macro_f1"]:.4f} | MCC: {metrics["mcc"]:.4f}'
              f' | Anchor-head F1: {metrics["diagnostic_anchor_head"]["macro_f1"]:.4f}'
              f' | Up {metrics["upload_bytes_mean"] / 1e6:.3f} MB | Down {metrics["download_bytes_mean"] / 1e6:.3f} MB'
              f' | Client {metrics["client_train_s_mean"]:.2f}s | Calibration {calibration_s:.2f}s'
              + (f' | Local-model F1: {metrics["diagnostic_private_local"]["macro_f1"]:.4f}' if final else ''),
              flush=True)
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
    parser.add_argument('--settings', required=True, help='hcfediov_v4_settings.json')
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
    print(f'  HC-FedIoV V4 | {args.dataset.upper()} | {args.model} | K={args.clients} | seed={args.seed} | '
          f'rounds={args.rounds}', flush=True)
    results = {}
    for mode in args.modes:
        history = simulate(args, settings, train, test, columns, target, encoder, classes, mode)
        results[mode] = {'dataset': args.dataset, 'method': 'HC-FedIoV V4', 'model': args.model,
                         'num_clients': args.clients, 'seed': args.seed, 'final_macro_f1': history[-1]['macro_f1'],
                         'final_metrics': history[-1], 'round_history': history}
        path = output / f'hcfediov_v4_benchmark_results_{args.model.lower()}_k{args.clients}.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')
        temp.replace(path)
        print(f'  [SUCCESS] Saved Summary JSON -> {path}', flush=True)


if __name__ == '__main__':
    main()
