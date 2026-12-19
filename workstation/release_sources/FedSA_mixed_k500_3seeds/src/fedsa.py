"""Mixed-fleet FedSA with the author's anchor losses and prototype inference."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader, Subset

from .backbones import build_model
from .benchmark import SlidingWindowDataset, metrics_from_confusion_matrix, preprocess_trust_iov_df


def atomic_json(path, content):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def atomic_checkpoint(path, content):
    temp = path.with_suffix('.tmp')
    torch.save(content, temp)
    temp.replace(path)


def load_datasets(root, config, pilot):
    dataset = config['dataset']
    if dataset == 'ciciov':
        prefix, target = 'ciciov2024', 'specific_class'
        columns = [f'DATA_{index}' for index in range(8)]
    else:
        prefix, target = 'trust_iov', 'multiclass_attack_type'
        columns = ['Trustor', 'Trustee', 'Experience of Interaction', 'Frequency of Interaction',
                   'Timeliness of Interaction', 'Quality of Received Message', 'Total Trust']
    train, test = (pd.read_csv(root / f'data/processed/{prefix}_{split}.csv', low_memory=False)
                   for split in ('train', 'test'))
    if dataset == 'ciciov':
        train, test = train.fillna(0), test.fillna(0)
    else:
        for frame in (train, test):
            frame[target] = frame[target].astype(str).str.strip().replace({
                'ON_OFF_SELF_PROMOTING': 'SELF_PROMOTING', 'SELF_PROMO': 'SELF_PROMOTING',
            })
        train, test = (preprocess_trust_iov_df(frame, reference_df=train) for frame in (train, test))
    encoder = LabelEncoder().fit(train[target].astype(str))
    class_names = encoder.classes_.tolist()
    expected = (['BENIGN', 'DoS', 'GAS', 'RPM', 'SPEED', 'STEERING_WHEEL'] if dataset == 'ciciov'
                else ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING'])
    if class_names != expected:
        raise ValueError(f'Unexpected training taxonomy: {class_names}')
    num_clients = config['num_clients']
    partition = root / f'data/federated_partitions/{dataset}/k{num_clients}/client_indices_dirichlet_alpha_{config["alpha"]}.json'
    indices = json.loads(partition.read_text(encoding='utf-8'))
    if set(indices) != {str(client_id) for client_id in range(num_clients)}:
        raise ValueError(f'Expected exactly client IDs 0 through {num_clients - 1}')
    sources = []
    width = config['window_size']
    for client_id in range(num_clients):
        frame = train.iloc[sorted(indices[str(client_id)])].reset_index(drop=True)
        source = SlidingWindowDataset(frame, columns, target, width, config['train_stride'], encoder)
        if len(source) == 0:
            raise ValueError(f'Client {client_id} has no training windows')
        if pilot:
            source = Subset(source, np.linspace(0, len(source) - 1, min(pilot, len(source)), dtype=int).tolist())
        sources.append(source)
    test_set = SlidingWindowDataset(test, columns, target, width, 1, encoder)
    if pilot:
        labels = test_set.y[test_set.starts + width - 1]
        test_indices = sorted(int(index) for label in range(len(class_names))
                              for index in np.flatnonzero(labels == label)[:pilot])
        test_set = Subset(test_set, test_indices)
    return sources, test_set, len(columns), class_names


@torch.no_grad()
def initialize_anchors(class_count, width=128):
    # The author uses SyncBatchNorm. Each anchor is projected on one process,
    # where ordinary BatchNorm has the same training-mode statistics.
    projector = nn.Sequential(nn.Linear(width, width), nn.BatchNorm1d(width), nn.ReLU(),
                              nn.Linear(width, width), nn.BatchNorm1d(width), nn.ReLU())
    return projector(torch.randn(class_count, width))


def mean_nearest_gap(vectors):
    distances = torch.cdist(vectors, vectors)
    distances.fill_diagonal_(float('inf'))
    return distances.min(dim=1).values.mean()


def anchor_objective(model, logits, features, labels, anchors, gap, config):
    task = F.cross_entropy(logits, labels)
    regularization = F.mse_loss(features, anchors[labels])
    # Use the same unsquared Euclidean distance as the released loss, evaluated
    # without subtracting squared norms. The direct norm is finite at equality.
    distances = torch.cdist(features, anchors, compute_mode='donot_use_mm_for_euclid_dist')
    positive = F.one_hot(labels, num_classes=len(anchors))
    contrastive = F.cross_entropy(-(distances + gap * positive), labels)
    calibration = F.cross_entropy(model.head(anchors), torch.arange(len(anchors), device=labels.device))
    return task + config['lambda_1'] * regularization + config['lambda_2'] * contrastive + config['lambda_3'] * calibration


def train_client(model, loader, anchors, global_gap, previous_prototypes, config, device):
    model.to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'])
    gap = global_gap
    if len(previous_prototypes) >= 2:
        local_gap = mean_nearest_gap(torch.stack(list(previous_prototypes.values())).to(device))
        gap = torch.maximum(global_gap, local_gap)
    class_count = model.head.out_features
    sums = torch.zeros(class_count, model.latent_dim, device=device)
    counts = torch.zeros(class_count, dtype=torch.long, device=device)
    losses, steps, windows = [], 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        singleton_norms = [module for module in model.modules()
                           if isinstance(module, _BatchNorm)] if len(y) == 1 else []
        for module in singleton_norms:
            module.eval()
        logits, features = model(x)
        for module in singleton_norms:
            module.train()
        loss = anchor_objective(model, logits, features, y, anchors, gap, config)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite FedSA local loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        # Match clientsa.py: class means use embeddings from the training pass.
        sums.index_add_(0, y, features.detach())
        counts.index_add_(0, y, torch.ones_like(y))
        losses.append(loss.detach())
        steps += 1
        windows += x.shape[0]
    del optimizer
    model.zero_grad(set_to_none=True)
    model.cpu()
    sums, counts = sums.cpu(), counts.cpu()
    result = {label: sums[label] / count for label, count in enumerate(counts.tolist()) if count}
    if not all(bool(torch.isfinite(value).all()) for value in result.values()):
        raise FloatingPointError('Nonfinite FedSA local prototype')
    return result, float(torch.stack(losses).mean()), steps, windows


def aggregate_prototypes(client_prototypes):
    by_class = {}
    for prototypes in client_prototypes:
        for label, vector in prototypes.items():
            by_class.setdefault(label, []).append(vector)
    return {label: torch.stack(vectors).mean(dim=0) for label, vectors in sorted(by_class.items())}


def update_anchors(anchors, prototypes, decay):
    updated = anchors.clone()
    for label, vector in prototypes.items():
        updated[label] = decay * anchors[label] + (1.0 - decay) * vector
    return updated


def payload_bytes(prototypes):
    # Raw FP32 tensor bytes and one uint32 class ID per entry.
    return sum(vector.numel() * vector.element_size() + 4 for vector in prototypes.values())


@torch.no_grad()
def evaluate_client(model, batches, prototypes, classes, device):
    model.to(device).eval()
    class_ids = torch.tensor(list(prototypes), device=device)
    vectors = torch.stack(list(prototypes.values()))
    cm = torch.zeros(len(classes) ** 2, device=device, dtype=torch.long)
    for x, y in batches:
        features = model.extract_features(x.to(device))
        distances = torch.cdist(features, vectors)
        if not bool(torch.isfinite(distances).all()):
            raise FloatingPointError('Nonfinite FedSA inference distance')
        prediction = class_ids[distances.argmin(dim=1)]
        pair = y.to(device) * len(classes) + prediction
        cm += torch.bincount(pair, minlength=cm.numel())
    model.cpu()
    return metrics_from_confusion_matrix(cm.view(len(classes), len(classes)).cpu(), classes)


METRICS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision',
           'weighted_recall', 'weighted_f1', 'micro_precision', 'micro_recall', 'micro_f1', 'mcc')


def summarize(client_metrics, classes):
    avg_cm = np.mean([client['confusion_matrix'] for client in client_metrics], axis=0)
    summary = {key: float(np.mean([client[key] for client in client_metrics])) for key in METRICS}
    summary['client_count'] = len(client_metrics)
    summary['confusion_matrix'] = avg_cm.tolist()
    summary['per_class'] = {label: {key: float(np.mean([client['per_class'][label][key]
                                                      for client in client_metrics]))
                                   for key in client_metrics[0]['per_class'][label]} for label in classes}
    return summary


def run_case(root, directory, config, device, pilot, rounds):
    torch.manual_seed(config['seed'])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    sources, test_set, features, classes = load_datasets(root, config, pilot)
    assignments = config['assignment']
    models = [build_model(name, config['window_size'], features, len(classes))[0] for name in assignments]
    loaders = [DataLoader(source, batch_size=config['batch_sizes'][name], shuffle=True)
               for name, source in zip(assignments, sources, strict=True)]
    # Cache the common held-out window batches on CPU for all clients/rounds.
    test_batches = list(DataLoader(test_set, batch_size=config['eval_batch_size']))
    checkpoint_dir = directory / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    latest = checkpoint_dir / 'client_models_latest.pt'
    history, prototypes = [], {}
    local_prototypes = [{} for _ in models]
    anchors = initialize_anchors(len(classes))
    if latest.exists():
        saved = torch.load(latest, weights_only=True, map_location='cpu')
        if saved['config'] != config or saved['pilot'] != pilot or saved['rounds'] != rounds or saved['device'] != device:
            raise ValueError('Checkpoint run configuration mismatch')
        history, prototypes = saved['history'], saved['global_prototypes']
        anchors = saved['anchors']
        local_prototypes = saved['local_prototypes']
        if saved['round'] != len(history) or not (checkpoint_dir / f'round_{len(history):02d}.pt').is_file():
            raise ValueError('Checkpoint trajectory is incomplete')
        for model, state in zip(models, saved['client_models'], strict=True):
            model.load_state_dict(state, strict=True)
        torch.set_rng_state(saved['torch_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    groups = {name: [i for i, item in enumerate(assignments) if item == name]
              for name in dict.fromkeys(assignments)}
    print(f'  Active Clients: {len(models)} | Train Windows: {sum(map(len, sources)):,} | Test Windows: {len(test_set):,}', flush=True)
    for round_number in range(len(history) + 1, rounds + 1):
        round_started = perf_counter()
        training_anchors = anchors.to(device)
        global_gap = mean_nearest_gap(training_anchors)
        anchor_bytes = payload_bytes(dict(enumerate(anchors.unbind())))
        uploads, losses, costs = [], [], []
        for client_id, (model, loader) in enumerate(zip(models, loaders, strict=True)):
            started = perf_counter()
            try:
                upload, loss, steps, windows = train_client(
                    model, loader, training_anchors, global_gap, local_prototypes[client_id], config, device)
            except FloatingPointError as error:
                raise FloatingPointError(f'Round {round_number}, client {client_id} ({assignments[client_id]}): {error}') from error
            uploads.append(upload)
            losses.append(loss)
            costs.append({'client_id': client_id, 'backbone': assignments[client_id],
                          'upload_bytes': payload_bytes(upload), 'train_windows': windows,
                          'training_anchor_bytes': anchor_bytes,
                          'prototype_windows': windows, 'extra_prototype_forward_windows': 0,
                          'local_steps': steps, 'client_train_s': perf_counter() - started})
        started = perf_counter()
        prototypes = aggregate_prototypes(uploads)
        anchors = update_anchors(anchors, prototypes, config['alpha_ema'])
        local_prototypes = uploads
        server_s = perf_counter() - started
        server_vectors = {label: value.to(device) for label, value in prototypes.items()}
        client_metrics = []
        for client_id, model in enumerate(models):
            started = perf_counter()
            client_metrics.append(evaluate_client(model, test_batches, server_vectors, classes, device))
            prediction_bytes = payload_bytes(prototypes)
            costs[client_id].update(download_bytes=anchor_bytes + prediction_bytes,
                                    evaluation_prototype_bytes=prediction_bytes, client_eval_s=perf_counter() - started)
        fleet = summarize(client_metrics, classes)
        record = {'round': round_number, 'train_loss': float(np.mean(losses)),
                  'elapsed_s': perf_counter() - round_started, 'server_aggregation_s': server_s,
                  'server': {'training_anchor_gap': float(global_gap), 'observed_classes': len(prototypes),
                             'uploaded_prototypes': sum(map(len, uploads))},
                  'fleet': fleet, 'backbones': {name: summarize([client_metrics[i] for i in ids], classes)
                                               for name, ids in groups.items()},
                  'client_scores': [{key: m[key] for key in METRICS} for m in client_metrics], 'costs': costs}
        if round_number == rounds:
            record['client_confusion_matrices'] = [m['confusion_matrix'] for m in client_metrics]
        history.append(record)
        atomic_checkpoint(checkpoint_dir / f'round_{round_number:02d}.pt', {
            'round': round_number, 'seed': config['seed'], 'method': 'FedSA',
            'dataset': config['dataset'], 'alpha': config['alpha'], 'class_names': classes,
            'anchors': anchors, 'global_prototypes': prototypes, 'eval_metrics': fleet,
        })
        atomic_checkpoint(latest, {'round': round_number, 'config': config, 'pilot': pilot, 'rounds': rounds,
                                   'device': device, 'history': history, 'global_prototypes': prototypes,
                                   'anchors': anchors, 'local_prototypes': local_prototypes,
                                   'client_models': [model.state_dict() for model in models], 'torch_rng': torch.get_rng_state(),
                                   'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None})
        print(f'  Round {round_number:2d}/{rounds} ({record["elapsed_s"]:.1f}s) | Loss: {record["train_loss"]:.4f} | '
              f'Acc: {fleet["accuracy"]:.2%} | Macro-F1: {fleet["macro_f1"]:.4f} | MCC: {fleet["mcc"]:.4f}', flush=True)
    if device == 'cuda':
        atomic_json(directory / 'gpu_memory.json', {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'total_bytes': torch.cuda.get_device_properties(0).total_memory})
    atomic_json(directory / 'results.json', {'config': config, 'pilot': pilot, 'test_windows': len(test_set),
                                             'class_names': classes, 'round_history': history})
