"""Mixed-fleet HC-FedIoV V1 (Huong_dan_10_thang, Sections 2.1-3.9 and Algorithm 1).

One communication round is one Algorithm 1 step t. Each client keeps its private
model and exchanges only class prototypes and class supports. Data loading,
evaluation batching, summaries, checkpoints and resume follow the FedProto package.
"""
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.nn import functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader, Subset

from .backbones import build_model
from .benchmark import SlidingWindowDataset, metrics_from_confusion_matrix, preprocess_trust_iov_df

LEVELS = ('low', 'medium', 'high')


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
    partition = root / f'data/federated_partitions/{dataset}/k100/client_indices_dirichlet_alpha_{config["alpha"]}.json'
    indices = json.loads(partition.read_text(encoding='utf-8'))
    if set(indices) != {str(client_id) for client_id in range(100)}:
        raise ValueError('Expected exactly client IDs 0 through 99')
    sources = []
    width = config['window_size']
    for client_id in range(100):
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


def window_labels(source):
    """Label of every training window (the label of its last frame)."""
    base, positions = (source.dataset, np.asarray(source.indices)) if isinstance(source, Subset) \
        else (source, np.arange(len(source)))
    return base.y[base.starts[positions] + base.window_size - 1]


# ---------------------------------------------------------------- Section 3.5
def class_balanced_weights(counts, beta):
    """Effective-number weights w_c=(1-beta)/(1-beta^n_c) for local classes (n_c > 0).

    Normalized to sum to the number of local classes (Cui et al., CVPR 2019).
    Absent classes have no local labels and receive weight 0.
    """
    counts = torch.as_tensor(counts, dtype=torch.float64)
    present = counts > 0
    weights = torch.zeros_like(counts)
    weights[present] = (1.0 - beta) / (1.0 - torch.pow(torch.tensor(beta, dtype=torch.float64), counts[present]))
    weights[present] *= present.sum() / weights[present].sum()
    return weights.float()


def class_balanced_loss(logits, labels, weights):
    """L_CB = -sum_c w_c y_c log p_c, averaged over the minibatch."""
    return (weights[labels] * F.cross_entropy(logits, labels, reduction='none')).mean()


# ---------------------------------------------------------------- Section 3.3
def distillation_loss(student_logits, teacher_logits):
    """L_KD = KL(q_old || q_new) with softmax outputs, averaged over the minibatch."""
    return F.kl_div(F.log_softmax(student_logits, dim=1), F.log_softmax(teacher_logits, dim=1),
                    reduction='batchmean', log_target=True)


# ---------------------------------------------------------------- Section 3.4
def prototype_alignment_loss(features, labels, global_prototypes, distance):
    """L_proto = sum_c dist(p_{i,c}, P_c^G) over classes in the batch and in P^G.

    'l2' is the document's ||.||_2^2; 'cosine' is the alternative it allows (1 - cos).
    The package uses cosine: the L2 form diverged in the configured-batch stress test.
    """
    loss = features.new_zeros(())
    for label in torch.unique(labels).tolist():
        if label in global_prototypes:
            local = features[labels == label].mean(dim=0)
            if distance == 'cosine':
                loss = loss + 1.0 - F.cosine_similarity(local, global_prototypes[label], dim=0)
            else:
                loss = loss + (local - global_prototypes[label]).square().sum()
    return loss


# ---------------------------------------------------------------- Section 3.7
def drift_score(latest, previous, supports):
    """d_i = sum_c w_c (1 - cos(p_c^{t-1}, p_c^{t-2})), w_c = local support share."""
    shared = sorted(set(latest) & set(previous))
    if not shared:
        return None
    support = torch.tensor([float(supports[label]) for label in shared])
    weights = support / support.sum()
    distances = torch.stack([1.0 - F.cosine_similarity(latest[label], previous[label], dim=0) for label in shared])
    return float((weights * distances).sum())


def drift_level(score, tau_low, tau_high):
    if score is None:
        return 'medium'  # No prototype history yet: normal adaptation.
    return 'low' if score < tau_low else ('medium' if score < tau_high else 'high')


# ---------------------------------------------------------------- Section 3.2
def refresh_memory(labels, budget):
    """Random class-balanced selection of at most `budget` local window positions."""
    queues = [torch.as_tensor(np.flatnonzero(labels == label))[torch.randperm(int((labels == label).sum()))].tolist()
              for label in np.unique(labels)]
    selected = []
    while len(selected) < budget and any(queues):
        for queue in queues:
            if queue and len(selected) < budget:
                selected.append(queue.pop())
    return sorted(selected)


def memory_tensors(source, positions):
    if not positions:
        return None
    items = [source[position] for position in positions]
    return torch.stack([x for x, _ in items]), torch.stack([y for _, y in items])


# ---------------------------------------------------------------- Section 3.8
def aggregate_prototypes(uploads):
    """P_c^G = sum_i n_{i,c} p_{i,c} / sum_i n_{i,c} (honest support-aware aggregation)."""
    sums, totals = {}, {}
    for prototypes, supports in uploads:
        for label, vector in prototypes.items():
            sums[label] = sums.get(label, 0) + supports[label] * vector
            totals[label] = totals.get(label, 0) + supports[label]
    return {label: sums[label] / totals[label] for label in sorted(sums)}


def upload_bytes(prototypes):
    # Per class: raw FP32 vector, a uint32 class ID and a uint32 class support.
    return sum(vector.numel() * vector.element_size() + 8 for vector in prototypes.values())


def download_bytes(prototypes):
    # Per class: raw FP32 vector and a uint32 class ID.
    return sum(vector.numel() * vector.element_size() + 4 for vector in prototypes.values())


@torch.no_grad()
def local_prototypes(model, loader, device):
    """Algorithm 1 step 5: class means and supports from the updated model in eval mode."""
    model.eval()
    class_count = model.head.out_features
    sums = torch.zeros(class_count, model.latent_dim, device=device)
    counts = torch.zeros(class_count, dtype=torch.long, device=device)
    for x, y in loader:
        y = y.to(device)
        sums.index_add_(0, y, model.extract_features(x.to(device)))
        counts.index_add_(0, y, torch.ones_like(y))
    sums, counts = sums.cpu(), counts.cpu()
    prototypes = {label: sums[label] / count for label, count in enumerate(counts.tolist()) if count}
    if not all(bool(torch.isfinite(value).all()) for value in prototypes.values()):
        raise FloatingPointError('Nonfinite HC-FedIoV local prototype')
    return prototypes, {label: count for label, count in enumerate(counts.tolist()) if count}


def train_client(model, loader, prototype_loader, state, global_prototypes, config, device):
    """Algorithm 1 steps 1-5 for one client in one round."""
    settings = config['hcfediov']
    history = state['history']  # Uploaded prototype sets [t-2, t-1].
    score = drift_score(history[-1], history[-2], state['supports']) if len(history) == 2 else None
    level = drift_level(score, settings['tau_low'], settings['tau_high'])
    epochs = settings['epochs_by_level'][level]
    ratio = settings['replay_ratio_by_level'][level]
    weights = state['cb_weights'].to(device)
    memory = state['memory_tensors']
    has_teacher = state['trained']
    teacher = None
    if has_teacher:
        # The teacher is this client's own model at the end of the previous round.
        teacher = copy.deepcopy(model).to(device).eval().requires_grad_(False)
    model.to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'], momentum=config['momentum'])
    targets = {label: value.to(device) for label, value in global_prototypes.items()}
    losses, steps, windows, replay_windows, kd_windows = [], 0, 0, 0, 0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            current = x.shape[0]
            if memory is not None:
                take = max(1, round(ratio * current))
                picks = torch.randint(len(memory[1]), (take,))
                x = torch.cat((x, memory[0][picks].to(device)))
                y = torch.cat((y, memory[1][picks].to(device)))
            singleton_norms = [module for module in model.modules()
                               if isinstance(module, _BatchNorm) and x.shape[0] == 1]
            for module in singleton_norms:
                module.eval()
            logits, features = model(x)
            for module in singleton_norms:
                module.train()
            loss = class_balanced_loss(logits[:current], y[:current], weights)
            if x.shape[0] > current:
                loss = loss + settings['lambda_replay'] * F.cross_entropy(logits[current:], y[current:])
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(x)[0]
                loss = loss + settings['lambda_kd'] * distillation_loss(logits, teacher_logits)
                kd_windows += x.shape[0]
            if targets:
                loss = loss + settings['lambda_proto'] * prototype_alignment_loss(
                    features[:current], y[:current], targets, settings['proto_distance'])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite HC-FedIoV local loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            steps += 1
            windows += current
            replay_windows += x.shape[0] - current
    del optimizer, teacher
    model.zero_grad(set_to_none=True)
    started = perf_counter()
    prototypes, supports = local_prototypes(model, prototype_loader, device)
    prototype_s = perf_counter() - started
    model.cpu()
    record = {'drift_score': score, 'drift_level': level, 'local_epochs': epochs, 'replay_ratio': ratio,
              'train_windows': windows, 'replay_windows': replay_windows, 'kd_teacher_windows': kd_windows,
              'memory_size': 0 if memory is None else len(memory[1]), 'local_steps': steps,
              'prototype_windows': int(sum(supports.values())), 'prototype_extraction_s': prototype_s}
    return prototypes, supports, float(torch.stack(losses).mean()), record


def evaluate_client(model, batches, prototypes, classes, device):
    """Headline rule: local IDS argmax g_i. Diagnostic: nearest global prototype."""
    # Device transfers stay outside the no-grad block, unlike the original FedMRL failure.
    model.to(device).eval()
    class_ids = torch.tensor(list(prototypes), device=device)
    vectors = torch.stack(list(prototypes.values())).to(device)
    size = len(classes)
    head_cm = torch.zeros(size ** 2, device=device, dtype=torch.long)
    proto_cm = torch.zeros(size ** 2, device=device, dtype=torch.long)
    with torch.no_grad():
        for x, y in batches:
            y = y.to(device)
            features = model.extract_features(x.to(device))
            logits = model.head(features)
            distances = torch.cdist(features, vectors)
            if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(distances).all()):
                raise FloatingPointError('Nonfinite HC-FedIoV inference output')
            head_cm += torch.bincount(y * size + logits.argmax(dim=1), minlength=head_cm.numel())
            proto_cm += torch.bincount(y * size + class_ids[distances.argmin(dim=1)], minlength=proto_cm.numel())
    model.cpu()
    return tuple(metrics_from_confusion_matrix(cm.view(size, size).cpu(), classes) for cm in (head_cm, proto_cm))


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


def initial_state(source, class_count, beta):
    counts = np.bincount(window_labels(source), minlength=class_count)
    return {'history': [], 'memory': [], 'memory_tensors': None, 'trained': False,
            'supports': {label: int(count) for label, count in enumerate(counts) if count},
            'cb_weights': class_balanced_weights(counts, beta)}


def run_case(root, directory, config, device, pilot, rounds):
    torch.manual_seed(config['seed'])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    settings = config['hcfediov']
    sources, test_set, features, classes = load_datasets(root, config, pilot)
    assignments = config['assignment']
    models = [build_model(name, config['window_size'], features, len(classes))[0] for name in assignments]
    loaders = [DataLoader(source, batch_size=config['batch_sizes'][name], shuffle=True)
               for name, source in zip(assignments, sources, strict=True)]
    prototype_loaders = [DataLoader(source, batch_size=config['batch_sizes'][name])
                         for name, source in zip(assignments, sources, strict=True)]
    states = [initial_state(source, len(classes), settings['cb_beta']) for source in sources]
    # Cache the common held-out window batches on CPU for all clients/rounds.
    test_batches = list(DataLoader(test_set, batch_size=config['eval_batch_size']))
    checkpoint_dir = directory / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    latest = checkpoint_dir / 'client_models_latest.pt'
    history, prototypes = [], {}
    if latest.exists():
        saved = torch.load(latest, weights_only=True, map_location='cpu')
        if saved['config'] != config or saved['pilot'] != pilot or saved['rounds'] != rounds or saved['device'] != device:
            raise ValueError('Checkpoint run configuration mismatch')
        history, prototypes = saved['history'], saved['global_prototypes']
        if saved['round'] != len(history) or not (checkpoint_dir / f'round_{len(history):02d}.pt').is_file():
            raise ValueError('Checkpoint trajectory is incomplete')
        for model, state in zip(models, saved['client_models'], strict=True):
            model.load_state_dict(state, strict=True)
        for state, source, saved_state in zip(states, sources, saved['client_states'], strict=True):
            state.update(history=saved_state['history'], memory=saved_state['memory'],
                         memory_tensors=memory_tensors(source, saved_state['memory']), trained=saved_state['trained'])
        torch.set_rng_state(saved['torch_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    groups = {name: [i for i, item in enumerate(assignments) if item == name]
              for name in dict.fromkeys(assignments)}
    print(f'  Active Clients: {len(models)} | Train Windows: {sum(map(len, sources)):,} | Test Windows: {len(test_set):,}', flush=True)
    for round_number in range(len(history) + 1, rounds + 1):
        round_started = perf_counter()
        uploads, losses, costs = [], [], []
        for client_id, (model, loader, proto_loader, state) in enumerate(
                zip(models, loaders, prototype_loaders, states, strict=True)):
            started = perf_counter()
            try:
                upload, supports, loss, record = train_client(
                    model, loader, proto_loader, state, prototypes, config, device)
            except FloatingPointError as error:
                raise FloatingPointError(f'Round {round_number}, client {client_id} ({assignments[client_id]}): {error}') from error
            # Algorithm 1 step 4: refresh the bounded local memory after training.
            state['memory'] = refresh_memory(window_labels(sources[client_id]), settings['memory_budget'])
            state['memory_tensors'] = memory_tensors(sources[client_id], state['memory'])
            state['history'] = (state['history'] + [upload])[-2:]
            state['trained'] = True
            uploads.append((upload, supports))
            losses.append(loss)
            costs.append({'client_id': client_id, 'backbone': assignments[client_id],
                          'upload_bytes': upload_bytes(upload), **record,
                          'client_train_s': perf_counter() - started - record['prototype_extraction_s']})
        started = perf_counter()
        prototypes = aggregate_prototypes(uploads)
        server_s = perf_counter() - started
        head_metrics, proto_metrics = [], []
        for client_id, model in enumerate(models):
            started = perf_counter()
            head, proto = evaluate_client(model, test_batches, prototypes, classes, device)
            head_metrics.append(head)
            proto_metrics.append(proto)
            costs[client_id].update(download_bytes=download_bytes(prototypes), client_eval_s=perf_counter() - started)
        fleet = summarize(head_metrics, classes)
        record = {'round': round_number, 'train_loss': float(np.mean(losses)),
                  'elapsed_s': perf_counter() - round_started, 'server_aggregation_s': server_s,
                  'fleet': fleet, 'backbones': {name: summarize([head_metrics[i] for i in ids], classes)
                                               for name, ids in groups.items()},
                  'client_scores': [{key: m[key] for key in METRICS} for m in head_metrics],
                  'diagnostic_nearest_prototype': {
                      'fleet': summarize(proto_metrics, classes),
                      'backbones': {name: summarize([proto_metrics[i] for i in ids], classes)
                                    for name, ids in groups.items()},
                      'client_scores': [{key: m[key] for key in METRICS} for m in proto_metrics]},
                  'costs': costs}
        if round_number == rounds:
            record['client_confusion_matrices'] = [m['confusion_matrix'] for m in head_metrics]
            record['diagnostic_nearest_prototype']['client_confusion_matrices'] = [
                m['confusion_matrix'] for m in proto_metrics]
        history.append(record)
        atomic_checkpoint(checkpoint_dir / f'round_{round_number:02d}.pt', {
            'round': round_number, 'seed': config['seed'], 'method': 'HC-FedIoV',
            'dataset': config['dataset'], 'alpha': config['alpha'], 'class_names': classes,
            'global_prototypes': prototypes, 'eval_metrics': fleet,
        })
        atomic_checkpoint(latest, {'round': round_number, 'config': config, 'pilot': pilot, 'rounds': rounds,
                                   'device': device, 'history': history, 'global_prototypes': prototypes,
                                   'client_models': [model.state_dict() for model in models],
                                   'client_states': [{'history': s['history'], 'memory': s['memory'],
                                                      'trained': s['trained']} for s in states],
                                   'torch_rng': torch.get_rng_state(),
                                   'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None})
        levels = [cost['drift_level'] for cost in costs]
        print(f'  Round {round_number:2d}/{rounds} ({record["elapsed_s"]:.1f}s) | Loss: {record["train_loss"]:.4f} | '
              f'Acc: {fleet["accuracy"]:.2%} | Macro-F1: {fleet["macro_f1"]:.4f} | MCC: {fleet["mcc"]:.4f} | '
              f'Drift L/M/H: {"/".join(str(levels.count(level)) for level in LEVELS)}', flush=True)
    if device == 'cuda':
        atomic_json(directory / 'gpu_memory.json', {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'total_bytes': torch.cuda.get_device_properties(0).total_memory})
    atomic_json(directory / 'results.json', {'config': config, 'pilot': pilot, 'test_windows': len(test_set),
                                             'class_names': classes, 'round_history': history})
