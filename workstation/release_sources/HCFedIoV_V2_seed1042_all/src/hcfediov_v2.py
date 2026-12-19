"""HC-FedIoV V2: architecture-group body averaging on shared normalized class anchors.

V2 keeps the HC-FedIoV goal (one federated IDS for heterogeneous vehicle ECUs under
missing-class, small-shard client data) and replaces the V1 private-model training
rule, which collapsed under strong label skew, with mechanisms selected on
training-derived validation data (scratch/hcfediov_v2, Stage 1):

  A. Architecture-group body averaging: clients with the same backbone average their
     full model state with equal client weights every round (FedAvg within a group).
  B. Shared normalized class anchors for every architecture: logits are
     s * normalize(z) @ A^T with a fixed-norm anchor matrix A (128-d), initialized
     orthogonally and updated as an EMA of support-weighted normalized client
     prototypes (FedNH, Dai et al., AAAI 2023).
  C. FedNH local optimizer: SGD momentum 0.9, weight decay 1e-5, per-round learning
     rate decay 0.99 and gradient-norm clipping 10.
  D. Effective-number class-balanced cross-entropy over local classes (V1 Section 3.5).
  E. Mixed fleets only: one small shared auxiliary model (StandardMLP) trained by every
     client and averaged over the whole fleet, so knowledge reaches architecture groups
     whose clients lack a class (adapted from the shared-model idea of FedKD/FedMRL).
     A client predicts with the mean of its group-model logits and auxiliary logits.

Replay, distillation, the drift controller and FedRS were ablated in Stage 1 and are
not part of V2. Evaluation scope: each client deploys its group model (fused with the
auxiliary model in mixed fleets) after server aggregation; fleet metrics average the
client scores. Locally fine-tuned client models are evaluated once, at the final round,
as a separate diagnostic. Data loading, summaries, checkpoints and resume follow the
HC-FedIoV V1 mixed-fleet package.
"""
import copy
import json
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

METRICS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision',
           'weighted_recall', 'weighted_f1', 'micro_precision', 'micro_recall', 'micro_f1', 'mcc')
AUX = '__shared_aux__'


def atomic_json(path, content):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def atomic_checkpoint(path, content):
    temp = path.with_suffix('.tmp')
    torch.save(content, temp)
    temp.replace(path)


def load_datasets(root, config, pilot):
    """Canonical preprocessing and K=100 client windows (identical to the V1 package)."""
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


# ---------------------------------------------------------------- D. class balance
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


# ---------------------------------------------------------------- B. shared anchors
def orthogonal_anchors(class_count, dim, seed):
    """Deterministic unit-norm, mutually orthogonal class anchors (rows), seeded."""
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(dim, class_count, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(gaussian)
    return (q * torch.sign(torch.diagonal(r))).T.contiguous().float()


def anchor_logits(model, x, anchors, scale):
    """Cosine logits s * normalize(z) @ A^T. The backbone's own linear head is unused."""
    features = F.normalize(model.extract_features(x), dim=1)
    return scale * features @ anchors.T


def update_anchors(anchors, uploads, rho):
    """A <- normalize(rho*A + (1-rho)*normalize(sum_i n_ic p_ic / sum_i n_ic)) per class.

    Classes without support in this round keep their anchor.
    """
    total = torch.zeros_like(anchors)
    support = torch.zeros(anchors.shape[0])
    for prototypes, counts in uploads:
        for label, vector in prototypes.items():
            total[label] += counts[label] * vector
            support[label] += counts[label]
    seen = support > 0
    total[seen] = F.normalize(total[seen] / support[seen, None], dim=1)
    updated = anchors.clone()
    updated[seen] = F.normalize(rho * anchors[seen] + (1.0 - rho) * total[seen], dim=1)
    return updated


# ---------------------------------------------------------------- A/E. averaging
def average_states(states):
    """Equal-client mean of model states; integer buffers are rounded back."""
    out = {}
    for key, first in states[0].items():
        stacked = torch.stack([state[key].double() for state in states]).mean(dim=0)
        out[key] = (stacked.round() if not first.is_floating_point() else stacked).to(first.dtype)
    return out


def state_bytes(state):
    return sum(tensor.numel() * tensor.element_size() for tensor in state.values())


# ---------------------------------------------------------------- C/D. local training
def local_train(model, loader, anchors, weights, settings, round_number, device):
    """One local epoch of class-balanced cross-entropy on anchor logits (FedNH optimizer)."""
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    lr = settings['lr'] * settings['lr_decay'] ** (round_number - 1)
    optimizer = torch.optim.SGD(params, lr=lr, momentum=settings['momentum'], weight_decay=settings['weight_decay'])
    anchors, weights = anchors.to(device), weights.to(device)
    losses, steps, windows = [], 0, 0
    for _ in range(settings['local_epochs']):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            singleton_norms = [m for m in model.modules() if isinstance(m, _BatchNorm)] if x.shape[0] == 1 else []
            for module in singleton_norms:
                module.eval()
            logits = anchor_logits(model, x, anchors, settings['scale'])
            for module in singleton_norms:
                module.train()
            loss = (weights[y] * F.cross_entropy(logits, y, reduction='none')).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite HC-FedIoV V2 local loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, settings['clip_norm'])
            optimizer.step()
            losses.append(loss.detach())
            steps += 1
            windows += x.shape[0]
    del optimizer
    model.zero_grad(set_to_none=True)
    return float(torch.stack(losses).mean()), steps, windows, lr


@torch.no_grad()
def local_prototypes(model, loader, class_count, device):
    """Unit-norm class means of normalized features and class supports (eval mode)."""
    model.to(device).eval()
    sums = torch.zeros(class_count, model.latent_dim, device=device)
    counts = torch.zeros(class_count, dtype=torch.long, device=device)
    for x, y in loader:
        y = y.to(device)
        sums.index_add_(0, y, F.normalize(model.extract_features(x.to(device)), dim=1))
        counts.index_add_(0, y, torch.ones_like(y))
    sums, counts = sums.cpu(), counts.cpu()
    prototypes = {label: F.normalize(sums[label], dim=0) for label, count in enumerate(counts.tolist()) if count}
    if not all(bool(torch.isfinite(value).all()) for value in prototypes.values()):
        raise FloatingPointError('Nonfinite HC-FedIoV V2 prototype')
    return prototypes, {label: count for label, count in enumerate(counts.tolist()) if count}


def prototype_bytes(prototypes):
    # Per class: raw FP32 vector, a uint32 class ID and a uint32 class support.
    return sum(vector.numel() * vector.element_size() + 8 for vector in prototypes.values())


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(members, batches, anchors, scale, classes, device):
    """Metrics of the mean anchor logits of `members` [(model, weight), ...] and their CE."""
    for model, _ in members:
        model.to(device).eval()  # Device transfers stay outside per-batch work.
    anchors = anchors.to(device)
    size = len(classes)
    cm = torch.zeros(size ** 2, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), device=device)
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        logits = sum(weight * anchor_logits(model, x, anchors, scale) for model, weight in members)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('Nonfinite HC-FedIoV V2 inference output')
        loss_sum += F.cross_entropy(logits, y)
        cm += torch.bincount(y * size + logits.argmax(dim=1), minlength=cm.numel())
    for model, _ in members:
        model.cpu()
    metrics = metrics_from_confusion_matrix(cm.view(size, size).cpu(), classes)
    metrics['loss'] = float(loss_sum) / max(1, len(batches))
    return metrics


def summarize(client_metrics, classes):
    avg_cm = np.mean([client['confusion_matrix'] for client in client_metrics], axis=0)
    summary = {key: float(np.mean([client[key] for client in client_metrics])) for key in METRICS}
    summary['client_count'] = len(client_metrics)
    summary['confusion_matrix'] = avg_cm.tolist()
    summary['per_class'] = {label: {key: float(np.mean([client['per_class'][label][key]
                                                      for client in client_metrics]))
                                   for key in client_metrics[0]['per_class'][label]} for label in classes}
    return summary


def scoped(per_client, groups, classes):
    """Fleet and per-backbone summaries of one prediction scope (client-indexed metrics)."""
    return {'fleet': summarize(per_client, classes),
            'backbones': {name: summarize([per_client[i] for i in ids], classes) for name, ids in groups.items()},
            'client_scores': [{key: m[key] for key in METRICS} for m in per_client]}


# ---------------------------------------------------------------- mixed-fleet run
def run_case(root, directory, config, device, pilot, rounds):
    settings = config['hcfediov_v2']
    torch.manual_seed(config['seed'])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    sources, test_set, features, classes = load_datasets(root, config, pilot)
    assignments = config['assignment']
    groups = {name: [i for i, item in enumerate(assignments) if item == name] for name in dict.fromkeys(assignments)}
    # One shared initialization per architecture group, then the auxiliary model.
    templates = {name: build_model(name, config['window_size'], features, len(classes))[0] for name in groups}
    aux_name = settings['shared_aux']
    if aux_name:
        templates[AUX] = build_model(aux_name, config['window_size'], features, len(classes))[0]
    server = {name: copy.deepcopy(model.state_dict()) for name, model in templates.items()}
    anchors = orthogonal_anchors(len(classes), settings['feature_dim'], config['seed'])
    if any(model.latent_dim != settings['feature_dim'] for model in templates.values()):
        raise ValueError('Every backbone must expose the configured anchor dimension')
    loaders = [DataLoader(source, batch_size=config['batch_sizes'][name], shuffle=True)
               for name, source in zip(assignments, sources, strict=True)]
    aux_loaders = [DataLoader(source, batch_size=config['batch_sizes'][aux_name], shuffle=True)
                   for source in sources] if aux_name else None
    prototype_loaders = [DataLoader(source, batch_size=config['batch_sizes'][name])
                         for name, source in zip(assignments, sources, strict=True)]
    weights = [class_balanced_weights(np.bincount(window_labels(source), minlength=len(classes)), settings['cb_beta'])
               for source in sources]
    test_batches = list(DataLoader(test_set, batch_size=config['eval_batch_size']))
    checkpoint_dir = directory / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    latest = checkpoint_dir / 'server_state_latest.pt'
    history = []
    if latest.exists():
        saved = torch.load(latest, weights_only=True, map_location='cpu')
        if saved['config'] != config or saved['pilot'] != pilot or saved['rounds'] != rounds or saved['device'] != device:
            raise ValueError('Checkpoint run configuration mismatch')
        history, server, anchors = saved['history'], saved['server_states'], saved['anchors']
        if saved['round'] != len(history) or not (checkpoint_dir / f'round_{len(history):02d}.pt').is_file():
            raise ValueError('Checkpoint trajectory is incomplete')
        torch.set_rng_state(saved['torch_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    print(f'  Active Clients: {len(assignments)} | Groups: {len(groups)} | Shared aux: {aux_name} | '
          f'Train Windows: {sum(map(len, sources)):,} | Test Windows: {len(test_set):,}', flush=True)
    for round_number in range(len(history) + 1, rounds + 1):
        round_started = perf_counter()
        final = round_number == rounds
        uploads, losses, costs, new_states, private_metrics = [], [], [], {name: [] for name in server}, []
        for client_id, name in enumerate(assignments):
            started = perf_counter()
            members = [(name, loaders[client_id])] + ([(AUX, aux_loaders[client_id])] if aux_name else [])
            record = {'client_id': client_id, 'backbone': name, 'upload_bytes': 0, 'local_steps': 0, 'train_windows': 0}
            trained = []
            for key, loader in members:
                model = templates[key]
                model.load_state_dict(server[key])
                try:
                    loss, steps, windows, lr = local_train(model, loader, anchors, weights[client_id], settings,
                                                           round_number, device)
                    prototypes, supports = local_prototypes(model, prototype_loaders[client_id], len(classes), device)
                except FloatingPointError as error:
                    raise FloatingPointError(f'Round {round_number}, client {client_id} ({name}/{key}): {error}') from error
                model.cpu()
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                new_states[key].append(state)
                uploads.append((prototypes, supports))
                record['upload_bytes'] += state_bytes(state) + prototype_bytes(prototypes)
                record['local_steps'] += steps
                record['train_windows'] += windows
                record['lr'] = lr
                if key == name:
                    losses.append(loss)
                if final:
                    trained.append((copy.deepcopy(model), 1.0 / len(members)))
            if final:
                # Diagnostic scope: this client's locally fine-tuned models before aggregation.
                private_metrics.append(evaluate(trained, test_batches, anchors, settings['scale'], classes, device))
                del trained
            record['client_train_s'] = perf_counter() - started
            costs.append(record)
        started = perf_counter()
        server = {key: average_states(states) for key, states in new_states.items()}
        anchors = update_anchors(anchors, uploads, settings['rho'])
        server_s = perf_counter() - started
        started = perf_counter()
        for key, model in templates.items():
            model.load_state_dict(server[key])
        aux_member = [(templates[AUX], settings['aux_weight'])] if aux_name else []
        group_weight = 1.0 - settings['aux_weight'] if aux_name else 1.0
        deployed = {name: evaluate([(templates[name], group_weight)] + aux_member, test_batches, anchors,
                                   settings['scale'], classes, device) for name in groups}
        record = {'round': round_number, 'train_loss': float(np.mean(losses)), 'server_aggregation_s': server_s,
                  **scoped([deployed[name] for name in assignments], groups, classes)}
        if aux_name:
            group_only = {name: evaluate([(templates[name], 1.0)], test_batches, anchors, settings['scale'],
                                         classes, device) for name in groups}
            aux_only = evaluate([(templates[AUX], 1.0)], test_batches, anchors, settings['scale'], classes, device)
            record['diagnostic_group_model_only'] = scoped([group_only[name] for name in assignments], groups, classes)
            record['diagnostic_shared_aux_only'] = summarize([aux_only], classes)
        if final:
            record['diagnostic_private_local'] = scoped(private_metrics, groups, classes)
            record['client_confusion_matrices'] = [deployed[name]['confusion_matrix'] for name in assignments]
        download = (state_bytes(server[AUX]) if aux_name else 0) + anchors.numel() * anchors.element_size()
        for cost in costs:
            cost['download_bytes'] = download + state_bytes(server[cost['backbone']])
        record['evaluation_s'] = perf_counter() - started
        record['elapsed_s'] = perf_counter() - round_started
        record['costs'] = costs
        history.append(record)
        atomic_checkpoint(checkpoint_dir / f'round_{round_number:02d}.pt', {
            'round': round_number, 'seed': config['seed'], 'method': 'HC-FedIoV V2',
            'dataset': config['dataset'], 'alpha': config['alpha'], 'class_names': classes,
            'anchors': anchors, 'server_states': server, 'eval_metrics': record['fleet'],
        })
        atomic_checkpoint(latest, {'round': round_number, 'config': config, 'pilot': pilot, 'rounds': rounds,
                                   'device': device, 'history': history, 'anchors': anchors, 'server_states': server,
                                   'torch_rng': torch.get_rng_state(),
                                   'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None})
        fleet = record['fleet']
        extra = (f' | Group-only F1: {record["diagnostic_group_model_only"]["fleet"]["macro_f1"]:.4f}'
                 f' | Aux-only F1: {record["diagnostic_shared_aux_only"]["macro_f1"]:.4f}') if aux_name else ''
        print(f'  Round {round_number:2d}/{rounds} ({record["elapsed_s"]:.1f}s) | Loss: {record["train_loss"]:.4f} | '
              f'Acc: {fleet["accuracy"]:.2%} | Macro-F1: {fleet["macro_f1"]:.4f} | MCC: {fleet["mcc"]:.4f}{extra}',
              flush=True)
    if device == 'cuda':
        atomic_json(directory / 'gpu_memory.json', {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'total_bytes': torch.cuda.get_device_properties(0).total_memory})
    atomic_json(directory / 'results.json', {'config': config, 'pilot': pilot, 'test_windows': len(test_set),
                                             'class_names': classes, 'round_history': history})
