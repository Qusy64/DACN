"""HC-FedIoV V4: HC-FedIoV V3 without the deployment EMA, with a cheaper client prototype
pass and a server-side classifier calibration.

V4 keeps the V2 training rule (scratch/hcfediov_v2 Stage 1) unchanged:

  A. Architecture-group body averaging: clients with the same backbone average their
     full model state with equal client weights every round (FedAvg inside a group;
     equal weights as in FedNH, not data-size weights).
  B. Shared normalized class anchors for every architecture: training logits are
     s * normalize(z) @ A^T with a fixed-norm anchor matrix A (128-d), initialized
     orthogonally and updated as an EMA of support-weighted normalized client
     prototypes (FedNH, Dai et al., AAAI 2023).
  C. FedNH local optimizer: SGD momentum 0.9, weight decay 1e-5, per-round learning
     rate decay 0.99 and gradient-norm clipping 10.
  D. Effective-number class-balanced cross-entropy over local classes.
  E. One small shared auxiliary model (StandardMLP) trained by every client and averaged
     over the whole fleet; a client predicts with the weighted mean of its group-model
     logits and auxiliary logits. Its prototypes also update the anchors.

It keeps the V3 changes 1 and 2 unchanged:

  1. Self-configuring auxiliary model: E is active iff the registered fleet has at least
     two architecture groups (linear logit-weight ramp for a younger auxiliary model;
     never used in this fixed-fleet benchmark).
  2. Compressed communication in both directions: symmetric INT8 model deltas with
     per-tensor top-k sparsification of tensors with >= 2 dims and error feedback on
     every client and on the server. Round 1 sends dense INT8. Prototypes, statistics,
     anchors and calibrated heads stay FP32.

V4 changes (selected on training-derived validation data, scratch/hcfediov_v2 tier 4):

  3. No deployment EMA. Every client deploys the latest decoded global models.
  4. Subsampled prototype pass. Every client still trains on all of its local windows
     every round. Only the eval-mode pass that measures class prototypes after training
     reads a class-stratified random subset: per class c with n_c windows it keeps
     max(ceil(f * n_c), min(n_c, m)) windows (f = 0.25, m = 32), so rare classes are
     measured on all their windows. The subset is redrawn every round from a generator
     seeded by (seed, round, client). The uploaded class supports are the full local
     counts n_c, so anchor and calibration weights are unchanged.
  5. Server-side classifier calibration (CCVR, Luo et al., NeurIPS 2021, with diagonal
     covariance). In the same prototype pass every client also measures, per class, the
     norm of the mean normalized feature and the diagonal feature variance, and uploads
     them with its prototypes. After aggregation the server fits one inference head
     (W, b) per model family (each architecture group and the auxiliary model): it draws
     the same number of virtual features per class from the support-weighted mixture of
     the clients' Gaussians N(norm * prototype, diag(var)), projects them to the unit
     sphere and fits s * x @ W^T + b with cross-entropy (W initialized at the anchors,
     b = 0, fixed Adam steps). The head is broadcast and deployed; local training keeps
     using the anchors, so the head never changes what clients train.

Evaluation scope: each client deploys its group model with its group's calibrated head,
fused with the auxiliary model and the auxiliary head when E is active; fleet metrics
average the client scores. The same global models on the shared anchors (V4 without
calibration), the group model alone and the auxiliary model alone are diagnostics.
Locally trained client models are evaluated once, at the final round, on the anchors.
Data loading, summaries, checkpoints and resume follow the HC-FedIoV V3 package.
"""
import copy
import json
import math
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.nn import functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader, Subset

from .backbones import build_model
from .window_generator import fit_generators, sample_batch
from .benchmark import SlidingWindowDataset, metrics_from_confusion_matrix, preprocess_trust_iov_df

METRICS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision',
           'weighted_recall', 'weighted_f1', 'micro_precision', 'micro_recall', 'micro_f1', 'mcc')
AUX = '__shared_aux__'
METHOD = 'HC-FedIoV V4'


def atomic_json(path, content):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


# --- Trust-IoV episode partition (2026-12-17) --------------------------------
# Clients own whole windows of the contiguous train stream (episodes assigned by
# the project's Dirichlet partitioner, seed 42). Maps are precomputed and checked.
TRUST_PARTITION = 'episode'


def load_episode_partition(path, full, num_clients, class_names, stride):
    """Per-client window views of `full` (a SlidingWindowDataset on the whole train stream)."""
    spec = json.loads(path.read_text(encoding='utf-8'))
    if spec.get('format') != 'episode_windows_v1' or (spec['episode_len'], spec['seed']) != (3, 42):
        raise ValueError(f'{path.name}: not an episode window map')
    if spec['classes'] != list(class_names):
        raise ValueError(f'{path.name}: classes {spec["classes"]} differ from {list(class_names)}')
    if (spec['window_size'], spec['stride'], spec['train_rows']) != (full.window_size, stride, len(full.X)):
        raise ValueError(f'{path.name}: window size, stride or train rows differ from the data')
    if not np.array_equal(full.starts, np.arange(0, len(full.X) - full.window_size + 1, stride)):
        raise ValueError('Training windows are not a regular stride over the train stream')
    clients = spec['clients']
    if set(clients) != {str(client_id) for client_id in range(num_clients)}:
        raise ValueError(f'Expected exactly client IDs 0 through {num_clients - 1}')
    views = []
    for client_id in range(num_clients):
        starts = np.asarray(clients[str(client_id)], dtype=np.int64)
        if (len(starts) == 0 or np.any(starts % stride) or np.any(np.diff(starts) <= 0)
                or starts[0] < 0 or starts[-1] > full.starts[-1]):
            raise ValueError(f'Client {client_id}: invalid window starts')
        counts = np.bincount(full.y[starts + full.window_size - 1], minlength=len(class_names)).tolist()
        if counts != spec['label_counts'][str(client_id)]:
            raise ValueError(f'Client {client_id}: window labels differ from the map')
        view = copy.copy(full)          # shares X and y; only the window starts differ
        view.starts = starts
        views.append(view)
    owned = np.concatenate([view.starts for view in views])
    if not np.array_equal(np.sort(owned), full.starts):
        raise ValueError(f'{path.name}: each training window must have exactly one owner')
    return views


def atomic_checkpoint(path, content):
    temp = path.with_suffix('.tmp')
    torch.save(content, temp)
    temp.replace(path)


def load_datasets(root, config, pilot):
    """Canonical CIC row maps and Trust behavior-only episode windows."""
    dataset = config['dataset']
    if dataset == 'ciciov':
        prefix, target = 'ciciov2024', 'specific_class'
        columns = [f'DATA_{index}' for index in range(8)]
    else:
        prefix, target = 'trust_iov', 'multiclass_attack_type'
        columns = ['Experience of Interaction', 'Frequency of Interaction',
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
        feature_frames = tuple(frame[[*columns, target]] for frame in (train, test))
        train, test = (preprocess_trust_iov_df(frame, reference_df=feature_frames[0]) for frame in feature_frames)
    encoder = LabelEncoder().fit(train[target].astype(str))
    class_names = encoder.classes_.tolist()
    expected = (['BENIGN', 'DoS', 'GAS', 'RPM', 'SPEED', 'STEERING_WHEEL'] if dataset == 'ciciov'
                else ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING'])
    if class_names != expected:
        raise ValueError(f'Unexpected training taxonomy: {class_names}')
    width = config["window_size"]
    if dataset == "trustiov":
        full = SlidingWindowDataset(train, columns, target, width, config['train_stride'], encoder)
        episode = load_episode_partition(
            root / f'data/federated_partitions/{dataset}/k100/client_windows_dirichlet_alpha_{config["alpha"]}.json',
            full, 100, class_names, config['train_stride'])
    else:
        partition = root / f'data/federated_partitions/{dataset}/k100/client_indices_dirichlet_alpha_{config["alpha"]}.json'
        indices = json.loads(partition.read_text(encoding='utf-8'))
        if set(indices) != {str(client_id) for client_id in range(100)}:
            raise ValueError('Expected exactly client IDs 0 through 99')
    sources = []
    for client_id in range(100):
        if dataset == "trustiov":
            source = episode[client_id]
        else:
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


def head_logits(model, x, head, scale):
    """Cosine logits s * normalize(z) @ W^T (+ b). `head` is the anchor matrix A or a
    calibrated (W, b) pair. The backbone's own linear head is unused."""
    features = F.normalize(model.extract_features(x), dim=1)
    if isinstance(head, tuple):
        return scale * features @ head[0].T + head[1]
    return scale * features @ head.T


def anchor_logits(model, x, anchors, scale):
    """Training logits on the shared anchors."""
    return head_logits(model, x, anchors, scale)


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


# ---------------------------------------------------------------- V3.1 self-configuring auxiliary model
def architecture_groups(registered):
    """Registered client index lists per backbone, in first-registration order."""
    return {name: [i for i, item in enumerate(registered) if item == name] for name in dict.fromkeys(registered)}


def auxiliary_active(groups, min_groups):
    """E is active iff the registered fleet has at least `min_groups` architecture groups."""
    return len(groups) >= min_groups


def fusion_weight(weight, aux_age, group_age, ramp_rounds):
    """Auxiliary logit weight for one group: full when the auxiliary model is at least as
    old as the group model, otherwise a linear ramp over `ramp_rounds` trained rounds."""
    if aux_age >= group_age:
        return weight
    return weight * min(1.0, aux_age / ramp_rounds)


# ---------------------------------------------------------------- V3.2 compressed communication
def _int8_dense(x):
    """Symmetric INT8: per-row scale for tensors with >= 2 dims, per-tensor scale otherwise."""
    if x.ndim >= 2:
        flat = x.reshape(x.shape[0], -1)
        scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
        decoded = ((flat / scale).round().clamp(-127, 127) * scale).reshape(x.shape)
        return decoded, x.numel() + 4 * x.shape[0]
    scale = x.abs().max().clamp_min(1e-12) / 127.0
    return (x / scale).round().clamp(-127, 127) * scale, x.numel() + 4


def _int8_topk(x, fraction):
    """Top-k by magnitude, INT8 values with one scale; index cost = min(bitmask, 32-bit list)."""
    flat = x.reshape(-1)
    n = flat.numel()
    k = max(1, math.ceil(fraction * n))
    idx = flat.abs().topk(k).indices
    values = flat[idx]
    scale = values.abs().max().clamp_min(1e-12) / 127.0
    decoded = torch.zeros_like(flat)
    decoded[idx] = (values / scale).round().clamp(-127, 127) * scale
    return decoded.reshape(x.shape), k + min(math.ceil(n / 8), 4 * k) + 4


def encode_delta(delta, residual, mode, fraction, sparse):
    """Decoded delta and payload bytes. `residual` (mutated) is this sender's error feedback.

    Integer buffers are sent raw. mode 'int8' is dense; 'int8_topk' sparsifies >= 2-D
    tensors once `sparse` is true and keeps smaller tensors dense INT8.
    """
    decoded, total = {}, 0
    for key, d in delta.items():
        if not d.is_floating_point():
            decoded[key] = d
            total += d.numel() * d.element_size()
            continue
        x = d.float() + residual.get(key, 0.0)
        if mode == 'int8_topk' and sparse and x.ndim >= 2:
            dec, size = _int8_topk(x, fraction)
        elif mode in ('int8', 'int8_topk'):
            dec, size = _int8_dense(x)
        else:
            raise ValueError(f'Unknown compression mode {mode}')
        residual[key] = x - dec
        decoded[key] = dec.to(d.dtype)
        total += size
    return decoded, total


def transmit(reference, target, residual, compression, round_number):
    """State the receiver holds after `target` is sent as a delta against `reference`.

    The receiver already holds `reference`. Returns (decoded state, payload bytes).
    """
    mode = compression['mode']
    if mode == 'none':
        return {k: v.clone() for k, v in target.items()}, state_bytes(target)
    delta = {k: (v - reference[k]) if v.is_floating_point() else v for k, v in target.items()}
    decoded, size = encode_delta(delta, residual, mode, compression['topk_fraction'],
                                 round_number > compression['warmup_rounds'])
    return {k: (reference[k] + decoded[k]) if v.is_floating_point() else decoded[k]
            for k, v in target.items()}, size


# ---------------------------------------------------------------- C/D. local training
def local_train(model, loader, anchors, weights, settings, round_number, device,
                generators=None, absent=None, augmentation=None, rng=None):
    """One local epoch of class-balanced cross-entropy on anchor logits (FedNH optimizer)."""
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    lr = settings['lr'] * settings['lr_decay'] ** (round_number - 1)
    optimizer = torch.optim.SGD(params, lr=lr, momentum=settings['momentum'], weight_decay=settings['weight_decay'])
    anchors, weights = anchors.to(device), weights.to(device)
    losses, steps, windows, synthetic_windows = [], 0, 0, 0
    for _ in range(settings['local_epochs']):
        for x, y in loader:
            real_count = len(y)
            if absent is not None:
                x, y = sample_batch(x, y, generators, absent, augmentation['ratio'], rng)
                synthetic_windows += len(y) - real_count
            x, y = x.to(device), y.to(device)
            singleton_norms = [m for m in model.modules() if isinstance(m, _BatchNorm)] if x.shape[0] == 1 else []
            for module in singleton_norms:
                module.eval()
            logits = anchor_logits(model, x, anchors, settings['scale'])
            for module in singleton_norms:
                module.train()
            real_labels = y[:real_count]
            loss = (weights[real_labels] * F.cross_entropy(logits[:real_count], real_labels, reduction='none')).mean()
            if len(y) > real_count:
                loss = loss + augmentation['loss_weight'] * F.cross_entropy(logits[real_count:], y[real_count:])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite HC-FedIoV V4 local loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, settings['clip_norm'])
            optimizer.step()
            losses.append(loss.detach())
            steps += 1
            windows += real_count
    del optimizer
    model.zero_grad(set_to_none=True)
    return float(torch.stack(losses).mean()), steps, windows, lr, synthetic_windows


# ---------------------------------------------------------------- V4.4 subsampled prototype pass
def prototype_subset(labels, fraction, minimum, generator):
    """Sorted window positions of a class-stratified random subset for the prototype pass.

    Per class c with n_c windows it keeps max(ceil(fraction * n_c), min(n_c, minimum)) windows.
    fraction >= 1 keeps every window.
    """
    if fraction >= 1:
        return list(range(len(labels)))
    keep = []
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        count = max(math.ceil(fraction * len(positions)), min(len(positions), minimum))
        keep.extend(positions[torch.randperm(len(positions), generator=generator)[:count].numpy()].tolist())
    return sorted(keep)


def subset_generator(seed, round_number, client_id):
    """Per-client, per-round generator of the prototype subset (independent of the training RNG)."""
    return torch.Generator().manual_seed(seed * 1_000_003 + round_number * 1009 + client_id)


@torch.no_grad()
def local_prototypes(model, loader, class_count, device):
    """Eval-mode class statistics of normalized features over `loader`.

    Returns unit-norm class means (prototypes), the measured class counts and, per class,
    the norm of the mean normalized feature and the diagonal variance (V4.5 statistics).
    """
    model.to(device).eval()
    sums = torch.zeros(class_count, model.latent_dim, device=device)
    squares = torch.zeros(class_count, model.latent_dim, device=device, dtype=torch.float64)
    counts = torch.zeros(class_count, dtype=torch.long, device=device)
    for x, y in loader:
        y = y.to(device)
        z = F.normalize(model.extract_features(x.to(device)), dim=1)
        sums.index_add_(0, y, z)
        squares.index_add_(0, y, z.double().square())
        counts.index_add_(0, y, torch.ones_like(y))
    sums, squares, counts = sums.cpu(), squares.cpu(), counts.cpu()
    prototypes, measured, stats = {}, {}, {'norm': {}, 'var': {}}
    for label, count in enumerate(counts.tolist()):
        if not count:
            continue
        mean = sums[label] / count
        prototypes[label] = F.normalize(sums[label], dim=0)
        measured[label] = count
        stats['norm'][label] = mean.norm()
        stats['var'][label] = (squares[label] / count - mean.double().square()).clamp_min(0.0).float()
    values = [*prototypes.values(), *stats['norm'].values(), *stats['var'].values()]
    if not all(bool(torch.isfinite(value).all()) for value in values):
        raise FloatingPointError('Nonfinite HC-FedIoV V4 prototype statistics')
    return prototypes, measured, stats


def prototype_bytes(prototypes):
    # Per class: raw FP32 vector, a uint32 class ID and a uint32 class support.
    return sum(vector.numel() * vector.element_size() + 8 for vector in prototypes.values())


def statistics_bytes(stats):
    # Per class: FP32 diagonal variance and the FP32 norm of the mean normalized feature.
    return sum(var.numel() * 4 + 4 for var in stats['var'].values())


def head_bytes(head):
    weight, bias = head
    return weight.numel() * weight.element_size() + bias.numel() * bias.element_size()


# ---------------------------------------------------------------- V4.5 server-side calibration
def calibrate_head(anchors, entries, settings, generator):
    """Calibrated inference head (W, b) of one model family from client class statistics.

    entries: per client (prototypes, supports, stats). For each class with support, draws
    `samples_per_class` virtual features from the support-weighted mixture of the clients'
    Gaussians N(norm * prototype, diag(var)), projects them to the unit sphere and fits
    s * x @ W^T + b with cross-entropy (W initialized at the anchors, b = 0, Adam).
    Training never uses this head.
    """
    calibration = settings['calibration']
    class_count = anchors.shape[0]
    xs, ys = [], []
    for label in range(class_count):
        rows = [(float(n[label]), p[label] * s['norm'][label], s['var'][label])
                for p, n, s in entries if label in p and n[label] > 0]
        if not rows:
            continue
        pick = torch.multinomial(torch.tensor([row[0] for row in rows]), calibration['samples_per_class'],
                                 replacement=True, generator=generator)
        mean = torch.stack([row[1] for row in rows])[pick]
        std = torch.stack([row[2] for row in rows]).sqrt()[pick]
        xs.append(F.normalize(mean + std * torch.randn(mean.shape, generator=generator), dim=1))
        ys.append(torch.full((len(pick),), label, dtype=torch.long))
    weight, bias = anchors.clone(), torch.zeros(class_count)
    if not xs:
        return weight, bias
    x, y = torch.cat(xs), torch.cat(ys)
    weight.requires_grad_(True)
    bias.requires_grad_(True)
    optimizer = torch.optim.Adam([weight, bias], lr=calibration['lr'])
    with torch.enable_grad():
        for _ in range(calibration['steps']):
            loss = F.cross_entropy(settings['scale'] * x @ weight.T + bias, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    weight, bias = weight.detach(), bias.detach()
    if not (bool(torch.isfinite(weight).all()) and bool(torch.isfinite(bias).all())):
        raise FloatingPointError('Nonfinite HC-FedIoV V4 calibrated head')
    return weight, bias


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(members, batches, scale, classes, device):
    """Metrics of the weighted logits of `members` [(model, head, weight), ...] and their CE."""
    for model, _, _ in members:
        model.to(device).eval()  # Device transfers stay outside per-batch work.
    members = [(model, tuple(t.to(device) for t in head) if isinstance(head, tuple) else head.to(device), weight)
               for model, head, weight in members]
    size = len(classes)
    cm = torch.zeros(size ** 2, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), device=device)
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        logits = sum(weight * head_logits(model, x, head, scale) for model, head, weight in members)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('Nonfinite HC-FedIoV V4 inference output')
        loss_sum += F.cross_entropy(logits, y)
        cm += torch.bincount(y * size + logits.argmax(dim=1), minlength=cm.numel())
    for model, _, _ in members:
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


def fused_scope(models, heads, use_aux, weights, groups, assignments, test_batches, scale, classes, device):
    """Per-group metrics of group models fused with the auxiliary model (or alone).

    heads: inference head per model family (the anchors, or calibrated (W, b) pairs).
    """
    per_group = {}
    for name in groups:
        w = weights.get(name, 0.0) if use_aux else 0.0
        members = [(models[name], heads[name], 1.0 - w)] + ([(models[AUX], heads[AUX], w)] if use_aux and w > 0 else [])
        per_group[name] = evaluate(members, test_batches, scale, classes, device)
    return per_group, scoped([per_group[name] for name in assignments], groups, classes)


# ---------------------------------------------------------------- mixed-fleet run
def run_case(root, directory, config, device, pilot, rounds):
    settings = config['hcfediov_v4']
    compression, proto_pass = settings['compression'], settings['prototype_pass']
    torch.manual_seed(config['seed'])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    sources, test_set, features, classes = load_datasets(root, config, pilot)
    assignments = config['assignment']  # The registered fleet: one backbone per client.
    groups = architecture_groups(assignments)
    aux_name = settings['shared_aux'] if auxiliary_active(groups, settings['aux_min_groups']) else None
    # One shared initialization per architecture group, then the auxiliary model.
    templates = {name: build_model(name, config['window_size'], features, len(classes))[0] for name in groups}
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
    labels = [window_labels(source) for source in sources]
    full_supports = [{c: int(n) for c, n in enumerate(np.bincount(y, minlength=len(classes))) if n} for y in labels]
    weights = [class_balanced_weights(np.bincount(y, minlength=len(classes)), settings['cb_beta']) for y in labels]
    augmentation = config['augmentation']
    generators, generator_setup = None, None
    absent_classes = [None] * len(assignments)
    if augmentation['enabled']:
        generators, generator_setup = fit_generators(sources, len(classes), augmentation)
        for client_id, supports in enumerate(full_supports):
            missing = sorted(set(range(len(classes))) - set(supports))
            if missing:
                absent_classes[client_id] = torch.tensor(missing, dtype=torch.long)
        print(f'  Generator setup: {generator_setup}', flush=True)
    test_batches = list(DataLoader(test_set, batch_size=config['eval_batch_size']))
    calibration_generator = torch.Generator().manual_seed(config['seed'] + settings['calibration']['seed_offset'])
    checkpoint_dir = directory / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    latest = checkpoint_dir / 'server_state_latest.pt'
    residual_path = checkpoint_dir / 'client_residuals_latest.pt'
    history, ages = [], {name: 0 for name in server}
    server_residuals, client_residuals = {}, [{} for _ in assignments]
    if latest.exists():
        saved = torch.load(latest, weights_only=True, map_location='cpu')
        if saved['config'] != config or saved['pilot'] != pilot or saved['rounds'] != rounds or saved['device'] != device:
            raise ValueError('Checkpoint run configuration mismatch')
        history, server, anchors = saved['history'], saved['server_states'], saved['anchors']
        ages, server_residuals = saved['ages'], saved['server_residuals']
        if saved['round'] != len(history) or not (checkpoint_dir / f'round_{len(history):02d}.pt').is_file():
            raise ValueError('Checkpoint trajectory is incomplete')
        if len(history) < rounds:
            if not residual_path.is_file():
                raise ValueError('Client error-feedback memory is missing for an unfinished case')
            residuals = torch.load(residual_path, weights_only=True, map_location='cpu')
            if residuals['round'] != len(history):
                raise ValueError('Client error-feedback memory belongs to another round')
            client_residuals = residuals['clients']
        torch.set_rng_state(saved['torch_rng'])
        calibration_generator.set_state(saved['calibration_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    print(f'  Active Clients: {len(assignments)} | Groups: {len(groups)} | Shared aux: {aux_name} | '
          f'Compression: {compression["mode"]} (top-k {compression["topk_fraction"]}) | '
          f'Prototype pass: {proto_pass["fraction"]} (min {proto_pass["min_per_class"]}/class) | '
          f'Server calibration: {settings["calibration"]["samples_per_class"]}/class, '
          f'{settings["calibration"]["steps"]} steps | '
          f'Train Windows: {sum(map(len, sources)):,} | Test Windows: {len(test_set):,}', flush=True)
    anchor_bytes = anchors.numel() * anchors.element_size()
    for round_number in range(len(history) + 1, rounds + 1):
        round_started = perf_counter()
        final = round_number == rounds
        uploads, losses, costs, private_metrics = [], [], [], []
        new_states, family_stats = {name: [] for name in server}, {name: [] for name in server}
        for client_id, name in enumerate(assignments):
            members = [(name, loaders[client_id])] + ([(AUX, aux_loaders[client_id])] if aux_name else [])
            subset = prototype_subset(labels[client_id], proto_pass['fraction'], proto_pass['min_per_class'],
                                      subset_generator(config['seed'], round_number, client_id))
            source = sources[client_id]
            prototype_loader = DataLoader(source if len(subset) == len(source) else Subset(source, subset),
                                          batch_size=config['batch_sizes'][name])
            record = {'client_id': client_id, 'backbone': name, 'upload_bytes': 0, 'upload_model_bytes': 0,
                      'upload_prototype_bytes': 0, 'upload_statistics_bytes': 0, 'upload_fp32_model_bytes': 0,
                      'local_steps': 0, 'train_windows': 0, 'synthetic_windows': 0, 'prototype_windows': 0, 'client_local_training_s': 0.0,
                      'client_prototype_pass_s': 0.0, 'client_compression_s': 0.0}
            trained = []
            for key, loader in members:
                model = templates[key]
                model.load_state_dict(server[key])
                try:
                    started = perf_counter()
                    rng = None
                    if absent_classes[client_id] is not None:
                        rng = torch.Generator().manual_seed(
                            config['seed'] * 1000003 + round_number * 1009 + 2 * client_id + int(key == AUX))
                    loss, steps, windows, lr, synthetic = local_train(
                        model, loader, anchors, weights[client_id], settings, round_number, device,
                        generators, absent_classes[client_id], augmentation, rng)
                    record['client_local_training_s'] += perf_counter() - started
                    started = perf_counter()
                    prototypes, measured, stats = local_prototypes(model, prototype_loader, len(classes), device)
                    record['client_prototype_pass_s'] += perf_counter() - started
                except FloatingPointError as error:
                    raise FloatingPointError(f'Round {round_number}, client {client_id} ({name}/{key}): {error}') from error
                model.cpu()
                # Uploaded supports are the full local class counts, not the measured subset sizes.
                supports = {label: full_supports[client_id][label] for label in prototypes}
                started = perf_counter()
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                received, size = transmit(server[key], state, client_residuals[client_id].setdefault(key, {}),
                                          compression, round_number)
                record['client_compression_s'] += perf_counter() - started
                new_states[key].append(received)
                uploads.append((prototypes, supports))
                family_stats[key].append((prototypes, supports, stats))
                record['upload_model_bytes'] += size
                record['upload_prototype_bytes'] += prototype_bytes(prototypes)
                record['upload_statistics_bytes'] += statistics_bytes(stats)
                record['upload_fp32_model_bytes'] += state_bytes(state)
                record['local_steps'] += steps
                record['train_windows'] += windows
                record['synthetic_windows'] += synthetic
                record['prototype_windows'] += sum(measured.values())
                record['lr'] = lr
                if key == name:
                    losses.append(loss)
                if final:
                    trained.append((copy.deepcopy(model), anchors, 1.0 / len(members)))
            record['upload_bytes'] = (record['upload_model_bytes'] + record['upload_prototype_bytes']
                                      + record['upload_statistics_bytes'])
            # Client cost: local training, prototype pass and compression (diagnostic evaluation excluded).
            record['client_train_s'] = (record['client_local_training_s'] + record['client_prototype_pass_s']
                                        + record['client_compression_s'])
            if final:
                # Diagnostic scope: this client's locally trained models before aggregation, on the anchors.
                private_metrics.append(evaluate(trained, test_batches, settings['scale'], classes, device))
                del trained
            costs.append(record)
        started = perf_counter()
        download = {}
        for key, states in new_states.items():
            server[key], download[key] = transmit(server[key], average_states(states),
                                                  server_residuals.setdefault(key, {}), compression, round_number)
            ages[key] += 1
        anchors = update_anchors(anchors, uploads, settings['rho'])
        server_s = perf_counter() - started
        started = perf_counter()
        heads = {key: calibrate_head(anchors, entries, settings, calibration_generator)
                 for key, entries in family_stats.items()}
        calibration_s = perf_counter() - started
        started = perf_counter()
        fusion = {name: fusion_weight(settings['aux_weight'], ages[AUX], ages[name], settings['aux_ramp_rounds'])
                  for name in groups} if aux_name else {}
        for key in server:
            templates[key].load_state_dict(server[key])
        args = (groups, assignments, test_batches, settings['scale'], classes, device)
        deployed, headline = fused_scope(templates, heads, bool(aux_name), fusion, *args)
        anchor_heads = {key: anchors for key in server}
        record = {'round': round_number, 'train_loss': float(np.mean(losses)), 'server_aggregation_s': server_s,
                  'server_calibration_s': calibration_s, 'aux_active': bool(aux_name),
                  'aux_fusion_weights': fusion, **headline,
                  'diagnostic_anchor_head': fused_scope(templates, anchor_heads, bool(aux_name), fusion, *args)[1]}
        if aux_name:
            record['diagnostic_group_model_only'] = fused_scope(templates, heads, False, {}, *args)[1]
            aux_only = evaluate([(templates[AUX], heads[AUX], 1.0)], test_batches, settings['scale'], classes, device)
            record['diagnostic_shared_aux_only'] = summarize([aux_only], classes)
        if final:
            record['diagnostic_private_local'] = scoped(private_metrics, groups, classes)
            record['client_confusion_matrices'] = [deployed[name]['confusion_matrix'] for name in assignments]
        for cost in costs:
            name = cost['backbone']
            families = [name] + ([AUX] if aux_name else [])
            cost['download_model_bytes'] = sum(download[key] for key in families)
            cost['download_head_bytes'] = sum(head_bytes(heads[key]) for key in families)
            cost['download_bytes'] = cost['download_model_bytes'] + cost['download_head_bytes'] + anchor_bytes
            cost['download_fp32_model_bytes'] = sum(state_bytes(server[key]) for key in families)
        record['upload_bytes_mean'] = float(np.mean([c['upload_bytes'] for c in costs]))
        record['download_bytes_mean'] = float(np.mean([c['download_bytes'] for c in costs]))
        for key in ('client_train_s', 'client_local_training_s', 'client_prototype_pass_s', 'client_compression_s'):
            record[f'{key}_mean'] = float(np.mean([c[key] for c in costs]))
        record['evaluation_s'] = perf_counter() - started
        record['elapsed_s'] = perf_counter() - round_started
        record['costs'] = costs
        history.append(record)
        atomic_checkpoint(checkpoint_dir / f'round_{round_number:02d}.pt', {
            'round': round_number, 'seed': config['seed'], 'method': METHOD,
            'dataset': config['dataset'], 'alpha': config['alpha'], 'class_names': classes,
            'anchors': anchors, 'server_states': server, 'calibrated_heads': heads,
            'aux_fusion_weights': fusion, 'eval_metrics': record['fleet'],
        })
        atomic_checkpoint(residual_path, {'round': round_number, 'clients': client_residuals})
        atomic_checkpoint(latest, {'round': round_number, 'config': config, 'pilot': pilot, 'rounds': rounds,
                                   'device': device, 'history': history, 'anchors': anchors, 'server_states': server,
                                   'calibrated_heads': heads, 'ages': ages, 'server_residuals': server_residuals,
                                   'torch_rng': torch.get_rng_state(), 'calibration_rng': calibration_generator.get_state(),
                                   'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None})
        fleet = record['fleet']
        extra = f' | Anchor-head F1: {record["diagnostic_anchor_head"]["fleet"]["macro_f1"]:.4f}' + (
            f' | Group-only F1: {record["diagnostic_group_model_only"]["fleet"]["macro_f1"]:.4f}'
            f' | Aux-only F1: {record["diagnostic_shared_aux_only"]["macro_f1"]:.4f}' if aux_name else '')
        print(f'  Round {round_number:2d}/{rounds} ({record["elapsed_s"]:.1f}s) | Loss: {record["train_loss"]:.4f} | '
              f'Acc: {fleet["accuracy"]:.2%} | Macro-F1: {fleet["macro_f1"]:.4f} | MCC: {fleet["mcc"]:.4f}{extra} | '
              f'Up {record["upload_bytes_mean"] / 1e6:.3f} MB | Down {record["download_bytes_mean"] / 1e6:.3f} MB | '
              f'Client {record["client_train_s_mean"]:.2f}s | Calibration {calibration_s:.2f}s', flush=True)
    if device == 'cuda':
        atomic_json(directory / 'gpu_memory.json', {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'total_bytes': torch.cuda.get_device_properties(0).total_memory})
    atomic_json(directory / 'results.json', {'config': config, 'pilot': pilot, 'test_windows': len(test_set),
                                             'class_names': classes, 'round_history': history,
                                             'generator_setup': generator_setup})
    # Error-feedback memory is only needed to resume an unfinished case (about 100 model copies).
    residual_path.unlink(missing_ok=True)
