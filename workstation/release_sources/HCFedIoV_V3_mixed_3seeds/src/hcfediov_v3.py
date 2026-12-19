"""HC-FedIoV V3: HC-FedIoV V2 with self-configuring auxiliary model, compressed
communication and a deployment EMA.

V3 keeps the V2 training rule (scratch/hcfediov_v2 Stage 1) unchanged:

  A. Architecture-group body averaging: clients with the same backbone average their
     full model state with equal client weights every round (FedAvg inside a group;
     equal weights as in FedNH, not data-size weights).
  B. Shared normalized class anchors for every architecture: logits are
     s * normalize(z) @ A^T with a fixed-norm anchor matrix A (128-d), initialized
     orthogonally and updated as an EMA of support-weighted normalized client
     prototypes (FedNH, Dai et al., AAAI 2023).
  C. FedNH local optimizer: SGD momentum 0.9, weight decay 1e-5, per-round learning
     rate decay 0.99 and gradient-norm clipping 10.
  D. Effective-number class-balanced cross-entropy over local classes.
  E. One small shared auxiliary model (StandardMLP) trained by every client and averaged
     over the whole fleet; a client predicts with the weighted mean of its group-model
     logits and auxiliary logits. Its prototypes also update the anchors.

V3 changes (selected on training-derived validation data, scratch/hcfediov_v2 tiers 1-2):

  1. Self-configuring auxiliary model. The server knows every registered client's
     backbone (it must, to send group models). E is active iff the registered fleet has
     at least two architecture groups; with one group there is no cross-group gap to
     bridge, and validation showed the auxiliary model harms a homogeneous fleet through
     the shared anchors. If the auxiliary model is younger than a client's group model
     (a fleet that becomes mixed during deployment), its logit weight ramps linearly to
     the configured weight. In this fixed-fleet benchmark every model has the same age,
     so the ramp is never used.
  2. Compressed communication in both directions. Model deltas are sent as symmetric
     INT8 values with per-tensor top-k sparsification of tensors with >= 2 dims, with
     error feedback on every client and on the server (Seide et al. 2014; Stich et al.,
     NeurIPS 2018; Karimireddy et al., ICML 2019; Sattler et al., IEEE TNNLS 2020).
     Round 1 sends dense INT8. Prototypes and anchors stay FP32.
  3. Deployment EMA. Every client keeps an exponential moving average of the global
     states it receives and deploys it. It is computable locally, so it costs no
     communication. Training always starts from the raw (decoded) global state.

Evaluation scope: each client deploys the EMA of its group model, fused with the EMA of
the auxiliary model when E is active, on the current anchors; fleet metrics average the
client scores. The raw fused model, the group model alone and the auxiliary model alone
are diagnostics. Locally trained client models are evaluated once, at the final round.
Data loading, summaries, checkpoints and resume follow the HC-FedIoV V2 package.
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
from .benchmark import SlidingWindowDataset, metrics_from_confusion_matrix, preprocess_trust_iov_df

METRICS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision',
           'weighted_recall', 'weighted_f1', 'micro_precision', 'micro_recall', 'micro_f1', 'mcc')
AUX = '__shared_aux__'
METHOD = 'HC-FedIoV V3'


def atomic_json(path, content):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def atomic_checkpoint(path, content):
    temp = path.with_suffix('.tmp')
    torch.save(content, temp)
    temp.replace(path)


def load_datasets(root, config, pilot):
    """Canonical preprocessing and K=100 client windows (identical to the V2 package)."""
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


# ---------------------------------------------------------------- V3.3 deployment EMA
def ema_update(ema, state, decay):
    """Deployment EMA of received global states; integer buffers follow the latest state."""
    if ema is None or decay == 0:
        return {k: v.clone() for k, v in state.items()}
    return {k: (decay * ema[k] + (1 - decay) * v) if v.is_floating_point() else v.clone() for k, v in state.items()}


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
                raise FloatingPointError('Nonfinite HC-FedIoV V3 local loss')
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
        raise FloatingPointError('Nonfinite HC-FedIoV V3 prototype')
    return prototypes, {label: count for label, count in enumerate(counts.tolist()) if count}


def prototype_bytes(prototypes):
    # Per class: raw FP32 vector, a uint32 class ID and a uint32 class support.
    return sum(vector.numel() * vector.element_size() + 8 for vector in prototypes.values())


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(members, batches, anchors, scale, classes, device):
    """Metrics of the weighted anchor logits of `members` [(model, weight), ...] and their CE."""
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
            raise FloatingPointError('Nonfinite HC-FedIoV V3 inference output')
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


def fused_scope(models, aux_model, weights, groups, assignments, test_batches, anchors, scale, classes, device):
    """Per-group metrics of group models fused with the auxiliary model (or alone)."""
    per_group = {}
    for name in groups:
        w = weights.get(name, 0.0) if aux_model is not None else 0.0
        members = [(models[name], 1.0 - w)] + ([(aux_model, w)] if aux_model is not None and w > 0 else [])
        per_group[name] = evaluate(members, test_batches, anchors, scale, classes, device)
    return per_group, scoped([per_group[name] for name in assignments], groups, classes)


# ---------------------------------------------------------------- mixed-fleet run
def run_case(root, directory, config, device, pilot, rounds):
    settings = config['hcfediov_v3']
    compression, decay = settings['compression'], settings['deploy_ema']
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
    deployed_models = {name: copy.deepcopy(model) for name, model in templates.items()}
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
    residual_path = checkpoint_dir / 'client_residuals_latest.pt'
    history, deploy, ages = [], {}, {name: 0 for name in server}
    server_residuals, client_residuals = {}, [{} for _ in assignments]
    if latest.exists():
        saved = torch.load(latest, weights_only=True, map_location='cpu')
        if saved['config'] != config or saved['pilot'] != pilot or saved['rounds'] != rounds or saved['device'] != device:
            raise ValueError('Checkpoint run configuration mismatch')
        history, server, anchors = saved['history'], saved['server_states'], saved['anchors']
        deploy, ages, server_residuals = saved['deployed_states'], saved['ages'], saved['server_residuals']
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
        if device == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    print(f'  Active Clients: {len(assignments)} | Groups: {len(groups)} | Shared aux: {aux_name} | '
          f'Compression: {compression["mode"]} (top-k {compression["topk_fraction"]}) | Deployment EMA: {decay} | '
          f'Train Windows: {sum(map(len, sources)):,} | Test Windows: {len(test_set):,}', flush=True)
    anchor_bytes = anchors.numel() * anchors.element_size()
    for round_number in range(len(history) + 1, rounds + 1):
        round_started = perf_counter()
        final = round_number == rounds
        uploads, losses, costs, new_states, private_metrics = [], [], [], {name: [] for name in server}, []
        for client_id, name in enumerate(assignments):
            started = perf_counter()
            members = [(name, loaders[client_id])] + ([(AUX, aux_loaders[client_id])] if aux_name else [])
            record = {'client_id': client_id, 'backbone': name, 'upload_bytes': 0, 'upload_model_bytes': 0,
                      'upload_prototype_bytes': 0, 'upload_fp32_model_bytes': 0, 'local_steps': 0, 'train_windows': 0}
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
                received, size = transmit(server[key], state, client_residuals[client_id].setdefault(key, {}),
                                          compression, round_number)
                new_states[key].append(received)
                uploads.append((prototypes, supports))
                record['upload_model_bytes'] += size
                record['upload_prototype_bytes'] += prototype_bytes(prototypes)
                record['upload_fp32_model_bytes'] += state_bytes(state)
                record['local_steps'] += steps
                record['train_windows'] += windows
                record['lr'] = lr
                if key == name:
                    losses.append(loss)
                if final:
                    trained.append((copy.deepcopy(model), 1.0 / len(members)))
            record['upload_bytes'] = record['upload_model_bytes'] + record['upload_prototype_bytes']
            if final:
                # Diagnostic scope: this client's locally trained models before aggregation.
                private_metrics.append(evaluate(trained, test_batches, anchors, settings['scale'], classes, device))
                del trained
            record['client_train_s'] = perf_counter() - started
            costs.append(record)
        started = perf_counter()
        download = {}
        for key, states in new_states.items():
            server[key], download[key] = transmit(server[key], average_states(states),
                                                  server_residuals.setdefault(key, {}), compression, round_number)
            deploy[key] = ema_update(deploy.get(key), server[key], decay)
            ages[key] += 1
        anchors = update_anchors(anchors, uploads, settings['rho'])
        server_s = perf_counter() - started
        started = perf_counter()
        fusion = {name: fusion_weight(settings['aux_weight'], ages[AUX], ages[name], settings['aux_ramp_rounds'])
                  for name in groups} if aux_name else {}
        for key in server:
            templates[key].load_state_dict(server[key])
            deployed_models[key].load_state_dict(deploy[key])
        aux_deployed = deployed_models[AUX] if aux_name else None
        args = (groups, assignments, test_batches, anchors, settings['scale'], classes, device)
        deployed, headline = fused_scope(deployed_models, aux_deployed, fusion, *args)
        record = {'round': round_number, 'train_loss': float(np.mean(losses)), 'server_aggregation_s': server_s,
                  'aux_active': bool(aux_name), 'aux_fusion_weights': fusion, **headline}
        if decay:
            record['diagnostic_raw_global'] = fused_scope(templates, templates[AUX] if aux_name else None,
                                                          fusion, *args)[1]
        if aux_name:
            record['diagnostic_group_model_only'] = fused_scope(deployed_models, None, {}, *args)[1]
            aux_only = evaluate([(aux_deployed, 1.0)], test_batches, anchors, settings['scale'], classes, device)
            record['diagnostic_shared_aux_only'] = summarize([aux_only], classes)
        if final:
            record['diagnostic_private_local'] = scoped(private_metrics, groups, classes)
            record['client_confusion_matrices'] = [deployed[name]['confusion_matrix'] for name in assignments]
        for cost in costs:
            name = cost['backbone']
            cost['download_model_bytes'] = download[name] + (download[AUX] if aux_name else 0)
            cost['download_bytes'] = cost['download_model_bytes'] + anchor_bytes
            cost['download_fp32_model_bytes'] = state_bytes(server[name]) + (state_bytes(server[AUX]) if aux_name else 0)
        record['upload_bytes_mean'] = float(np.mean([c['upload_bytes'] for c in costs]))
        record['download_bytes_mean'] = float(np.mean([c['download_bytes'] for c in costs]))
        record['evaluation_s'] = perf_counter() - started
        record['elapsed_s'] = perf_counter() - round_started
        record['costs'] = costs
        history.append(record)
        # Raw global states per round; the deployed EMA is recomputable from them with ema_update.
        atomic_checkpoint(checkpoint_dir / f'round_{round_number:02d}.pt', {
            'round': round_number, 'seed': config['seed'], 'method': METHOD,
            'dataset': config['dataset'], 'alpha': config['alpha'], 'class_names': classes,
            'anchors': anchors, 'server_states': server, 'deploy_ema': decay,
            'aux_fusion_weights': fusion, 'eval_metrics': record['fleet'],
        })
        atomic_checkpoint(residual_path, {'round': round_number, 'clients': client_residuals})
        atomic_checkpoint(latest, {'round': round_number, 'config': config, 'pilot': pilot, 'rounds': rounds,
                                   'device': device, 'history': history, 'anchors': anchors, 'server_states': server,
                                   'deployed_states': deploy, 'ages': ages, 'server_residuals': server_residuals,
                                   'torch_rng': torch.get_rng_state(),
                                   'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None})
        fleet = record['fleet']
        extra = (f' | Raw F1: {record["diagnostic_raw_global"]["fleet"]["macro_f1"]:.4f}' if decay else '') + (
            f' | Group-only F1: {record["diagnostic_group_model_only"]["fleet"]["macro_f1"]:.4f}'
            f' | Aux-only F1: {record["diagnostic_shared_aux_only"]["macro_f1"]:.4f}' if aux_name else '')
        print(f'  Round {round_number:2d}/{rounds} ({record["elapsed_s"]:.1f}s) | Loss: {record["train_loss"]:.4f} | '
              f'Acc: {fleet["accuracy"]:.2%} | Macro-F1: {fleet["macro_f1"]:.4f} | MCC: {fleet["mcc"]:.4f}{extra} | '
              f'Up {record["upload_bytes_mean"] / 1e6:.3f} MB | Down {record["download_bytes_mean"] / 1e6:.3f} MB',
              flush=True)
    if device == 'cuda':
        atomic_json(directory / 'gpu_memory.json', {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'total_bytes': torch.cuda.get_device_properties(0).total_memory})
    atomic_json(directory / 'results.json', {'config': config, 'pilot': pilot, 'test_windows': len(test_set),
                                             'class_names': classes, 'round_history': history})
    # Error-feedback memory is only needed to resume an unfinished case (about 100 model copies).
    residual_path.unlink(missing_ok=True)
