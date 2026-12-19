"""Mixed-fleet FedKD with compressed shared-student gradients."""
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader, Subset, default_collate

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


class SharedStudent(nn.Module):
    def __init__(self, inputs, hidden, embedding, classes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(inputs, hidden), nn.ReLU(),
                                     nn.Linear(hidden, embedding), nn.ReLU())
        self.head = nn.Linear(embedding, classes)

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features), features


def mutual_losses(teacher_output, student_output, projection, targets):
    teacher_logits, teacher_features = teacher_output
    student_logits, student_features = student_output
    teacher_log = teacher_logits.log_softmax(dim=-1)
    student_log = student_logits.log_softmax(dim=-1)
    teacher_ce = F.nll_loss(teacher_log, targets, reduction='none')
    student_ce = F.nll_loss(student_log, targets, reduction='none')
    teacher_kl = F.kl_div(teacher_log, student_log.detach(), reduction='none', log_target=True).sum(dim=-1)
    student_kl = F.kl_div(student_log, teacher_log.detach(), reduction='none', log_target=True).sum(dim=-1)
    teacher_mse = (teacher_features - projection(student_features.detach())).square().mean(dim=-1)
    student_mse = (teacher_features.detach() - projection(student_features)).square().mean(dim=-1)
    # Each model differentiates its own loss. The private projection receives both gradients.
    teacher_denominator = (teacher_ce + student_ce.detach()).clamp_min(1e-8)
    student_denominator = (student_ce + teacher_ce.detach()).clamp_min(1e-8)
    return ((teacher_ce + (teacher_kl + teacher_mse) / teacher_denominator).mean(),
            (student_ce + (student_kl + student_mse) / student_denominator).mean())


def client_batch(source, batch_size, round_number, seed, client_id):
    batches_per_epoch = (len(source) + batch_size - 1) // batch_size
    epoch, index = divmod(round_number - 1, batches_per_epoch)
    generator = torch.Generator().manual_seed(seed * 100 + client_id + epoch * 1_000_003)
    order = torch.randperm(len(source), generator=generator)
    indices = order[index * batch_size:(index + 1) * batch_size].tolist()
    return default_collate([source[i] for i in indices])


def train_client(teacher, student, projection, batch, learning_rate, device):
    x, y = (tensor.to(device) for tensor in batch)
    teacher.to(device).train()
    projection.to(device)
    if len(y) == 1:
        for layer in teacher.modules():
            if isinstance(layer, _BatchNorm):
                layer.eval()
    teacher_loss, student_loss = mutual_losses(teacher(x), student(x), projection, y)
    losses = torch.stack((teacher_loss, student_loss))
    if not bool(losses.isfinite().all()):
        raise FloatingPointError('Nonfinite FedKD losses')
    private_parameters = tuple(teacher.parameters()) + tuple(projection.parameters())
    student_parameters = dict(student.named_parameters())
    gradients = torch.autograd.grad(losses.sum(), private_parameters + tuple(student_parameters.values()))
    private_gradients = gradients[:len(private_parameters)]
    with torch.no_grad():
        # Check candidates before persisting the private update.
        updates = [parameter.add(gradient, alpha=-learning_rate)
                   for parameter, gradient in zip(private_parameters, private_gradients, strict=True)]
        if not torch.stack([update.isfinite().all() for update in updates]).all().item():
            raise FloatingPointError('Nonfinite FedKD private update')
        for parameter, update in zip(private_parameters, updates, strict=True):
            parameter.copy_(update)
    upload = {name: gradient.detach().cpu() for name, gradient in
              zip(student_parameters, gradients[len(private_parameters):], strict=True)}
    teacher.cpu()
    projection.cpu()
    return losses.detach().tolist(), upload


def compress_gradients(gradients, energy):
    payload, ranks, transmitted_bytes = {}, {}, 0
    for name, gradient in gradients.items():
        if not gradient.isfinite().all().item():
            raise FloatingPointError(f'Nonfinite shared gradient: {name}')
        if gradient.ndim == 2:
            # Fixed parameter layout; four bytes for the rank or the dense sentinel 0.
            transmitted_bytes += 4
            if torch.count_nonzero(gradient).item():
                u, s, vh = torch.linalg.svd(gradient, full_matrices=False)
                squared = (s.double() / s[0].double()).square()
                retained = squared.cumsum(dim=0) / squared.sum()
                rank = min(int((retained <= energy).sum()) + 1, s.numel())
                factors = (u[:, :rank].clone(memory_format=torch.contiguous_format),
                           s[:rank].clone(), vh[:rank].clone(memory_format=torch.contiguous_format))
                payload[name] = factors
                ranks[name] = rank
                transmitted_bytes += sum(value.numel() * value.element_size() for value in factors)
                continue
            ranks[name] = 0
        payload[name] = gradient
        transmitted_bytes += gradient.numel() * gradient.element_size()
    return payload, ranks, transmitted_bytes


def reconstruct(value):
    if isinstance(value, torch.Tensor):
        return value
    u, singular_values, vh = value
    return (u * singular_values) @ vh


def aggregate_uploads(uploads, parameters, energy):
    aggregated = {name: torch.zeros_like(parameter, device='cpu') for name, parameter in parameters.items()}
    for payload in uploads:
        for name, value in payload.items():
            aggregated[name].add_(reconstruct(value))
    for value in aggregated.values():
        value.div_(len(uploads))
    return compress_gradients(aggregated, energy)


@torch.no_grad()
def update_student(student, download, learning_rate):
    for name, parameter in student.named_parameters():
        gradient = reconstruct(download[name]).to(parameter.device)
        parameter.add_(gradient, alpha=-learning_rate)


@torch.no_grad()
def evaluate_client(teacher, batches, classes, device):
    teacher.to(device).eval()
    n_classes = len(classes)
    cm = torch.zeros(n_classes ** 2, device=device, dtype=torch.long)
    finite = torch.ones((), dtype=torch.bool, device=device)
    for x, y in batches:
        logits, _ = teacher(x.to(device))
        finite.logical_and_(logits.isfinite().all())
        pair = y.to(device) * n_classes + logits.argmax(dim=1)
        cm += torch.bincount(pair, minlength=cm.numel())
    if not finite.item():
        raise FloatingPointError('Nonfinite FedKD teacher logits')
    teacher.cpu()
    return metrics_from_confusion_matrix(cm.view(n_classes, n_classes).cpu(), classes)


def run_case(root, directory, config, device, pilot, rounds):
    torch.manual_seed(config['seed'])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    sources, test_set, features, classes = load_datasets(root, config, pilot)
    width = config['window_size']
    assignments = config['assignment']
    student = SharedStudent(width * features, config['student_hidden_dim'], config['student_dim'],
                            len(classes)).to(device)
    student_parameters = dict(student.named_parameters())
    initial_bytes = sum(p.numel() * p.element_size() for p in student_parameters.values())
    clients = []
    for name in assignments:
        teacher, latent_dim = build_model(name, width, features, len(classes))
        clients.append((teacher, nn.Linear(config['student_dim'], latent_dim, bias=False)))
    test_batches = list(DataLoader(test_set, batch_size=config['eval_batch_size']))
    checkpoint_dir = directory / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    latest = checkpoint_dir / 'client_models_latest.pt'
    identity = {'config': config, 'pilot': pilot, 'rounds': rounds, 'device': device}
    history = []
    if latest.exists():
        saved = torch.load(latest, weights_only=True, map_location='cpu')
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError('Checkpoint run configuration mismatch')
        history = saved['history']
        if saved['round'] != len(history) or any(not (checkpoint_dir / f'round_{r:02d}.pt').is_file()
                                                 for r in range(1, len(history) + 1)):
            raise ValueError('Checkpoint trajectory is incomplete')
        student.load_state_dict(saved['model_state_dict'])
        for (teacher, projection), states in zip(clients, saved['client_models'], strict=True):
            teacher.load_state_dict(states['private'])
            projection.load_state_dict(states['projector'])
        torch.set_rng_state(saved['torch_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        del states, saved
    groups = {name: [i for i, item in enumerate(assignments) if item == name]
              for name in dict.fromkeys(assignments)}
    print(f'  Active Clients: {len(clients)} | Train Windows: {sum(map(len, sources)):,} | Test Windows: {len(test_set):,}', flush=True)
    for round_number in range(len(history) + 1, rounds + 1):
        round_started = perf_counter()
        energy = config['energy_start'] + (config['energy_end'] - config['energy_start']) * round_number / rounds
        uploads, losses, costs = [], [], []
        for client_id, ((teacher, projection), source, name) in enumerate(zip(clients, sources, assignments, strict=True)):
            started = perf_counter()
            batch = client_batch(source, config['batch_sizes'][name], round_number, config['seed'], client_id)
            try:
                loss, gradients = train_client(teacher, student, projection, batch, config['teacher_lr'], device)
                compression_started = perf_counter()
                payload, ranks, upload_bytes = compress_gradients(gradients, energy)
            except (FloatingPointError, RuntimeError) as error:
                raise RuntimeError(f'FedKD round={round_number}, client={client_id}, backbone={name}: {error}') from error
            compression_s = perf_counter() - compression_started
            uploads.append(payload)
            losses.append(loss)
            costs.append({'client_id': client_id, 'backbone': name, 'upload_bytes': upload_bytes,
                          'upload_ranks': ranks, 'train_windows': len(batch[1]), 'local_steps': 1,
                          'client_train_s': compression_started - started, 'client_upload_compression_s': compression_s})
        started = perf_counter()
        download, download_ranks, download_bytes = aggregate_uploads(uploads, student_parameters, energy)
        server_s = perf_counter() - started
        started = perf_counter()
        update_student(student, download, config['student_lr'])
        if device == 'cuda':
            torch.cuda.synchronize()
        student_update_s = perf_counter() - started
        client_metrics = []
        for (teacher, _), cost in zip(clients, costs, strict=True):
            started = perf_counter()
            client_metrics.append(evaluate_client(teacher, test_batches, classes, device))
            initial = initial_bytes if round_number == 1 else 0
            cost.update(client_eval_s=perf_counter() - started, download_ranks=download_ranks,
                        download_bytes=download_bytes, initial_student_bytes=initial,
                        payload_dtype=str(next(iter(student_parameters.values())).dtype))
        fleet = summarize(client_metrics, classes)
        teacher_loss, student_loss = np.mean(losses, axis=0).tolist()
        record = {'round': round_number, 'train_loss': teacher_loss, 'student_loss': student_loss,
                  'svd_energy_threshold': energy, 'elapsed_s': perf_counter() - round_started,
                  'server_aggregation_s': server_s, 'replica_student_update_s': student_update_s,
                  'fleet': fleet, 'backbones': {name: summarize([client_metrics[i] for i in ids], classes)
                                               for name, ids in groups.items()},
                  'client_scores': [{key: m[key] for key in METRICS} for m in client_metrics], 'costs': costs}
        if round_number == rounds:
            record['client_confusion_matrices'] = [m['confusion_matrix'] for m in client_metrics]
        history.append(record)
        student_state = {name: value.detach().cpu() for name, value in student.state_dict().items()}
        atomic_checkpoint(checkpoint_dir / f'round_{round_number:02d}.pt', {
            'round': round_number, 'seed': config['seed'], 'method': 'FedKD',
            'dataset': config['dataset'], 'alpha': config['alpha'], 'class_names': classes,
            'model_state_dict': student_state, 'eval_metrics': fleet,
        })
        atomic_checkpoint(latest, dict(identity, round=round_number, history=history, model_state_dict=student_state,
                                      client_models=[{'private': teacher.state_dict(), 'projector': projection.state_dict()}
                                                     for teacher, projection in clients],
                                      torch_rng=torch.get_rng_state(),
                                      cuda_rng=torch.cuda.get_rng_state() if device == 'cuda' else None))
        print(f'  Round {round_number:2d}/{rounds} ({record["elapsed_s"]:.1f}s) | Loss: {record["train_loss"]:.4f} | '
              f'Acc: {fleet["accuracy"]:.2%} | Macro-F1: {fleet["macro_f1"]:.4f} | MCC: {fleet["mcc"]:.4f}', flush=True)
    if device == 'cuda':
        atomic_json(directory / 'gpu_memory.json', {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'total_bytes': torch.cuda.get_device_properties(0).total_memory})
    atomic_json(directory / 'results.json', {'config': config, 'pilot': pilot, 'test_windows': len(test_set),
                                             'class_names': classes, 'round_history': history})


