"""Mixed-fleet FedMRL with a shared auxiliary model and private client models."""
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, Subset

from .backbones import StandardMLP, build_model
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


class FedMRLAuxiliaryMLP(StandardMLP):
    """Canonical MLP pattern with only its auxiliary output width reduced to d1.

    The specification is silent on this detail: an IoV auxiliary architecture
    is not defined by the image-based paper. This auxiliary model is distinct
    from the four unchanged private benchmark backbones (all latent_dim=128).
    """
    def __init__(self, in_features, n_classes, small_dim=100):
        if not 1 <= small_dim <= 128:
            raise ValueError("FedMRL requires 1 <= small_dim <= private_dim=128")
        super().__init__(in_features=in_features, n_classes=n_classes)
        self.latent_dim = small_dim
        in_dim = self.encoder[-4].in_features
        self.encoder[-4] = nn.Linear(in_dim, small_dim)
        self.encoder[-3] = nn.BatchNorm1d(small_dim)
        self.head = nn.Linear(small_dim, n_classes)


def fuse_representations(small_model, private_model, projector, x):
    """Eqs. (2)-(4): extract once, small-first concatenation, affine fusion."""
    generalized = small_model.extract_features(x)
    personalized = private_model.extract_features(x)
    return projector(torch.cat((generalized, personalized), dim=1))


def fedmrl_objective(small_model, private_model, projector, x, y, small_dim, criterion):
    """Eqs. (5)-(10): nested prefix/full representations, two independent heads."""
    fused = fuse_representations(small_model, private_model, projector, x)
    small_logits = small_model.head(fused[:, :small_dim])
    private_logits = private_model.head(fused)
    return criterion(small_logits, y) + criterion(private_logits, y)


class FedMRLClient:
    def __init__(self, client_id, dataset, model, small_model, batch_size, device,
                 lr=0.01, momentum=0.9, weight_decay=1e-3, grad_clip=50.0):
        self.client_id = client_id
        self.dataset = dataset
        self.num_samples = len(dataset)
        self.model = model.cpu()
        self.small_model = copy.deepcopy(small_model).cpu()
        self.small_dim = self.small_model.latent_dim
        self.latent_dim = self.model.latent_dim
        if self.small_dim > self.latent_dim:
            raise ValueError("The nested small representation cannot exceed the private representation")
        self.projector = nn.Linear(self.small_dim + self.latent_dim, self.latent_dim)
        self.device = device
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                 drop_last=False, pin_memory=(device == "cuda")) if self.num_samples else None

    def train_epoch(self, global_state, criterion, local_epochs=1):
        # Only the entire homogeneous small model is broadcast. Never replace
        # the private model or projector with another client's/server's state.
        self.small_model.load_state_dict(global_state)
        if self.loader is None:
            return 0.0, {}, 0
        modules = (self.small_model, self.model, self.projector)
        for module in modules:
            module.to(self.device)
            module.train()
        # Equal learning rates and SGD settings follow the released code.
        # Fresh state per client/round avoids its cross-client momentum leakage.
        optimizer = torch.optim.SGD(
            [p for module in modules for p in module.parameters()],
            lr=self.lr, momentum=self.momentum, weight_decay=self.weight_decay)
        total_loss, seen = 0.0, 0
        for _ in range(local_epochs):
            for x, y in self.loader:
                x, y = x.to(self.device), y.to(self.device)
                # Existing canonical BN layers use running statistics for a
                # singleton training batch. Every local window is retained.
                singleton_bn = [m for module in modules for m in module.modules()
                                if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training] if len(y) == 1 else []
                for m in singleton_bn:
                    m.eval()
                try:
                    loss = fedmrl_objective(self.small_model, self.model, self.projector,
                                           x, y, self.small_dim, criterion)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite local loss: client={self.client_id}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    for module in modules:
                        torch.nn.utils.clip_grad_norm_(module.parameters(), self.grad_clip)
                    optimizer.step()
                finally:
                    for m in singleton_bn:
                        m.train()
                total_loss += float(loss.detach().item()) * len(y)
                seen += len(y)
        optimizer.zero_grad(set_to_none=True)
        self.offload()
        # Snapshot, not a reference to reused parameter storage.
        upload = {k: v.detach().cpu().clone() for k, v in self.small_model.state_dict().items()}
        return total_loss / max(1, seen), upload, self.num_samples

    def inference_logits(self, x):
        # Default mix-large inference (Section 3; Appendix C.3): keep both
        # extractors and private projector/head, omit only the small head.
        fused = fuse_representations(self.small_model, self.model, self.projector, x)
        return self.model.head(fused)

    def prepare_evaluation(self):
        for module in (self.small_model, self.model, self.projector):
            module.to(self.device)
            module.eval()

    def offload(self):
        for module in (self.small_model, self.model, self.projector):
            module.cpu()


class FedMRLServer:
    def __init__(self, small_model):
        self.global_model = small_model.cpu()

    def aggregate(self, client_updates: list[tuple[dict, int]]) -> None:
        total_samples = sum(n for _, n in client_updates)
        if total_samples == 0:
            return

        global_dict = self.global_model.state_dict()
        aggregated_dict = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in global_dict.items()}

        for client_state, n_k in client_updates:
            if n_k <= 0:
                continue
            weight = float(n_k) / float(total_samples)
            for k in aggregated_dict.keys():
                aggregated_dict[k] += client_state[k].to(aggregated_dict[k].device) * weight

        self.global_model.load_state_dict(aggregated_dict)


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


def evaluate_client(client, batches, classes):
    # Device transfers can replace BatchNorm buffers. Keep those copies
    # writable for the next training round by moving models outside inference mode.
    client.prepare_evaluation()
    try:
        with torch.inference_mode():
            cm = torch.zeros(len(classes) ** 2, device=client.device, dtype=torch.long)
            for x, y in batches:
                logits = client.inference_logits(x.to(client.device))
                if not bool(torch.isfinite(logits).all()):
                    raise FloatingPointError(f'Nonfinite FedMRL logits: client={client.client_id}')
                pair = y.to(client.device) * len(classes) + logits.argmax(dim=1)
                cm += torch.bincount(pair, minlength=cm.numel())
    finally:
        client.offload()
    return metrics_from_confusion_matrix(cm.view(len(classes), len(classes)).cpu(), classes)


def state_bytes(state):
    return sum(value.numel() * value.element_size() for value in state.values())


def run_case(root, directory, config, device, pilot, rounds):
    torch.manual_seed(config['seed'])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    sources, test_set, features, classes = load_datasets(root, config, pilot)
    width = config['window_size']
    assignments = config['assignment']
    server = FedMRLServer(FedMRLAuxiliaryMLP(width * features, len(classes), config['small_dim']))
    clients = []
    for client_id, (name, source) in enumerate(zip(assignments, sources, strict=True)):
        model, _ = build_model(name, width, features, len(classes))
        clients.append(FedMRLClient(client_id, source, model, server.global_model, config['batch_sizes'][name],
                                    device, config['lr'], config['momentum'], config['weight_decay'], config['grad_clip']))
    criterion = nn.CrossEntropyLoss()
    test_batches = list(DataLoader(test_set, batch_size=config['eval_batch_size']))
    checkpoint_dir = directory / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    latest = checkpoint_dir / 'client_models_latest.pt'
    history = []
    if latest.exists():
        saved = torch.load(latest, weights_only=True, map_location='cpu')
        if saved['config'] != config or saved['pilot'] != pilot or saved['rounds'] != rounds or saved['device'] != device:
            raise ValueError('Checkpoint run configuration mismatch')
        history = saved['history']
        if saved['round'] != len(history) or not (checkpoint_dir / f'round_{len(history):02d}.pt').is_file():
            raise ValueError('Checkpoint trajectory is incomplete')
        server.global_model.load_state_dict(saved['model_state_dict'])
        for client, states in zip(clients, saved['client_models'], strict=True):
            client.model.load_state_dict(states['private'])
            client.small_model.load_state_dict(states['auxiliary'])
            client.projector.load_state_dict(states['projector'])
        torch.set_rng_state(saved['torch_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        del states, saved
    groups = {name: [i for i, item in enumerate(assignments) if item == name]
              for name in dict.fromkeys(assignments)}
    print(f'  Active Clients: {len(clients)} | Train Windows: {sum(map(len, sources)):,} | Test Windows: {len(test_set):,}', flush=True)
    for round_number in range(len(history) + 1, rounds + 1):
        round_started = perf_counter()
        global_state = server.global_model.state_dict()
        download_bytes = state_bytes(global_state)
        uploads, losses, costs = [], [], []
        for client in clients:
            started = perf_counter()
            loss, upload, count = client.train_epoch(global_state, criterion, config['local_epochs'])
            if not all(bool(value.isfinite().all()) for value in upload.values()):
                raise FloatingPointError(f'Nonfinite auxiliary state: client={client.client_id}')
            uploads.append((upload, count))
            losses.append(loss)
            costs.append({'client_id': client.client_id, 'backbone': assignments[client.client_id],
                          'upload_bytes': state_bytes(upload) + 8, 'download_bytes': download_bytes,
                          'sample_count_bytes': 8, 'train_windows': count * config['local_epochs'],
                          'local_steps': len(client.loader) * config['local_epochs'],
                          'client_train_s': perf_counter() - started})
        started = perf_counter()
        server.aggregate(uploads)
        server_s = perf_counter() - started
        del uploads, upload
        # Mix-large uses each client's just-trained auxiliary copy. The newly
        # aggregated global weights are loaded at the start of the next round.
        client_metrics = []
        for client, cost in zip(clients, costs, strict=True):
            started = perf_counter()
            client_metrics.append(evaluate_client(client, test_batches, classes))
            cost['client_eval_s'] = perf_counter() - started
        fleet = summarize(client_metrics, classes)
        record = {'round': round_number, 'train_loss': float(np.mean(losses)),
                  'elapsed_s': perf_counter() - round_started, 'server_aggregation_s': server_s,
                  'fleet': fleet, 'backbones': {name: summarize([client_metrics[i] for i in ids], classes)
                                               for name, ids in groups.items()},
                  'client_scores': [{key: m[key] for key in METRICS} for m in client_metrics], 'costs': costs}
        if round_number == rounds:
            record['client_confusion_matrices'] = [m['confusion_matrix'] for m in client_metrics]
        history.append(record)
        server_state = server.global_model.state_dict()
        atomic_checkpoint(checkpoint_dir / f'round_{round_number:02d}.pt', {
            'round': round_number, 'seed': config['seed'], 'method': 'FedMRL',
            'dataset': config['dataset'], 'alpha': config['alpha'], 'class_names': classes,
            'model_state_dict': server_state, 'eval_metrics': fleet,
        })
        atomic_checkpoint(latest, {'round': round_number, 'config': config, 'pilot': pilot, 'rounds': rounds,
                                   'device': device, 'history': history, 'model_state_dict': server_state,
                                   'client_models': [{'private': client.model.state_dict(),
                                                      'auxiliary': client.small_model.state_dict(),
                                                      'projector': client.projector.state_dict()} for client in clients],
                                   'torch_rng': torch.get_rng_state(),
                                   'cuda_rng': torch.cuda.get_rng_state() if device == 'cuda' else None})
        print(f'  Round {round_number:2d}/{rounds} ({record["elapsed_s"]:.1f}s) | Loss: {record["train_loss"]:.4f} | '
              f'Acc: {fleet["accuracy"]:.2%} | Macro-F1: {fleet["macro_f1"]:.4f} | MCC: {fleet["mcc"]:.4f}', flush=True)
    if device == 'cuda':
        atomic_json(directory / 'gpu_memory.json', {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'total_bytes': torch.cuda.get_device_properties(0).total_memory})
    atomic_json(directory / 'results.json', {'config': config, 'pilot': pilot, 'test_windows': len(test_set),
                                             'class_names': classes, 'round_history': history})
