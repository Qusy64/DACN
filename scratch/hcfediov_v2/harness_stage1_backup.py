"""HC-FedIoV V2 research harness (laptop CPU, research only; not a workstation package).

Methods
- v1:     released HC-FedIoV V1, calling the unchanged V1 core (`train_client` etc.).
          Scope: private client heads (headline); nearest-global-prototype diagnostic.
- fednh:  re-implementation of the benchmark FedNH package (workstation/FedNH_seed*_all/src/fednh.py):
          equal-client body averaging, frozen orthogonal normalized class head (scale 30),
          normalized count-weighted prototype EMA (rho 0.9), SGD 0.01/0.9/wd1e-5/decay0.99, clip 10.
- v2:     configurable candidate. Mechanisms (flags):
          group_avg   equal-client body averaging within each architecture group
          anchors     shared normalized class anchors for all architectures (FedNH head + EMA)
          cb          V1 effective-number class-balanced CE
          replay      V1 class-balanced local memory replay
          kd          KL to the client's start-of-round model
          drift       V1 drift controller (epochs/replay ratio from prototype drift)
          fedrs       restricted softmax for locally absent classes (FedRS, Li & Zhan, KDD 2021)

Data
- Official partitions. Each client's windows are split in time: first 80% train, last 20%
  validation, separated by a gap of ceil(window/stride) windows so no raw row is shared.
- 'val' mode evaluates on the pooled client validation windows (training-derived).
  'test' mode trains on all client windows and evaluates on the official held-out test set.
- Optional caps: evenly spaced subsets of train windows per client; uniform-stride subsample
  of the evaluation set (preserves the natural class distribution).

Scopes
- global:  for group_avg methods, each architecture group's aggregated model; a client's score is
           its group model's score; fleet = mean over clients. Homogeneous fleets: one global model.
- private: each client's own predictor after its local update (V1 headline scope).
"""
import argparse, copy, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader, Subset, ConcatDataset

DACN = Path(__file__).resolve().parents[2]
V1 = DACN / 'workstation' / 'HCFedIoV_seed42_all'
sys.path.insert(0, str(V1))
from src.backbones import build_model  # noqa: E402
from src.benchmark import SlidingWindowDataset, metrics_from_confusion_matrix  # noqa: E402
from src.hcfediov_benchmark import load_data  # noqa: E402
import src.hcfediov as v1core  # noqa: E402

ASSIGNMENT_MIXED = (['StandardMLP'] * 16 + ['Standard1DCNN'] * 16 + ['StandardGRU'] * 16 +
                    ['LightweightBERT'] * 16 + ['EXLSTM'] * 16 + ['DAGSNet'] * 20)
V1_SETTINGS = json.loads((V1 / 'hcfediov_settings.json').read_text())


# ----------------------------------------------------------------------------- data
def build_data(dataset, clients, alpha, mode, max_train, eval_stride, val_fraction=0.2):
    prefix = 'ciciov2024' if dataset == 'ciciov' else 'trust_iov'
    stride = 4 if dataset == 'ciciov' else 2
    train, test, cols, target, enc, classes = load_data(
        dataset, V1 / f'data/processed/{prefix}_train.csv', V1 / f'data/processed/{prefix}_test.csv')
    maps = json.loads((V1 / f'data/federated_partitions/{dataset}/k{clients}/client_indices_dirichlet_alpha_{alpha}.json').read_text())
    gap = math.ceil(16 / stride)
    sources, vals = [], []
    for cid in range(clients):
        ds = SlidingWindowDataset(train.iloc[sorted(maps[str(cid)])].reset_index(drop=True), cols, target, 16, stride, enc)
        n = len(ds)
        if mode == 'val' and n >= 10:
            cut = int(n * (1 - val_fraction))
            tr, va = list(range(0, max(1, cut - gap))), list(range(cut, n))
            vals.append(Subset(ds, va))
        else:
            tr = list(range(n))
        if max_train and len(tr) > max_train:
            tr = [tr[i] for i in np.linspace(0, len(tr) - 1, max_train, dtype=int)]
        sources.append(Subset(ds, tr))
    if mode == 'val':
        pooled = ConcatDataset(vals)
        idx = list(range(0, len(pooled), eval_stride))
        evaluation = Subset(pooled, idx)
    else:
        full = SlidingWindowDataset(test, cols, target, 16, 1, enc)
        evaluation = Subset(full, list(range(0, len(full), eval_stride)))
    return sources, evaluation, len(cols), classes


def labels_of(subset):
    out = []
    for i in range(len(subset)):
        out.append(int(subset[i][1]))
    return np.asarray(out, dtype=np.int64)


# ----------------------------------------------------------------------------- models
def features(model, x, normalize):
    z = model.extract_features(x)
    return F.normalize(z, dim=1) if normalize else z


def logits_of(model, x, cfg, anchors):
    if cfg['anchors']:
        z = features(model, x, True)
        return cfg['scale'] * z @ anchors.T, z
    z = model.extract_features(x)
    return model.head(z), z


def orthogonal_anchors(classes, dim, seed):
    g = torch.Generator().manual_seed(seed)
    return nn.init.orthogonal_(torch.rand(classes, dim, generator=g))


def average_states(states):
    out = {}
    for key in states[0]:
        stacked = torch.stack([s[key].float() for s in states])
        out[key] = stacked.mean(0).to(states[0][key].dtype)
    return out


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_cm(model, batches, cfg, anchors, classes, proto=None):
    model.eval()
    size = len(classes)
    cm = torch.zeros(size * size, dtype=torch.long)
    pcm = torch.zeros(size * size, dtype=torch.long) if proto is not None else None
    for x, y in batches:
        logit, z = logits_of(model, x, cfg, anchors)
        cm += torch.bincount(y * size + logit.argmax(1), minlength=size * size)
        if proto is not None:
            ids = torch.tensor(list(proto)); vec = torch.stack(list(proto.values()))
            pcm += torch.bincount(y * size + ids[torch.cdist(z, vec).argmin(1)], minlength=size * size)
    m = metrics_from_confusion_matrix(cm.view(size, size), classes)
    p = metrics_from_confusion_matrix(pcm.view(size, size), classes) if proto is not None else None
    return m, p


@torch.no_grad()
def eval_fused(model, aux, batches, cfg, anchors, classes, weight):
    """Average of two anchor-head logits (group/private model and fleet-wide auxiliary model)."""
    model.eval(); aux.eval()
    size = len(classes)
    cm = torch.zeros(size * size, dtype=torch.long)
    for x, y in batches:
        logit = (1 - weight) * logits_of(model, x, cfg, anchors)[0] + weight * logits_of(aux, x, cfg, anchors)[0]
        cm += torch.bincount(y * size + logit.argmax(1), minlength=size * size)
    return metrics_from_confusion_matrix(cm.view(size, size), classes)


def fleet(metrics):
    return {'macro_f1': float(np.mean([m['macro_f1'] for m in metrics])),
            'accuracy': float(np.mean([m['accuracy'] for m in metrics])),
            'per_class_recall': {c: float(np.mean([m['per_class'][c]['recall'] for m in metrics])) for c in metrics[0]['per_class']}}


# ----------------------------------------------------------------------------- local training (v2 / fednh)
def local_train(model, loader, cfg, anchors, teacher, memory, weights, present, epochs, ratio, round_index):
    model.train()
    lr = cfg['lr'] * cfg['lr_decay'] ** (round_index - 1)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    absent_scale = None
    if cfg['fedrs'] < 1.0:
        absent_scale = torch.full((anchors.shape[0] if anchors is not None else model.head.out_features,), cfg['fedrs'])
        absent_scale[present] = 1.0
    losses = []
    for _ in range(epochs):
        for x, y in loader:
            cur = len(y)
            if memory is not None and ratio > 0:
                pick = torch.randint(len(memory[1]), (max(1, round(ratio * cur)),))
                x, y = torch.cat((x, memory[0][pick])), torch.cat((y, memory[1][pick]))
            single = [m for m in model.modules() if isinstance(m, _BatchNorm)] if len(y) == 1 else []
            for m in single: m.eval()
            logit, z = logits_of(model, x, cfg, anchors)
            for m in single: m.train()
            if absent_scale is not None:  # FedRS restricted softmax on locally absent classes
                logit = logit * absent_scale
            if cfg['cb']:
                loss = (weights[y[:cur]] * F.cross_entropy(logit[:cur], y[:cur], reduction='none')).mean()
            else:
                loss = F.cross_entropy(logit[:cur], y[:cur])
            if len(y) > cur:
                loss = loss + cfg['lambda_replay'] * F.cross_entropy(logit[cur:], y[cur:])
            if teacher is not None and cfg['kd']:
                with torch.no_grad():
                    t = logits_of(teacher, x, cfg, anchors)[0]
                    if absent_scale is not None: t = t * absent_scale
                loss = loss + cfg['lambda_kd'] * F.kl_div(F.log_softmax(logit, 1), F.log_softmax(t, 1), reduction='batchmean', log_target=True)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            if cfg['clip']: torch.nn.utils.clip_grad_norm_(params, cfg['clip'])
            opt.step(); losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def client_prototypes(model, loader, cfg):
    model.eval()
    sums, counts = {}, {}
    for x, y in loader:
        z = features(model, x, cfg['anchors'] or cfg['normalize_prototypes'])
        for c in y.unique().tolist():
            sel = z[y == c]; sums[c] = sums.get(c, 0) + sel.sum(0); counts[c] = counts.get(c, 0) + len(sel)
    protos = {c: sums[c] / counts[c] for c in sums}
    if cfg['anchors'] or cfg['normalize_prototypes']:
        protos = {c: F.normalize(v, dim=0) for c, v in protos.items()}
    return protos, counts


# ----------------------------------------------------------------------------- method configs
BASE = dict(group_avg=False, anchors=False, cb=False, replay=False, kd=False, drift=False, fedrs=1.0,
            scale=30.0, rho=0.9, lr=0.01, momentum=0.5, weight_decay=0.0, lr_decay=1.0, clip=0.0,
            lambda_replay=1.0, lambda_kd=1.0, memory=200, normalize_prototypes=False, eval_private='final',
            shared_aux=None, aux_weight=0.5)
FEDNH = dict(BASE, group_avg=True, anchors=True, momentum=0.9, weight_decay=1e-5, lr_decay=0.99, clip=10.0)
V2_FULL = dict(FEDNH, cb=True, replay=True, kd=True, drift=True, fedrs=0.5)


def resolve(name, overrides):
    cfg = {'fednh': FEDNH, 'v2': V2_FULL, 'v1': dict(BASE)}[name].copy()
    cfg.update(overrides)
    return cfg


# ----------------------------------------------------------------------------- simulation
def run(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    cfg = resolve(args.method, json.loads(args.overrides))
    sources, evaluation, nfeat, classes = build_data(args.dataset, args.clients, args.alpha, args.mode, args.max_train, args.eval_stride)
    C = len(classes)
    assignment = [args.model] * args.clients if args.model != 'mixed' else ASSIGNMENT_MIXED
    if args.model == 'mixed' and args.clients != 100:
        raise ValueError('mixed fleets use the K=100 assignment')
    eval_batches = list(DataLoader(evaluation, batch_size=512))
    loaders = [DataLoader(s, batch_size=64 if a == 'DAGSNet' else 512, shuffle=True) for s, a in zip(sources, assignment)]
    ploaders = [DataLoader(s, batch_size=512) for s in sources]
    rounds = args.rounds or (10 if args.dataset == 'ciciov' else 30)
    labels = [labels_of(s) for s in sources]
    groups = {a: [i for i, b in enumerate(assignment) if b == a] for a in dict.fromkeys(assignment)}
    history = []
    t0 = time.time()
    if args.method == 'v1':
        settings = dict(V1_SETTINGS)
        config = {'hcfediov': settings['hcfediov'], 'lr': settings['lr'], 'momentum': settings['momentum']}
        models = [build_model(a, 16, nfeat, C)[0] for a in assignment]
        states = [v1core.initial_state(s, C, settings['hcfediov']['cb_beta']) for s in sources]
        protos = {}
        for r in range(1, rounds + 1):
            uploads = []
            for i, m in enumerate(models):
                up, sup, _, _ = v1core.train_client(m, loaders[i], ploaders[i], states[i], protos, config, 'cpu')
                states[i]['memory'] = v1core.refresh_memory(labels[i], settings['hcfediov']['memory_budget'])
                states[i]['memory_tensors'] = v1core.memory_tensors(sources[i], states[i]['memory'])
                states[i]['history'] = (states[i]['history'] + [up])[-2:]; states[i]['trained'] = True
                uploads.append((up, sup))
            protos = v1core.aggregate_prototypes(uploads)
            head, diag = [], []
            for m in models:
                a, b = eval_cm(m, eval_batches, {'anchors': False}, None, classes, protos); head.append(a); diag.append(b)
            history.append({'round': r, 'private': fleet(head), 'private_nearest_prototype': fleet(diag),
                            'by_group_private': {g: float(np.mean([head[i]['macro_f1'] for i in ids])) for g, ids in groups.items()}})
            print(f"r{r:2d} private={history[-1]['private']['macro_f1']:.4f} proto={history[-1]['private_nearest_prototype']['macro_f1']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    else:
        anchors = orthogonal_anchors(C, 128, args.seed) if cfg['anchors'] else None
        torch.manual_seed(args.seed)
        init = {a: build_model(a, 16, nfeat, C)[0] for a in groups}   # one shared initialization per architecture
        private = [copy.deepcopy(init[a]) for a in assignment]
        group_state = {a: copy.deepcopy(init[a].state_dict()) for a in groups}
        aux_init = None
        if cfg['shared_aux']:
            if not cfg['group_avg'] or not cfg['anchors']:
                raise ValueError('shared_aux requires group averaging and shared anchors')
            torch.manual_seed(args.seed + 7)
            aux_init = build_model(cfg['shared_aux'], 16, nfeat, C)[0]
            aux_state = copy.deepcopy(aux_init.state_dict())
            aux_loaders = [DataLoader(s, batch_size=512, shuffle=True) for s in sources]
        weights_all, present_all, memory, hist = [], [], [None] * args.clients, [[] for _ in range(args.clients)]
        for lab in labels:
            counts = np.bincount(lab, minlength=C)
            weights_all.append(v1core.class_balanced_weights(counts, V1_SETTINGS['hcfediov']['cb_beta']))
            present_all.append(torch.tensor(np.flatnonzero(counts)))
        hc = V1_SETTINGS['hcfediov']
        for r in range(1, rounds + 1):
            new_states, uploads, losses = {a: [] for a in groups}, [], []
            for i, a in enumerate(assignment):
                m = private[i]
                if cfg['group_avg']:
                    m.load_state_dict(group_state[a])
                teacher = copy.deepcopy(m).eval() if (cfg['kd'] and r > 1) else None
                level = 'medium'
                if cfg['drift'] and len(hist[i]) == 2:
                    level = v1core.drift_level(v1core.drift_score(hist[i][-1], hist[i][-2], {c: int(n) for c, n in enumerate(np.bincount(labels[i], minlength=C)) if n}), hc['tau_low'], hc['tau_high'])
                epochs = hc['epochs_by_level'][level] if cfg['drift'] else 1
                ratio = (hc['replay_ratio_by_level'][level] if cfg['drift'] else 0.5) if cfg['replay'] else 0.0
                losses.append(local_train(m, loaders[i], cfg, anchors, teacher, memory[i] if cfg['replay'] else None,
                                          weights_all[i], present_all[i], epochs, ratio, r))
                p, n = client_prototypes(m, ploaders[i], cfg)
                uploads.append((p, n)); hist[i] = (hist[i] + [p])[-2:]
                if aux_init is not None:
                    aux = copy.deepcopy(aux_init); aux.load_state_dict(aux_state)
                    local_train(aux, aux_loaders[i], cfg, anchors, None, None, weights_all[i], present_all[i], 1, 0.0, r)
                    uploads.append(client_prototypes(aux, ploaders[i], cfg))
                    new_states.setdefault('__aux__', []).append({k: v.detach().clone() for k, v in aux.state_dict().items()})
                if cfg['replay']:
                    memory[i] = v1core.memory_tensors(sources[i], v1core.refresh_memory(labels[i], cfg['memory']))
                if cfg['group_avg']:
                    new_states[a].append({k: v.detach().clone() for k, v in m.state_dict().items()})
            if cfg['group_avg']:
                for a in groups:
                    group_state[a] = average_states(new_states[a])
            if aux_init is not None:
                aux_state = average_states(new_states['__aux__'])
            if cfg['anchors']:
                avg = torch.zeros_like(anchors); tot = torch.zeros(C)
                for p, n in uploads:
                    for c, v in p.items(): avg[c] += v * n[c]; tot[c] += n[c]
                ok = tot > 0
                avg[ok] /= tot[ok, None]; avg = F.normalize(avg, dim=1)
                anchors = F.normalize(cfg['rho'] * anchors + (1 - cfg['rho']) * avg, dim=1)
            rec = {'round': r, 'train_loss': float(np.mean(losses))}
            if cfg['group_avg']:
                gm = {}
                for a in groups:
                    probe = copy.deepcopy(init[a]); probe.load_state_dict(group_state[a])
                    gm[a] = eval_cm(probe, eval_batches, cfg, anchors, classes)[0]
                if aux_init is not None:
                    aux_probe = copy.deepcopy(aux_init); aux_probe.load_state_dict(aux_state)
                    rec['aux_only'] = fleet([eval_cm(aux_probe, eval_batches, cfg, anchors, classes)[0]])
                    rec['group_only'] = fleet([gm[a] for a in assignment])
                    for a in groups:
                        probe = copy.deepcopy(init[a]); probe.load_state_dict(group_state[a])
                        gm[a] = eval_fused(probe, aux_probe, eval_batches, cfg, anchors, classes, cfg['aux_weight'])
                rec['global'] = fleet([gm[a] for a in assignment])
                rec['by_group_global'] = {a: gm[a]['macro_f1'] for a in groups}
            if cfg['eval_private'] == 'all' or (cfg['eval_private'] == 'final' and r == rounds) or not cfg['group_avg']:
                pm = [eval_cm(private[i], eval_batches, cfg, anchors, classes)[0] for i in range(args.clients)]
                rec['private'] = fleet(pm)
                rec['by_group_private'] = {g: float(np.mean([pm[i]['macro_f1'] for i in ids])) for g, ids in groups.items()}
            history.append(rec)
            show = ' '.join(f"{k}={rec[k]['macro_f1']:.4f}" for k in ('global', 'private') if k in rec)
            print(f"r{r:2d} {show} loss={rec['train_loss']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    out = dict(args=vars(args), config=cfg, classes=classes, eval_windows=len(evaluation),
               train_windows=int(sum(len(s) for s in sources)), history=history, elapsed_s=time.time() - t0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=['v1', 'fednh', 'v2'], required=True)
    p.add_argument('--overrides', default='{}')
    p.add_argument('--dataset', choices=['ciciov', 'trustiov'], required=True)
    p.add_argument('--clients', type=int, default=100)
    p.add_argument('--alpha', required=True)
    p.add_argument('--model', required=True, help="backbone name or 'mixed'")
    p.add_argument('--mode', choices=['val', 'test'], default='val')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--rounds', type=int, default=0)
    p.add_argument('--max_train', type=int, default=256)
    p.add_argument('--eval_stride', type=int, default=10)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    run(a)
