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
          gen         FedGen-style shared class generators in input space (one Gaussian per class, tier 20)
          aws         FedAwS-style server spreadout of the class anchors (Yu et al., ICML 2020, tier 20)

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
from torch.utils.data import DataLoader, Dataset, Subset, ConcatDataset

from compress import ServerOptimizer, client_upload, ema_update, fp32_bytes, server_broadcast

DACN = Path(__file__).resolve().parents[2]
V1 = DACN / 'workstation' / 'HCFedIoV_seed42_all'
sys.path.insert(0, str(V1))
from src.backbones import build_model  # noqa: E402
from src.benchmark import SlidingWindowDataset, metrics_from_confusion_matrix  # noqa: E402
from src.hcfediov_benchmark import load_data  # noqa: E402
import src.hcfediov as v1core  # noqa: E402

DEV = torch.device('cpu')   # set by --device; models are stored on CPU and moved to DEV only inside the compute helpers


def to_dev(t, dev):
    if isinstance(t, torch.Tensor):
        return t.to(dev)
    if isinstance(t, tuple):
        return tuple(to_dev(u, dev) for u in t)
    return t


ASSIGNMENT_MIXED = (['StandardMLP'] * 16 + ['Standard1DCNN'] * 16 + ['StandardGRU'] * 16 +
                    ['LightweightBERT'] * 16 + ['EXLSTM'] * 16 + ['DAGSNet'] * 20)
V1_SETTINGS = json.loads((V1 / 'hcfediov_settings.json').read_text())


# ----------------------------------------------------------------------------- data
def federated_consensus(train, client_rows):
    """Federated reputation consensus (Trust-IoV only).

    Each client uploads, from its OWN training rows only, the per-Trustee sum and count of
    Total Trust. The server adds them and broadcasts the per-Trustee mean. No client reads another
    client's rows. Returns the broadcast table and the one-off upload/download bytes."""
    sums, counts, up = {}, {}, []
    for rows in client_rows:
        g = train.iloc[rows].groupby('Trustee')['Total Trust'].agg(['sum', 'count'])
        up.append(len(g) * 12)                       # trustee id, sum, count: 4 bytes each
        for k, (s, c) in g.iterrows():
            sums[k] = sums.get(k, 0.0) + float(s); counts[k] = counts.get(k, 0) + int(c)
    table = {k: sums[k] / counts[k] for k in sums}
    return table, float(np.mean(up)), len(table) * 8   # download: trustee id, mean


def add_consensus(frame, table):
    ref = frame['Trustee'].map(table)
    cd = (frame['Total Trust'] - ref).fillna(0.0).clip(-1.0, 1.0).astype(np.float32)
    out = frame.copy(); out['Consensus_Discrepancy'] = cd
    return out


CONSENSUS_INFO = {}


class ContextReplace(Dataset):
    """Training-only view of one client's windows (direction A, Trust-IoV only). With probability p the 15 context rows
    of a window are replaced by rows drawn at random from the client's OWN BENIGN rows, so the window looks like a
    test window (one target row in mostly benign traffic). If the client has fewer than 15 BENIGN rows, the context is
    set to the client's own column means. Target row and label are unchanged. Only the client's partition is read."""

    def __init__(self, subset, benign, p, seed):
        self.subset, self.p = subset, float(p)
        ds = subset.dataset
        self.w = ds.window_size
        idx = np.asarray(subset.indices, dtype=np.int64)
        last = int(ds.starts[idx].max()) + self.w if len(idx) else 0
        X, y = ds.X[:last], ds.y[:last]                   # rows covered by this client's training windows
        self.pool = X[y == benign]
        self.mean = X.mean(0).astype(np.float32) if len(X) else np.zeros(ds.X.shape[1], np.float32)
        self.rng = np.random.default_rng(seed)
        self.replaced = 0
        self.used_pool = len(self.pool) >= self.w - 1

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        x, y = self.subset[i]
        if self.p > 0 and self.rng.random() < self.p:
            x = x.clone()
            if self.used_pool:
                x[:-1] = torch.from_numpy(self.pool[self.rng.integers(len(self.pool), size=self.w - 1)])
            else:
                x[:-1] = torch.from_numpy(self.mean)
            self.replaced += 1
        return x, y


DIAG = {}


PARTITION_INFO = {}
GEN = None   # FedGen-style class generators {class: (mean [D], cholesky [D, D])}, set in run() when cfg['gen'] > 0


def dirichlet_partitioner():
    """The project's Dirichlet partitioner (provenance copy), applied here to episodes instead of rows."""
    src = (DACN / 'Data_Clients/federated_partitions/provenance/partitioner_original.py').read_text(encoding='utf-8')
    s0 = src.index('def partition_clientwise_dirichlet'); s1 = src.index('\ndef ', s0 + 10)
    ns = {'np': np}; exec(src[s0:s1], ns)
    return ns['partition_clientwise_dirichlet']


def episode_windows(frame, full, enc, length):
    """Group contiguous-stream windows into episodes. Attack windows: same Trustor in the last row and consecutive
    timestamps, at most `length` timestamps long. Benign windows: blocks of `length` consecutive timestamps."""
    ends = full.starts + full.window_size - 1
    wl = full.y[ends]
    times = np.unique(frame['Interaction Time'].to_numpy(), return_inverse=True)[1]
    trustor = frame['Trustor'].to_numpy()
    benign = int(enc.transform(['BENIGN'])[0])
    eps, open_ = [], {}
    for j in np.flatnonzero(wl != benign):
        key, tt = trustor[ends[j]], times[ends[j]]
        e = open_.get(key)
        if e is not None and tt - e[1] <= 1 and tt - e[0] < length:
            e[3].append(int(j)); e[1] = tt
        else:
            e = [tt, tt, int(wl[j]), [int(j)]]; open_[key] = e; eps.append(e)
    out = [(e[2], e[3]) for e in eps]
    ben = np.flatnonzero(wl == benign); blk = times[ends[ben]] // length
    for b in np.unique(blk):
        out.append((benign, ben[blk == b].astype(int).tolist()))
    return out, wl


def build_data(dataset, clients, alpha, mode, max_train, eval_stride, val_fraction=0.2, consensus=False, id_shuffle=False, label='multi',
               partition='rows', episode_len=3, drop_ids=False, balanced=False, train_stride=0):
    prefix = 'ciciov2024' if dataset == 'ciciov' else 'trust_iov'
    stride = int(train_stride) if train_stride else (4 if dataset == 'ciciov' else 2)   # training windows only; evaluation stays stride 1
    train, test, cols, target, enc, classes = load_data(
        dataset, V1 / f'data/processed/{prefix}_train.csv', V1 / f'data/processed/{prefix}_test.csv')
    if label == 'binary':   # Trust-IoV only: per-row original flag IsAttacking (Yes -> ATTACK, No -> BENIGN)
        if dataset != 'trustiov':
            raise ValueError('binary label is defined for Trust-IoV only')
        from sklearn.preprocessing import LabelEncoder
        for frame in (train, test):
            flag = frame['IsAttacking'].astype(str).str.strip()
            if not set(flag.unique()) <= {'Yes', 'No'}:
                raise ValueError(f'unexpected IsAttacking values: {sorted(flag.unique())}')
            frame['binary_attack'] = np.where(flag == 'Yes', 'ATTACK', 'BENIGN')
        target = 'binary_attack'
        enc = LabelEncoder().fit(train[target])
        classes = enc.classes_.tolist()
    elif label != 'multi':
        raise ValueError(f'unknown label {label}')
    maps = json.loads((V1 / f'data/federated_partitions/{dataset}/k{clients}/client_indices_dirichlet_alpha_{alpha}.json').read_text())
    gap = math.ceil(16 / stride)
    tail = int(len(train) * (1 - val_fraction))          # 'valtail': last 20% of the train timeline
    client_rows = []
    for cid in range(clients):
        rows = sorted(maps[str(cid)])
        if mode == 'valtail':
            rows = [r for r in rows if r < tail - 16]
        client_rows.append(rows)
    if consensus and dataset != 'trustiov':
        raise ValueError('consensus feature is defined for Trust-IoV only')
    if drop_ids and dataset != 'trustiov':
        raise ValueError('drop_ids is defined for Trust-IoV only')

    def apply_consensus(stat_rows):
        nonlocal train, test, cols
        table, up, down = federated_consensus(train, stat_rows)
        union = sorted(set().union(*map(set, stat_rows)))
        # clients may share rows (episode windows overlap); the federated sum counts each client's copy, so check
        # against the central mean over the concatenation of every client's rows (equal to the union when disjoint)
        central = train.iloc[[r for rows in stat_rows for r in rows]].groupby('Trustee')['Total Trust'].mean()
        assert len(central) == len(table) and all(abs(central[k] - table[k]) < 1e-6 for k in table)
        CONSENSUS_INFO.update(trustees=len(table), upload_bytes_mean=up, download_bytes=down, stat_rows=len(union))
        train, test = add_consensus(train, table), add_consensus(test, table)
        cols = cols + ['Consensus_Discrepancy']

    if consensus and partition != 'episode':
        stat_rows = []
        for rows in client_rows:                          # statistics use training rows only
            if mode == 'val':
                n_win = max(0, (len(rows) - 16) // stride + 1)
                if n_win >= 10:
                    cut = int(n_win * (1 - val_fraction))
                    rows = rows[:max(1, cut - gap) * stride + 15]
            stat_rows.append(rows)
        apply_consensus(stat_rows)
    if drop_ids and partition != 'episode':
        cols = [c for c in cols if c not in ('Trustor', 'Trustee')]
    sources, vals = [], []
    if partition == 'episode':
        # 'Type 2 by episodes': windows are cut on the contiguous train stream (like the test set) and whole episodes
        # of windows are assigned to clients by the project's Dirichlet partitioner (seed 42, like the row maps).
        if dataset != 'trustiov' or mode != 'valtail':
            raise ValueError('episode partition is implemented for Trust-IoV, valtail mode')
        frame = train.iloc[:tail - 16].reset_index(drop=True)
        full = SlidingWindowDataset(frame, cols, target, 16, stride, enc)
        eps, wl = episode_windows(frame, full, enc, episode_len)
        codes = np.array([c for c, _ in eps])
        if balanced:   # diagnostic: label-balanced assignment; each class's episodes shuffled (seed 42) and dealt round-robin
            rng = np.random.default_rng(42); mp = {cid: [] for cid in range(clients)}; offset = 0
            for c in np.unique(codes):
                for n, e in enumerate(rng.permutation(np.flatnonzero(codes == c))):
                    mp[(n + offset) % clients].append(int(e))
                offset += int((codes == c).sum())
        else:
            mp = dirichlet_partitioner()(codes, classes, num_clients=clients, alpha=float(alpha), window_size=1, seed=42)
        held, sizes, missing = 0, [], 0
        covered = np.zeros(len(frame), dtype=np.int32)
        owned = []
        for cid in range(clients):
            tr = sorted(j for e in mp[cid] for j in eps[e][1])
            rows = np.unique(np.concatenate([np.arange(full.starts[j], full.starts[j] + 16) for j in tr])) if tr else np.array([], int)
            owned.append((tr, rows))
        if consensus:   # statistics from each client's OWN rows (rows covered by its windows); frame rows = train rows
            apply_consensus([rows.tolist() for _, rows in owned])
        if drop_ids:
            cols = [c for c in cols if c not in ('Trustor', 'Trustee')]
        if consensus or drop_ids:   # rebuild windows with the final feature list; window starts are unchanged
            starts = full.starts
            frame = train.iloc[:tail - 16].reset_index(drop=True)
            full = SlidingWindowDataset(frame, cols, target, 16, stride, enc)
            assert np.array_equal(starts, full.starts)
        for cid in range(clients):
            tr, rows = owned[cid]
            sizes.append(len(tr)); missing += int(len(set(wl[tr].tolist())) < len(classes))
            covered[rows] += 1; held += len(rows)
            if max_train and len(tr) > max_train:
                tr = [tr[i] for i in np.linspace(0, len(tr) - 1, max_train, dtype=int)]
            sources.append(Subset(full, tr))
        PARTITION_INFO.update(partition='episode', balanced=bool(balanced), episode_len=episode_len, episodes=len(eps), windows=int(len(full)),
                              windows_per_client_min=int(min(sizes)), windows_per_client_median=float(np.median(sizes)),
                              clients_missing_a_class=missing, row_duplication=float(held / max(1, int((covered > 0).sum()))))
    for cid in (range(clients) if partition != 'episode' else []):
        ds = SlidingWindowDataset(train.iloc[client_rows[cid]].reset_index(drop=True), cols, target, 16, stride, enc)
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
    elif mode == 'valtail':                               # contiguous windows, cut like the test set
        full = SlidingWindowDataset(train.iloc[tail:].reset_index(drop=True), cols, target, 16, 1, enc)
        evaluation = Subset(full, list(range(0, len(full), eval_stride)))
        if id_shuffle and 'Trustor' in cols:   # diagnostic: Trustor column permuted across evaluation rows (breaks the ID -> label link)
            frame = train.iloc[tail:].reset_index(drop=True).copy()
            frame['Trustor'] = np.random.default_rng(12345).permutation(frame['Trustor'].values)
            shuf = SlidingWindowDataset(frame, cols, target, 16, 1, enc)
            DIAG['id_shuffle_eval'] = Subset(shuf, list(range(0, len(shuf), eval_stride)))
    else:
        full = SlidingWindowDataset(test, cols, target, 16, 1, enc)
        evaluation = Subset(full, list(range(0, len(full), eval_stride)))
    PARTITION_INFO['features'] = list(cols)
    return sources, evaluation, len(cols), classes


class Truncated:
    """Iterate at most `steps` batches of a (shuffling) DataLoader per pass."""
    def __init__(self, loader, steps):
        self.loader, self.steps = loader, steps

    def __iter__(self):
        for k, batch in enumerate(self.loader):
            if k >= self.steps:
                return
            yield batch

    def __len__(self):
        return min(self.steps, len(self.loader))


def labels_of(subset):
    out = []
    for i in range(len(subset)):
        out.append(int(subset[i][1]))
    return np.asarray(out, dtype=np.int64)


# ----------------------------------------------------------------------------- models
def features(model, x, normalize):
    z = model.extract_features(x.to(next(model.parameters()).device))
    return F.normalize(z, dim=1) if normalize else z


def logits_of(model, x, cfg, anchors):
    dev = next(model.parameters()).device
    x, anchors = x.to(dev), to_dev(anchors, dev)
    if cfg['anchors']:
        z = features(model, x, True)
        if isinstance(anchors, tuple) and len(anchors) == 4 and anchors[0] == 'blend':
            # Logit blend of the anchor head and the server-calibrated head: (1 - lam) * anchor + lam * calibrated.
            _, A, (Wc, bc), lam = anchors
            return (1 - lam) * cfg['scale'] * z @ A.T + lam * (cfg['scale'] * z @ Wc.T + bc), z
        if isinstance(anchors, tuple):   # server-calibrated inference head (W, b)
            return cfg['scale'] * z @ anchors[0].T + anchors[1], z
        return cfg['scale'] * z @ anchors.T, z
    z = model.extract_features(x)
    return model.head(z), z


def orthogonal_anchors(classes, dim, seed):
    g = torch.Generator().manual_seed(seed)
    return nn.init.orthogonal_(torch.rand(classes, dim, generator=g))


def effective_steps(tau, rho):
    """FedNova (Wang et al., NeurIPS 2020) normalizer a_i for tau local SGD steps with momentum rho."""
    if rho <= 0:
        return float(tau)
    return (tau - rho * (1 - rho ** tau) / (1 - rho)) / (1 - rho)


def nova_average(global_state, states, taus, rho, names):
    """Step-normalized averaging with equal client weights: global + median_i(a_i) * mean_i(delta_i / a_i) on trainable
    parameters; buffers (e.g. batch-norm statistics) are averaged plainly."""
    a = [max(effective_steps(t, rho), 1e-8) for t in taus]
    # Equal client weights (V4) instead of FedNova's data weights, so the common step scale is the MEDIAN client's
    # effective steps: with the mean, a 1-step client's update would be amplified ~100x when a few clients take ~80 steps.
    scale = float(np.median(a))
    out = average_states(states)
    for key in states[0]:
        if key in names and states[0][key].is_floating_point():
            d = torch.stack([(s[key].float() - global_state[key].float()) / ai for s, ai in zip(states, a)]).mean(0)
            out[key] = (global_state[key].float() + scale * d).to(states[0][key].dtype)
    return out


def average_states(states):
    out = {}
    for key in states[0]:
        stacked = torch.stack([s[key].float() for s in states])
        out[key] = stacked.mean(0).to(states[0][key].dtype)
    return out


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_cm(model, batches, cfg, anchors, classes, proto=None):
    model.eval(); model.to(DEV)
    size = len(classes)
    cm = torch.zeros(size * size, dtype=torch.long)
    pcm = torch.zeros(size * size, dtype=torch.long) if proto is not None else None
    for x, y in batches:
        logit, z = logits_of(model, x, cfg, anchors)
        logit, z = logit.cpu(), z.cpu()
        cm += torch.bincount(y * size + logit.argmax(1), minlength=size * size)
        if proto is not None:
            ids = torch.tensor(list(proto)); vec = torch.stack(list(proto.values()))
            pcm += torch.bincount(y * size + ids[torch.cdist(z, vec).argmin(1)], minlength=size * size)
    model.to('cpu')
    m = metrics_from_confusion_matrix(cm.view(size, size), classes)
    p = metrics_from_confusion_matrix(pcm.view(size, size), classes) if proto is not None else None
    return m, p


@torch.no_grad()
def eval_fused(model, aux, batches, cfg, anchors, classes, weight, aux_anchors=None):
    """Average of two anchor-head logits (group/private model and fleet-wide auxiliary model)."""
    model.eval(); aux.eval(); model.to(DEV); aux.to(DEV)
    aux_anchors = anchors if aux_anchors is None else aux_anchors
    size = len(classes)
    cm = torch.zeros(size * size, dtype=torch.long)
    for x, y in batches:
        logit = (1 - weight) * logits_of(model, x, cfg, anchors)[0] + weight * logits_of(aux, x, cfg, aux_anchors)[0]
        cm += torch.bincount(y * size + logit.cpu().argmax(1), minlength=size * size)
    model.to('cpu'); aux.to('cpu')
    return metrics_from_confusion_matrix(cm.view(size, size), classes)


def fleet(metrics):
    return {'macro_f1': float(np.mean([m['macro_f1'] for m in metrics])),
            'accuracy': float(np.mean([m['accuracy'] for m in metrics])),
            'mcc': float(np.mean([m['mcc'] for m in metrics])),
            'per_class_recall': {c: float(np.mean([m['per_class'][c]['recall'] for m in metrics])) for c in metrics[0]['per_class']}}


# ----------------------------------------------------------------------------- local training (v2 / fednh)
def local_train(model, loader, cfg, anchors, teacher, memory, weights, present, epochs, ratio, round_index, collect=None):
    """collect: optional {'sums': {}, 'counts': {}}; when given, the last epoch accumulates per-class features of the
    client's own (non-replay) samples from the training forward pass (train mode, pre-step weights), so no separate
    prototype pass is needed."""
    model.train(); model.to(DEV)
    if teacher is not None: teacher.to(DEV)
    weights = weights.to(DEV)
    lr = cfg['lr'] * cfg['lr_decay'] ** (round_index - 1)
    params = [p for p in model.parameters() if p.requires_grad]
    # FedProx (Li et al., MLSys 2020): proximal pull toward the model the client received this round
    ref = [q.detach().clone() for q in params] if cfg['prox_mu'] else None
    if cfg['opt'] == 'adam':
        opt = torch.optim.Adam(params, lr=lr, weight_decay=cfg['weight_decay'])
    else:
        opt = torch.optim.SGD(params, lr=lr, momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    absent_scale = None
    if cfg['fedrs'] < 1.0:
        absent_scale = torch.full((anchors.shape[0] if anchors is not None else model.head.out_features,), cfg['fedrs'])
        absent_scale[present] = 1.0
        absent_scale = absent_scale.to(DEV)
    absent = None
    if cfg['gen'] and GEN is not None:
        absent = [c for c in GEN if c not in set(present.tolist())]
        absent = torch.tensor(absent, dtype=torch.long) if absent else None
    losses = []
    for epoch in range(epochs):
        for x, y in loader:
            cur = len(y)
            if memory is not None and ratio > 0:
                pick = torch.randint(len(memory[1]), (max(1, round(ratio * cur)),))
                x, y = torch.cat((x, memory[0][pick])), torch.cat((y, memory[1][pick]))
            real = len(y)
            if absent is not None:   # FedGen-style: synthetic windows of locally absent classes from the shared generators
                ys = absent[torch.randint(len(absent), (max(1, round(cfg['gen_ratio'] * cur)),))]
                mu = torch.stack([GEN[int(c)][0] for c in ys]); L = torch.stack([GEN[int(c)][1] for c in ys])
                xs = (mu + (L @ torch.randn(len(ys), mu.shape[1], 1)).squeeze(-1)).view(len(ys), *x.shape[1:]).to(x.dtype)
                x, y = torch.cat((x, xs)), torch.cat((y, ys.to(y.dtype)))
            x, y = x.to(DEV), y.to(DEV)
            single = [m for m in model.modules() if isinstance(m, _BatchNorm)] if len(y) == 1 else []
            for m in single: m.eval()
            logit, z = logits_of(model, x, cfg, anchors)
            for m in single: m.train()
            if collect is not None and epoch == epochs - 1:
                with torch.no_grad():
                    zc = z[:cur].detach()  # logits_of: normalized with anchors, raw backbone features otherwise
                    if cfg['normalize_prototypes'] and not cfg['anchors']:
                        zc = F.normalize(zc, dim=1)
                    for c in y[:cur].unique().tolist():
                        sel = zc[y[:cur] == c]
                        collect['sums'][c] = collect['sums'].get(c, 0) + sel.sum(0).cpu()
                        collect['counts'][c] = collect['counts'].get(c, 0) + len(sel)
            if absent_scale is not None:  # FedRS restricted softmax on locally absent classes
                logit = logit * absent_scale
            if cfg['cb']:
                loss = (weights[y[:cur]] * F.cross_entropy(logit[:cur], y[:cur], reduction='none')).mean()
            else:
                loss = F.cross_entropy(logit[:cur], y[:cur])
            if real > cur:
                loss = loss + cfg['lambda_replay'] * F.cross_entropy(logit[cur:real], y[cur:real])
            if len(y) > real:
                loss = loss + cfg['gen'] * F.cross_entropy(logit[real:], y[real:])
            if teacher is not None and cfg['kd']:
                with torch.no_grad():
                    t = logits_of(teacher, x, cfg, anchors)[0]
                    if absent_scale is not None: t = t * absent_scale
                loss = loss + cfg['lambda_kd'] * F.kl_div(F.log_softmax(logit, 1), F.log_softmax(t, 1), reduction='batchmean', log_target=True)
            if ref is not None:
                loss = loss + 0.5 * cfg['prox_mu'] * sum(((q - q0) ** 2).sum() for q, q0 in zip(params, ref))
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            if cfg['clip']: torch.nn.utils.clip_grad_norm_(params, cfg['clip'])
            opt.step(); losses.append(float(loss.detach()))
    model.to('cpu')
    if teacher is not None: teacher.to('cpu')
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def client_prototypes(model, loader, cfg, stats=None):
    """Eval-mode prototype pass. stats: optional dict filled with per-class feature statistics for server-side
    classifier calibration: 'norm' (norm of the mean of normalized features) and 'var' (diagonal variance)."""
    model.eval(); model.to(DEV)
    sums, counts, sq = {}, {}, {}
    for x, y in loader:
        z = features(model, x, cfg['anchors'] or cfg['normalize_prototypes']).cpu()
        for c in y.unique().tolist():
            sel = z[y == c]; sums[c] = sums.get(c, 0) + sel.sum(0); counts[c] = counts.get(c, 0) + len(sel)
            if stats is not None:
                sq[c] = sq.get(c, 0) + (sel * sel).sum(0)
    model.to('cpu')
    if stats is not None:
        for c in sums:
            mean = sums[c] / counts[c]
            stats.setdefault('norm', {})[c] = mean.norm()
            stats.setdefault('var', {})[c] = (sq[c] / counts[c] - mean * mean).clamp_min(0.0)
    return finish_prototypes(sums, counts, cfg)


def finish_prototypes(sums, counts, cfg):
    protos = {c: sums[c] / counts[c] for c in sums}
    if cfg['anchors'] or cfg['normalize_prototypes']:
        protos = {c: F.normalize(v, dim=0) for c, v in protos.items()}
    return protos, counts


def train_and_prototypes(model, loader, ploader, cfg, *train_args, timer=None, stats=None):
    """Local update plus class prototypes: a separate eval-mode pass (default) or collected during training.
    timer: optional dict accumulating 'train_s' and 'proto_s'."""
    if cfg['proto_in_train']:
        if stats is not None:
            raise ValueError('calibration statistics need the eval-mode prototype pass')
        acc = {'sums': {}, 'counts': {}}
        loss = local_train(model, loader, cfg, *train_args, collect=acc)
        return loss, finish_prototypes(acc['sums'], acc['counts'], cfg)
    t = time.perf_counter()
    loss = local_train(model, loader, cfg, *train_args)
    t1 = time.perf_counter()
    out = client_prototypes(model, ploader, cfg, stats)
    if timer is not None:
        timer['train_s'] = timer.get('train_s', 0.0) + t1 - t
        timer['proto_s'] = timer.get('proto_s', 0.0) + time.perf_counter() - t1
    return loss, out


def proto_subset_loader(source, labels, fraction, minimum, generator):
    """Class-stratified random subset of a client's windows for the prototype pass. Per class c with n_c windows it
    keeps max(ceil(fraction * n_c), min(n_c, minimum)) windows, so rare classes are kept whole."""
    keep = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        k = max(math.ceil(fraction * len(idx)), min(len(idx), minimum))
        keep.extend(idx[torch.randperm(len(idx), generator=generator)[:k].numpy()].tolist())
    return DataLoader(Subset(source, sorted(keep)), batch_size=512)


def calibrate_head(anchors, entries, cfg, generator, init=None, unit_norm=False):
    """Server-side classifier calibration on virtual features (CCVR-style, Luo et al., NeurIPS 2021, with diagonal
    covariance). entries: per client (protos, counts, stats) of one model family. For each class, virtual features are
    drawn from the per-client Gaussian mixture N(norm * proto, diag(var)) weighted by the clients' class support, with
    the same number per class, projected to the unit sphere, and a linear head (W initialised at the anchors, bias 0)
    is fitted with cross-entropy on the scaled logits. Training never uses this head; it is the deployed classifier."""
    C = anchors.shape[0]
    xs, ys = [], []
    for c in range(C):
        rows = [(float(n[c]), p[c] * s['norm'][c], s['var'][c]) for p, n, s in entries if c in p and n[c] > 0]
        if not rows:
            continue
        pick = torch.multinomial(torch.tensor([r[0] for r in rows]), cfg['calib_samples'], replacement=True, generator=generator)
        mu = torch.stack([r[1] for r in rows])[pick]
        sd = torch.stack([r[2] for r in rows]).sqrt()[pick]
        xs.append(F.normalize(mu + sd * torch.randn(mu.shape, generator=generator), dim=1))
        ys.append(torch.full((len(pick),), c, dtype=torch.long))
    # init: previous round's calibrated head (W, b) of this family (warm start); None = start at the anchors.
    W = (init[0] if init is not None else anchors).clone()
    b = init[1].clone() if init is not None else torch.zeros(C)
    if not xs:
        return W, b
    X, Y = torch.cat(xs), torch.cat(ys)
    W.requires_grad_(True); b.requires_grad_(True)
    opt = torch.optim.Adam([W, b], lr=cfg['calib_lr'])
    with torch.enable_grad():
        for _ in range(cfg['calib_steps']):
            loss = F.cross_entropy(cfg['scale'] * X @ W.T + b, Y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if unit_norm:   # keep every class row on the unit sphere, like the anchors
                with torch.no_grad():
                    W.copy_(F.normalize(W, dim=1))
    return W.detach(), b.detach()



# ----------------------------------------------------------------------------- decision calibration (deployment-only)
# A per-family decision rule on top of the deployed (calibrated, fused) model: logits = (1 - w) * group + w * aux + b,
# with b a per-class logit offset (reference class fixed at 0) and w the aux fusion weight. Training never sees it.
def dcal_logits(probe, aux_probe, batches, cfg, head, aux_head):
    gl, al, ys = [], [], []
    for x, y in batches:
        gl.append(logits_of(probe, x, cfg, head)[0].cpu())
        if aux_probe is not None:
            al.append(logits_of(aux_probe, x, cfg, aux_head)[0].cpu())
        ys.append(y)
    return torch.cat(gl), (torch.cat(al) if al else None), torch.cat(ys)


def dcal_counts(gl, al, y, w, b, C):
    logit = gl if al is None else (1 - w) * gl + w * al
    pred = (logit + b).argmax(1)
    return torch.bincount(y[pred == y], minlength=C), torch.bincount(pred, minlength=C)


def dcal_macro(tp, pc, tc):
    tp, pc, tc = tp.double(), pc.double(), tc.double()
    den = pc + tc
    f1 = torch.where(den > 0, 2 * tp / den.clamp(min=1), torch.zeros_like(den))
    return float(f1[tc > 0].mean())


def dcal_candidates(w, b, ref, offsets, weights, has_aux):
    cands = [(w, b)]
    for c in range(len(b)):
        if c == ref:
            continue
        for d in offsets:
            for s in (1.0, -1.0):
                nb = b.clone(); nb[c] += s * d; cands.append((w, nb))
    if has_aux:
        cands += [(float(x), b) for x in weights if abs(float(x) - w) > 1e-9]
    return cands


def dcal_search(score, w, b, ref, offsets, weights, has_aux, max_steps=200):
    """Greedy coordinate search from (w, b) until no candidate improves the score."""
    best = score(w, b)
    for _ in range(max_steps):
        top = max(((score(cw, cb), cw, cb) for cw, cb in dcal_candidates(w, b, ref, offsets, weights, has_aux)),
                  key=lambda r: r[0])
        if top[0] <= best + 1e-12:
            break
        best, w, b = top
    return w, b


def virtual_features(entries, prior, total, generator, C):
    """Server-side virtual features drawn like calibrate_head, but with per-class counts proportional to the real
    class support (prior), so a decision rule chosen on them reflects the class imbalance."""
    xs, ys = [], []
    for c in range(C):
        rows = [(float(n[c]), p[c] * s['norm'][c], s['var'][c]) for p, n, s in entries if c in p and n[c] > 0]
        k = max(20, int(round(total * float(prior[c])))) if float(prior[c]) > 0 else 0
        if not rows or k == 0:
            continue
        pick = torch.multinomial(torch.tensor([r[0] for r in rows]), k, replacement=True, generator=generator)
        mu = torch.stack([r[1] for r in rows])[pick]
        sd = torch.stack([r[2] for r in rows]).sqrt()[pick]
        xs.append(F.normalize(mu + sd * torch.randn(mu.shape, generator=generator), dim=1))
        ys.append(torch.full((k,), c, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def build_generators(sources, C, shrink):
    """FedGen-style generative sharing in input space. Every client sends, once, per present class: count, sum and
    sum of outer products of its flattened training windows. The server forms one Gaussian per class, with the
    covariance shrunk toward its diagonal, and broadcasts mean + Cholesky factor. Records the one-time bytes."""
    D = None; n = {}; s1 = {}; s2 = {}; up = []
    for src in sources:
        sent = 0
        local = {}
        for x, y in DataLoader(src, batch_size=4096):
            xf = x.reshape(len(x), -1).double(); D = xf.shape[1]
            for c in y.unique().tolist():
                v = xf[y == c]
                a = local.setdefault(c, [0, torch.zeros(D, dtype=torch.float64), torch.zeros(D, D, dtype=torch.float64)])
                a[0] += len(v); a[1] += v.sum(0); a[2] += v.T @ v
        for c, (k, a1, a2) in local.items():
            n[c] = n.get(c, 0) + k; s1[c] = s1.get(c, 0) + a1; s2[c] = s2.get(c, 0) + a2
            sent += (1 + D + D * (D + 1) // 2) * 4
        up.append(sent)
    gen = {}
    for c in range(C):
        if not n.get(c):
            continue
        mu = s1[c] / n[c]
        cov = s2[c] / n[c] - torch.outer(mu, mu)
        cov = (1 - shrink) * cov + shrink * torch.diag(torch.diag(cov)) + 1e-6 * torch.eye(D, dtype=torch.float64)
        gen[c] = (mu.float(), torch.linalg.cholesky(cov).float())
    PARTITION_INFO.update(gen_classes=sorted(gen), gen_dim=D, gen_upload_bytes_once_mean=float(np.mean(up)),
                          gen_download_bytes_once=len(gen) * (D + D * (D + 1) // 2) * 4)
    return gen


def spreadout(anchors, steps, lr, margin):
    """FedAwS-style server spreadout (Yu et al., ICML 2020): gradient steps on sum over class pairs of
    relu(margin - ||a_c - a_c'||)^2, anchors re-normalized after each step."""
    A = anchors.clone()
    off = ~torch.eye(len(A), dtype=torch.bool)
    for _ in range(steps):
        A.requires_grad_(True)
        with torch.enable_grad():
            d = (2 - 2 * A @ A.T).clamp_min(1e-8).sqrt()
            pen = (F.relu(margin - d)[off] ** 2).sum()
            g, = torch.autograd.grad(pen, A)
        A = F.normalize(A.detach() - lr * g, dim=1)
    return A


# ----------------------------------------------------------------------------- method configs
BASE = dict(group_avg=False, anchors=False, cb=False, replay=False, kd=False, drift=False, fedrs=1.0,
            scale=30.0, rho=0.9, lr=0.01, momentum=0.5, weight_decay=0.0, lr_decay=1.0, clip=0.0,
            lambda_replay=1.0, lambda_kd=1.0, memory=200, normalize_prototypes=False, eval_private='final',
            shared_aux=None, aux_weight=0.5,
            opt='sgd', server_opt='avg', server_lr=1.0, server_momentum=0.9, server_tau=1e-3,
            compress='none', topk=0.1, compress_warmup=1, cb_beta=None, compress_down='int8', ema=0.0,
            aux_anchor=True, proto_in_train=False,
            proto_fraction=1.0, proto_min=32,
            calibrate=False, calib_samples=1000, calib_steps=100, calib_lr=1e-3, calib_variants=(), calib_blends=(),
            consensus=False, ctx_replace=0.0, id_shuffle_eval=False, label='multi',
            dcal=False, dcal_offsets=(0.5, 1.0, 2.0), dcal_weights=(0.0, 0.25, 0.5, 0.75, 1.0), dcal_virtual=4000,
            partition='rows', episode_len=3, drop_ids=False, balanced=False, pool=False, local_batch=0, train_stride=0, prox_mu=0.0, skew_steps='', dump_final=False, nova=False,
            gen=0.0, gen_ratio=0.5, gen_shrink=0.1, aws=0.0, aws_steps=20, aws_margin=math.sqrt(2.0))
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
    sources, evaluation, nfeat, classes = build_data(args.dataset, args.clients, args.alpha, args.mode, args.max_train,
                                                     args.eval_stride, consensus=bool(cfg.get('consensus')),
                                                     id_shuffle=bool(cfg.get('id_shuffle_eval')), label=cfg['label'],
                                                     drop_ids=bool(cfg.get('drop_ids')),
                                                     partition=cfg['partition'], episode_len=cfg['episode_len'],
                                                     balanced=bool(cfg['balanced']), train_stride=cfg['train_stride'])
    if cfg['pool']:   # diagnostic: every client's training windows pooled into one client = centralized training, same recipe
        if args.model == 'mixed':
            raise ValueError('pooling is defined for one architecture')
        sources = [ConcatDataset(sources)]; args.clients = 1
        PARTITION_INFO.update(pooled=True, pooled_windows=len(sources[0]))
    C = len(classes)
    assignment = [args.model] * args.clients if args.model != 'mixed' else ASSIGNMENT_MIXED
    if args.model == 'mixed' and args.clients != 100:
        raise ValueError('mixed fleets use the K=100 assignment')
    eval_batches = list(DataLoader(evaluation, batch_size=512))
    train_sources = sources
    ctx_info = {}
    if cfg.get('ctx_replace'):
        if args.dataset != 'trustiov':
            raise ValueError('context replacement is defined for Trust-IoV only')
        benign = classes.index('BENIGN')
        train_sources = [ContextReplace(s, benign, cfg['ctx_replace'], args.seed * 1000 + i) for i, s in enumerate(sources)]
        ctx_info = {'clients_with_benign_pool': int(sum(w.used_pool for w in train_sources)),
                    'clients_mean_fallback': int(sum(not w.used_pool for w in train_sources))}
    def local_bs(a):   # protocol default: 64 for DAGSNet, 512 otherwise; 'local_batch' overrides it for every architecture
        return int(cfg['local_batch']) if cfg['local_batch'] else (64 if a == 'DAGSNet' else 512)
    labels = [labels_of(s) for s in sources]
    # Skew-aware local steps: a client holding fewer classes takes proportionally fewer optimizer steps per round,
    # fraction f = (locally present classes) / C. 'batch': the client still passes over all its windows every round
    # with a batch size scaled by 1/f. 'truncate': same batch size, the epoch stops after ceil(f * batches) steps
    # (the loader reshuffles every round, so the visited windows change from round to round).
    frac = [len(np.unique(lab)) / C if len(lab) else 1.0 for lab in labels]

    def make_loader(s, bs, f):
        if cfg['skew_steps'] == 'batch':
            return DataLoader(s, batch_size=max(1, int(round(bs / f))), shuffle=True)
        loader = DataLoader(s, batch_size=bs, shuffle=True)
        return Truncated(loader, max(1, math.ceil(f * len(loader)))) if cfg['skew_steps'] == 'truncate' else loader
    if cfg['skew_steps'] not in ('', 'batch', 'truncate'):
        raise ValueError(f"unknown skew_steps {cfg['skew_steps']}")
    loaders = [make_loader(s, local_bs(a), f) for s, a, f in zip(train_sources, assignment, frac)]
    full_steps = [math.ceil(len(s) / local_bs(a)) for s, a in zip(train_sources, assignment)]
    PARTITION_INFO.update(skew_steps=cfg['skew_steps'] or 'off', class_fraction_mean=float(np.mean(frac)),
                          local_steps_per_round_total=int(sum(len(l) for l in loaders)),
                          full_steps_per_round_total=int(sum(full_steps)),
                          clients_by_class_count={int(k): int(v) for k, v in zip(*np.unique([round(f * C) for f in frac], return_counts=True))})
    ploaders = [DataLoader(s, batch_size=512) for s in sources]
    global GEN
    GEN = None
    if cfg['gen']:
        if cfg['pool']:
            raise ValueError('gen is not defined for the pooled diagnostic')
        GEN = build_generators(sources, C, cfg['gen_shrink'])
    rounds = args.rounds or (10 if args.dataset == 'ciciov' else 30)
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
            aux_loaders = [make_loader(s, local_bs(cfg['shared_aux']), f) for s, f in zip(train_sources, frac)]
        weights_all, present_all, memory, hist = [], [], [None] * args.clients, [[] for _ in range(args.clients)]
        for lab in labels:
            counts = np.bincount(lab, minlength=C)
            weights_all.append(v1core.class_balanced_weights(counts, cfg['cb_beta'] or V1_SETTINGS['hcfediov']['cb_beta']))
            present_all.append(torch.tensor(np.flatnonzero(counts)))
        hc = V1_SETTINGS['hcfediov']
        mode = cfg['compress']
        residual, server_res = [{} for _ in range(args.clients)], {}
        families = dict(init, **({'__aux__': aux_init} if aux_init is not None else {}))
        server_opt = {a: ServerOptimizer(cfg['server_opt'], [n for n, _ in mdl.named_parameters()], cfg['server_lr'],
                                         cfg['server_momentum'], tau=cfg['server_tau']) for a, mdl in families.items()}
        deploy = {}
        calib = cfg['calibrate']
        if calib and not cfg['anchors']:
            raise ValueError('calibration requires the shared anchor head')
        full_counts = [{c: int(n) for c, n in enumerate(np.bincount(lab, minlength=C)) if n} for lab in labels]
        calib_gen = torch.Generator().manual_seed(args.seed + 99991)
        # Extra calibration variants evaluated on the same trained models (deployment-only heads):
        # 'W' warm start from the variant's previous head, 'F' the same virtual-noise stream every round,
        # 'N' unit-norm class rows. Each variant has its own generator so the default head is unchanged.
        variant_gens = {v: torch.Generator().manual_seed(args.seed + 99991) for v in cfg['calib_variants']}
        variant_heads = {v: {} for v in cfg['calib_variants']}
        heads = {}
        ref_class = classes.index('BENIGN') if 'BENIGN' in classes else 0
        dstate = {a: (float(cfg['aux_weight']), torch.zeros(C)) for a in groups}
        dcal_gen = torch.Generator().manual_seed(args.seed + 424242)
        for r in range(1, rounds + 1):
            round_ploaders = []
            new_states, uploads, losses, upload_bytes, client_s = {a: [] for a in groups}, [], [], [], []
            new_steps = {}
            timers, family_stats = [], {}
            for i, a in enumerate(assignment):
                started = time.perf_counter()
                timer = {}
                ploader = ploaders[i]
                if cfg['proto_fraction'] < 1.0:
                    g = torch.Generator().manual_seed(args.seed * 1_000_003 + r * 1009 + i)
                    ploader = proto_subset_loader(sources[i], labels[i], cfg['proto_fraction'], cfg['proto_min'], g)
                round_ploaders.append(ploader)
                m = private[i]
                if cfg['group_avg']:
                    m.load_state_dict(group_state[a])
                teacher = copy.deepcopy(m).eval() if (cfg['kd'] and r > 1) else None
                level = 'medium'
                if cfg['drift'] and len(hist[i]) == 2:
                    level = v1core.drift_level(v1core.drift_score(hist[i][-1], hist[i][-2], {c: int(n) for c, n in enumerate(np.bincount(labels[i], minlength=C)) if n}), hc['tau_low'], hc['tau_high'])
                epochs = hc['epochs_by_level'][level] if cfg['drift'] else 1
                ratio = (hc['replay_ratio_by_level'][level] if cfg['drift'] else 0.5) if cfg['replay'] else 0.0
                st = {} if calib else None
                loss, (p, n) = train_and_prototypes(m, loaders[i], ploader, cfg, anchors, teacher,
                                                    memory[i] if cfg['replay'] else None, weights_all[i],
                                                    present_all[i], epochs, ratio, r, timer=timer, stats=st)
                if cfg['proto_fraction'] < 1.0:
                    n = {c: full_counts[i][c] for c in p}   # upload the true local support, not the subset size
                losses.append(loss)
                uploads.append((p, n)); hist[i] = (hist[i] + [p])[-2:]
                sent = sum(v.numel() * 4 + 8 for v in p.values())
                if calib:   # per class: diagonal variance (d floats) + norm of the unnormalized mean (1 float)
                    family_stats.setdefault(a, []).append((p, n, st)); sent += sum(v.numel() * 4 + 4 for v in p.values())
                if aux_init is not None:
                    aux = copy.deepcopy(aux_init); aux.load_state_dict(aux_state)
                    if cfg['aux_anchor']:   # V2: auxiliary prototypes also steer the shared anchors
                        ast = {} if calib else None
                        _, (ap, an) = train_and_prototypes(aux, aux_loaders[i], ploader, cfg, anchors, None, None,
                                                           weights_all[i], present_all[i], 1, 0.0, r, timer=timer, stats=ast)
                        if cfg['proto_fraction'] < 1.0:
                            an = {c: full_counts[i][c] for c in ap}
                        uploads.append((ap, an)); sent += sum(v.numel() * 4 + 8 for v in ap.values())
                        if calib:
                            family_stats.setdefault('__aux__', []).append((ap, an, ast)); sent += sum(v.numel() * 4 + 4 for v in ap.values())
                    else:
                        local_train(aux, aux_loaders[i], cfg, anchors, None, None, weights_all[i], present_all[i], 1, 0.0, r)
                    t = time.perf_counter()
                    state, size = client_upload({k: v.detach().clone() for k, v in aux.state_dict().items()}, aux_state,
                                                residual[i].setdefault('__aux__', {}), mode, cfg['topk'], r > cfg['compress_warmup'])
                    timer['compress_s'] = timer.get('compress_s', 0.0) + time.perf_counter() - t
                    new_states.setdefault('__aux__', []).append(state); sent += size
                    new_steps.setdefault('__aux__', []).append(len(aux_loaders[i])); sent += 4 if cfg['nova'] else 0
                if cfg['replay']:
                    memory[i] = v1core.memory_tensors(sources[i], v1core.refresh_memory(labels[i], cfg['memory']))
                if cfg['group_avg']:
                    t = time.perf_counter()
                    state, size = client_upload({k: v.detach().clone() for k, v in m.state_dict().items()}, group_state[a],
                                                residual[i].setdefault(a, {}), mode, cfg['topk'], r > cfg['compress_warmup'])
                    timer['compress_s'] = timer.get('compress_s', 0.0) + time.perf_counter() - t
                    new_states[a].append(state); sent += size
                    new_steps.setdefault(a, []).append(len(loaders[i]) * epochs); sent += 4 if cfg['nova'] else 0
                upload_bytes.append(sent)
                client_s.append(time.perf_counter() - started)
                timers.append(timer)
            server_started = time.perf_counter()
            down = {}
            if cfg['group_avg']:
                for a in groups:
                    agg = (nova_average(group_state[a], new_states[a], new_steps[a], cfg['momentum'], server_opt[a].names)
                           if cfg['nova'] else average_states(new_states[a]))
                    target = server_opt[a].step(group_state[a], agg)
                    group_state[a], down[a] = server_broadcast(group_state[a], target, server_res.setdefault(a, {}), mode,
                                                               cfg['compress_down'], cfg['topk'], r > cfg['compress_warmup'])
                    if cfg['ema']:
                        deploy[a] = ema_update(deploy.get(a), group_state[a], cfg['ema'])
            if aux_init is not None:
                agg = (nova_average(aux_state, new_states['__aux__'], new_steps['__aux__'], cfg['momentum'], server_opt['__aux__'].names)
                       if cfg['nova'] else average_states(new_states['__aux__']))
                target = server_opt['__aux__'].step(aux_state, agg)
                aux_state, down['__aux__'] = server_broadcast(aux_state, target, server_res.setdefault('__aux__', {}), mode,
                                                              cfg['compress_down'], cfg['topk'], r > cfg['compress_warmup'])
                if cfg['ema']:
                    deploy['__aux__'] = ema_update(deploy.get('__aux__'), aux_state, cfg['ema'])
            anchor_bytes = C * 128 * 4 if cfg['anchors'] else 0
            head_bytes = C * 128 * 4 + C * 4 if calib else 0   # calibrated W and b per model family
            download_bytes = [down.get(a, 0) + down.get('__aux__', 0) + anchor_bytes
                              + head_bytes * (1 + (aux_init is not None)) for a in assignment]
            if cfg['anchors']:
                avg = torch.zeros_like(anchors); tot = torch.zeros(C)
                for p, n in uploads:
                    for c, v in p.items(): avg[c] += v * n[c]; tot[c] += n[c]
                ok = tot > 0
                avg[ok] /= tot[ok, None]; avg = F.normalize(avg, dim=1)
                anchors = F.normalize(cfg['rho'] * anchors + (1 - cfg['rho']) * avg, dim=1)
                if cfg['aws']:
                    anchors = spreadout(anchors, cfg['aws_steps'], cfg['aws'], cfg['aws_margin'])
            server_s = time.perf_counter() - server_started
            calib_s = 0.0
            if calib:
                t = time.perf_counter()
                heads = {fam: calibrate_head(anchors, entries, cfg, calib_gen) for fam, entries in family_stats.items()}
                calib_s = time.perf_counter() - t
            rec = {'round': r, 'train_loss': float(np.mean(losses)), 'upload_bytes_mean': float(np.mean(upload_bytes)),
                   'download_bytes_mean': float(np.mean(download_bytes)), 'client_s_mean': float(np.mean(client_s)),
                   'client_train_s_mean': float(np.mean([t.get('train_s', 0.0) for t in timers])),
                   'client_proto_s_mean': float(np.mean([t.get('proto_s', 0.0) for t in timers])),
                   'client_compress_s_mean': float(np.mean([t.get('compress_s', 0.0) for t in timers])),
                   'server_s': server_s, 'server_calib_s': calib_s,
                   'fp32_model_bytes_mean': float(np.mean([fp32_bytes(group_state[a]) + (fp32_bytes(aux_state) if aux_init is not None else 0)
                                                           for a in assignment])) if cfg['group_avg'] else 0.0}
            if cfg['group_avg']:
                def scopes(gstates, astate, prefix='', hd=None, batches=None):
                    batches = eval_batches if batches is None else batches
                    head = (lambda fam: hd.get(fam, anchors)) if hd is not None else (lambda fam: anchors)
                    gm = {}
                    for a in groups:
                        probe = copy.deepcopy(init[a]); probe.load_state_dict(gstates[a])
                        gm[a] = eval_cm(probe, batches, cfg, head(a), classes)[0]
                    if aux_init is not None:
                        aux_probe = copy.deepcopy(aux_init); aux_probe.load_state_dict(astate)
                        rec[prefix + 'aux_only'] = fleet([eval_cm(aux_probe, batches, cfg, head('__aux__'), classes)[0]])
                        rec[prefix + 'group_only'] = fleet([gm[a] for a in assignment])
                        for a in groups:
                            probe = copy.deepcopy(init[a]); probe.load_state_dict(gstates[a])
                            gm[a] = eval_fused(probe, aux_probe, batches, cfg, head(a), classes, cfg['aux_weight'],
                                               head('__aux__'))
                    rec[prefix + 'global'] = fleet([gm[a] for a in assignment])
                    rec[prefix + 'by_group_global'] = {a: gm[a]['macro_f1'] for a in groups}
                if cfg['ema']:
                    # Headline: the deployed EMA model. Diagnostic: the raw latest global model.
                    scopes({a: deploy[a] for a in groups}, deploy.get('__aux__'))
                    scopes(group_state, aux_state if aux_init is not None else None, 'raw_')
                else:
                    scopes(group_state, aux_state if aux_init is not None else None)
                if calib:   # same global models, server-calibrated heads (deployment-only)
                    scopes(group_state, aux_state if aux_init is not None else None, 'cal_', heads)
                    for v in cfg['calib_variants']:
                        g = torch.Generator().manual_seed(args.seed + 99991) if 'F' in v else variant_gens[v]
                        variant_heads[v] = {fam: calibrate_head(anchors, entries, cfg, g,
                                                                init=variant_heads[v].get(fam) if 'W' in v else None,
                                                                unit_norm='N' in v)
                                            for fam, entries in family_stats.items()}
                        scopes(group_state, aux_state if aux_init is not None else None, f'cal{v}_', variant_heads[v])
                    if 'id_shuffle_eval' in DIAG and r == rounds:   # final-round ID-dependence diagnostic
                        sb = list(DataLoader(DIAG['id_shuffle_eval'], batch_size=512))
                        scopes(group_state, aux_state if aux_init is not None else None, 'idshuf_', None, sb)
                        scopes(group_state, aux_state if aux_init is not None else None, 'idshuf_cal_', heads, sb)
                    for lam in cfg['calib_blends']:   # same models and default calibrated heads, blended at inference
                        blend = {fam: ('blend', anchors, hd, float(lam)) for fam, hd in heads.items()}
                        scopes(group_state, aux_state if aux_init is not None else None, f'blend{lam}_', blend)
                    if cfg['dcal']:   # decision calibration on the same deployed models (deployment-only)
                        with torch.random.fork_rng(devices=[]):
                            has_aux = aux_init is not None
                            w0 = float(cfg['aux_weight'])
                            off, wts = tuple(cfg['dcal_offsets']), tuple(cfg['dcal_weights'])
                            aux_probe = None
                            if has_aux:
                                aux_probe = copy.deepcopy(aux_init); aux_probe.load_state_dict(aux_state); aux_probe.eval()
                            probes = {}
                            for a in groups:
                                probes[a] = copy.deepcopy(init[a]); probes[a].load_state_dict(group_state[a]); probes[a].eval()
                            aux_head = heads.get('__aux__', anchors)
                            # (1) clients: counts of every candidate rule on their own proto subset (25 % of own windows)
                            agg = {a: None for a in groups}; tcs = {a: torch.zeros(C, dtype=torch.long) for a in groups}
                            dc_s, dc_up = [], []
                            for i, a in enumerate(assignment):
                                t = time.perf_counter()
                                gl, al, yy = dcal_logits(probes[a], aux_probe, round_ploaders[i], cfg, heads.get(a, anchors), aux_head)
                                cands = dcal_candidates(*dstate[a], ref_class, off, wts, has_aux)
                                cnt = [dcal_counts(gl, al, yy, cw, cb, C) for cw, cb in cands]
                                dc_s.append(time.perf_counter() - t)
                                dc_up.append(len(cands) * 2 * C * 2 + C * 2)   # uint16 TP and predicted counts per class
                                tcs[a] += torch.bincount(yy, minlength=C)
                                agg[a] = cnt if agg[a] is None else [(x[0] + y_[0], x[1] + y_[1]) for x, y_ in zip(agg[a], cnt)]
                            for a in groups:
                                cands = dcal_candidates(*dstate[a], ref_class, off, wts, has_aux)
                                k = max(range(len(cands)), key=lambda j: dcal_macro(agg[a][j][0], agg[a][j][1], tcs[a]))
                                dstate[a] = (cands[k][0], cands[k][1].clone())
                            rec['dcal_client_s_mean'] = float(np.mean(dc_s))
                            rec['dcal_upload_bytes_mean'] = float(np.mean(dc_up))
                            rec['dcal_download_bytes_mean'] = float((C + 1) * 4)
                            rec['dcal_state'] = {a: [dstate[a][0], dstate[a][1].tolist()] for a in groups}
                            # (2) evaluation logits of the deployed models, cached once per family
                            ev = {a: dcal_logits(probes[a], aux_probe, eval_batches, cfg, heads.get(a, anchors), aux_head) for a in groups}
                            def scope_with(rules, prefix):
                                gm = {}
                                for a in groups:
                                    gl, al, yy = ev[a]; cw, cb = rules[a]
                                    logit = gl if al is None else (1 - cw) * gl + cw * al
                                    pred = (logit + cb).argmax(1)
                                    gm[a] = metrics_from_confusion_matrix(torch.bincount(yy * C + pred, minlength=C * C).view(C, C), classes)
                                rec[prefix + 'global'] = fleet([gm[a] for a in assignment])
                                rec[prefix + 'by_group_global'] = {a: gm[a]['macro_f1'] for a in groups}
                            scope_with(dstate, 'dcal_')
                            # (3) oracle: rule chosen directly on the evaluation split (upper bound, not deployable)
                            orc = {}
                            for a in groups:
                                gl, al, yy = ev[a]; tc = torch.bincount(yy, minlength=C)
                                orc[a] = dcal_search(lambda cw, cb: dcal_macro(*dcal_counts(gl, al, yy, cw, cb, C), tc),
                                                     w0, torch.zeros(C), ref_class, off, wts, has_aux)
                            scope_with(orc, 'dorc_')
                            # (4) server-only: bias chosen on prior-weighted virtual features, fusion weight kept at w0
                            srv = {}
                            def server_bias(fam):
                                entries = family_stats.get(fam)
                                if not entries or fam not in heads:
                                    return torch.zeros(C)
                                sup = torch.zeros(C)
                                for _, n, _ in entries:
                                    for c, v in n.items(): sup[c] += float(v)
                                X, Y = virtual_features(entries, sup / sup.sum(), cfg['dcal_virtual'], dcal_gen, C)
                                L = cfg['scale'] * X @ heads[fam][0].T + heads[fam][1]
                                tc = torch.bincount(Y, minlength=C)
                                return dcal_search(lambda cw, cb: dcal_macro(*dcal_counts(L, None, Y, cw, cb, C), tc),
                                                   w0, torch.zeros(C), ref_class, off, wts, False)[1]
                            bx = server_bias('__aux__') if has_aux else torch.zeros(C)
                            for a in groups:
                                bg = server_bias(a)
                                srv[a] = (w0, (1 - w0) * bg + w0 * bx if has_aux else bg)
                            scope_with(srv, 'dsrv_')
            if cfg['eval_private'] == 'all' or (cfg['eval_private'] == 'final' and r == rounds) or not cfg['group_avg']:
                pm = [eval_cm(private[i], eval_batches, cfg, anchors, classes)[0] for i in range(args.clients)]
                rec['private'] = fleet(pm)
                rec['by_group_private'] = {g: float(np.mean([pm[i]['macro_f1'] for i in ids])) for g, ids in groups.items()}
            history.append(rec)
            show = ' '.join(f"{k}={rec[k]['macro_f1']:.4f}" for k in ('global', 'cal_global', 'dcal_global', 'dorc_global', 'dsrv_global', 'private') if k in rec)
            print(f"r{r:2d} {show} loss={rec['train_loss']:.3f} up={rec['upload_bytes_mean']/1e6:.3f}MB "
                  f"down={rec['download_bytes_mean']/1e6:.3f}MB ({time.time()-t0:.0f}s)", flush=True)
    diag = {}
    if args.method != 'v1' and cfg['dump_final'] and cfg['group_avg'] and cfg['anchors']:
        # Final-round diagnostics: confusion matrices, class geometry, class support and private-model recall.
        @torch.no_grad()
        def confusion(model, head):
            model.eval(); model.to(DEV); cm = torch.zeros(C, C, dtype=torch.long)
            for x, y in eval_batches:
                pred = logits_of(model, x, cfg, head)[0].cpu().argmax(1)
                cm += torch.bincount(y * C + pred, minlength=C * C).view(C, C)
            model.to('cpu'); return cm.tolist()
        for a_ in groups:
            probe = copy.deepcopy(init[a_]); probe.load_state_dict(group_state[a_])
            diag[a_] = {'cm_anchor': confusion(probe, anchors)}
            if calib and a_ in heads:
                diag[a_]['cm_calibrated'] = confusion(probe, heads[a_])
                W = F.normalize(heads[a_][0], dim=1)
                diag[a_]['calibrated_row_cos'] = (W @ W.T).tolist(); diag[a_]['calibrated_bias'] = heads[a_][1].tolist()
                diag[a_]['calibrated_row_norm'] = heads[a_][0].norm(dim=1).tolist()
            # eval-set class prototypes of the GLOBAL model vs the anchors: does the global feature space separate classes?
            probe.eval(); probe.to(DEV); zs, ys = [], []
            with torch.no_grad():
                for x, y in eval_batches:
                    zs.append(features(probe, x, True).cpu()); ys.append(y)
            probe.to('cpu'); Z, Y = torch.cat(zs), torch.cat(ys)
            gp = torch.stack([F.normalize(Z[Y == c].mean(0), dim=0) if (Y == c).any() else torch.zeros(Z.shape[1]) for c in range(C)])
            diag[a_]['eval_proto_cos'] = (gp @ gp.T).tolist(); diag[a_]['eval_proto_to_anchor_cos'] = (gp @ anchors.T).tolist()
            diag[a_]['eval_proto_spread'] = [float((Z[Y == c] @ gp[c]).mean()) if (Y == c).any() else 0.0 for c in range(C)]
        A = anchors; diag['anchor_cos'] = (A @ A.T).tolist()
        sup = {fam: [[int(n.get(c, 0)) for _, n, _ in ent] for c in range(C)] for fam, ent in family_stats.items()} if calib else {}
        diag['support_clients'] = {fam: [sum(1 for v in rows if v > 0) for rows in s_] for fam, s_ in sup.items()}
        diag['support_total'] = {fam: [sum(rows) for rows in s_] for fam, s_ in sup.items()}
        rec_hold = {c: [] for c in range(C)}; rec_not = {c: [] for c in range(C)}
        for i in range(args.clients):
            m_ = {k: v['recall'] for k, v in eval_cm(private[i], eval_batches, cfg, anchors, classes)[0]['per_class'].items()}
            held = set(np.unique(labels[i]).tolist())
            for c, nm in enumerate(classes):
                (rec_hold if c in held else rec_not)[c].append(m_[nm])
        diag['private_recall_holders'] = {classes[c]: float(np.mean(v)) if v else None for c, v in rec_hold.items()}
        diag['private_recall_nonholders'] = {classes[c]: float(np.mean(v)) if v else None for c, v in rec_not.items()}
    out = dict(args=vars(args), config=cfg, classes=classes, diag=diag, eval_windows=len(evaluation), consensus=dict(CONSENSUS_INFO), partition=dict(PARTITION_INFO), ctx_replace=dict(ctx_info, replaced_windows=int(sum(getattr(w, 'replaced', 0) for w in train_sources))),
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
    p.add_argument('--mode', choices=['val', 'valtail', 'test'], default='val')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--rounds', type=int, default=0)
    p.add_argument('--max_train', type=int, default=256)
    p.add_argument('--eval_stride', type=int, default=10)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu', help="'cpu' or 'cuda'; models visit this device only for compute")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.device != 'cpu':
        if not torch.cuda.is_available():
            raise SystemExit(f'--device {a.device} requested but CUDA is not available')
        torch.backends.cudnn.benchmark = False
    DEV = torch.device(a.device)
    run(a)
