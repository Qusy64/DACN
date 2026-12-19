"""Communication compression and server optimizers for the HC-FedIoV research harness.

Compression (applied to model deltas, never to raw weights):
  none       FP32 deltas (equivalent to sending FP32 weights).
  int8       symmetric INT8 quantization of every floating tensor's delta; per-row scale for
             tensors with >= 2 dims, per-tensor scale otherwise; error feedback.
  int8_topk  per-tensor top-k (fraction `topk`) sparsification of >= 2-D tensors, INT8 values,
             bitmask or 32-bit index list (whichever is smaller); error feedback. Tensors with
             < 2 dims (biases, BatchNorm statistics) stay dense INT8. Used only after `warmup`
             rounds; earlier rounds fall back to dense INT8.
Integer buffers (num_batches_tracked) are sent raw.

Error feedback: the part of a delta lost by compression is kept on the sender and added to
the next delta (Seide et al. 2014; Stich et al., NeurIPS 2018; Karimireddy et al., ICML 2019).
Sparse ternary-style top-k on non-IID FL: Sattler et al., IEEE TNNLS 2020.
Server optimizers on the pseudo-gradient (aggregate - global): FedAvgM (Hsu et al., 2019) and
FedAdam (Reddi et al., ICLR 2021). They act only on trainable parameters; buffers are averaged.
"""
import math

import torch


def fp32_bytes(state):
    return sum(t.numel() * t.element_size() for t in state.values())


def _int8_dense(x):
    if x.ndim >= 2:
        flat = x.reshape(x.shape[0], -1)
        scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
        decoded = ((flat / scale).round().clamp(-127, 127) * scale).reshape(x.shape)
        return decoded, x.numel() + 4 * x.shape[0]
    scale = x.abs().max().clamp_min(1e-12) / 127.0
    return (x / scale).round().clamp(-127, 127) * scale, x.numel() + 4


def _int8_topk(x, fraction):
    flat = x.reshape(-1)
    n = flat.numel()
    k = max(1, math.ceil(fraction * n))
    idx = flat.abs().topk(k).indices
    values = flat[idx]
    scale = values.abs().max().clamp_min(1e-12) / 127.0
    decoded = torch.zeros_like(flat)
    decoded[idx] = (values / scale).round().clamp(-127, 127) * scale
    return decoded.reshape(x.shape), k + min(math.ceil(n / 8), 4 * k) + 4


def encode(delta, residual, mode, fraction, sparse):
    """Compress a state delta in place of transmission. Returns (decoded delta, payload bytes).

    `residual` (dict, mutated) holds this sender's error-feedback memory.
    """
    decoded, total = {}, 0
    for key, d in delta.items():
        if not d.is_floating_point():
            decoded[key] = d
            total += d.numel() * d.element_size()
            continue
        if mode == 'none':
            decoded[key] = d
            total += d.numel() * 4
            continue
        x = d.float() + residual.get(key, 0.0)
        if mode == 'int8_topk' and sparse and x.ndim >= 2:
            dec, size = _int8_topk(x, fraction)
        elif mode in ('int8', 'int8_topk'):
            dec, size = _int8_dense(x)
        else:
            raise ValueError(f'unknown compression mode {mode}')
        residual[key] = x - dec
        decoded[key] = dec.to(d.dtype)
        total += size
    return decoded, total


def client_upload(trained, global_state, residual, mode, fraction, sparse):
    """Decoded state the server receives from one client, and its payload bytes."""
    delta = {k: (v - global_state[k]) if v.is_floating_point() else v for k, v in trained.items()}
    decoded, size = encode(delta, residual, mode, fraction, sparse)
    return {k: (global_state[k] + decoded[k]) if v.is_floating_point() else decoded[k]
            for k, v in trained.items()}, size


class ServerOptimizer:
    """Plain averaging, FedAvgM or FedAdam on trainable parameters of one model family."""

    def __init__(self, kind, param_names, lr=1.0, momentum=0.9, betas=(0.9, 0.99), tau=1e-3):
        self.kind, self.names, self.lr, self.momentum, self.betas, self.tau = kind, set(param_names), lr, momentum, betas, tau
        self.m, self.v = {}, {}

    def step(self, global_state, aggregate):
        if self.kind == 'avg':
            return {k: v.clone() for k, v in aggregate.items()}
        out = {}
        for key, value in aggregate.items():
            if key not in self.names or not value.is_floating_point():
                out[key] = value.clone()
                continue
            pseudo = value - global_state[key]
            if self.kind == 'momentum':
                self.m[key] = self.momentum * self.m.get(key, torch.zeros_like(pseudo)) + pseudo
                out[key] = global_state[key] + self.lr * self.m[key]
            elif self.kind == 'adam':
                b1, b2 = self.betas
                self.m[key] = b1 * self.m.get(key, torch.zeros_like(pseudo)) + (1 - b1) * pseudo
                self.v[key] = b2 * self.v.get(key, torch.zeros_like(pseudo)) + (1 - b2) * pseudo * pseudo
                out[key] = global_state[key] + self.lr * self.m[key] / (self.v[key].sqrt() + self.tau)
            else:
                raise ValueError(f'unknown server optimizer {self.kind}')
        return out


def server_broadcast(global_state, target, residual, mode, down_mode='int8', fraction=0.1, sparse=False):
    """New global state the clients hold after download, and its payload bytes.

    down_mode 'int8': dense INT8 delta. 'int8_topk': per-tensor top-k INT8 delta (downstream
    sparsification, Sattler et al.) once `sparse` is true. Server-side error feedback in both.
    The server keeps the decoded state as the canonical global model, so server and clients agree.
    """
    if mode == 'none':
        return {k: v.clone() for k, v in target.items()}, fp32_bytes(target)
    delta = {k: (v - global_state[k]) if v.is_floating_point() else v for k, v in target.items()}
    decoded, size = encode(delta, residual, down_mode, fraction, sparse)
    return {k: (global_state[k] + decoded[k]) if v.is_floating_point() else decoded[k]
            for k, v in target.items()}, size


def ema_update(ema, state, decay):
    """Deployment EMA of received global states; integer buffers follow the latest state.

    Every client receives the same global each round, so each client can keep this EMA
    locally: no extra communication, one extra model copy of memory.
    """
    if ema is None:
        return {k: v.clone() for k, v in state.items()}
    return {k: (decay * ema[k] + (1 - decay) * v) if v.is_floating_point() else v.clone() for k, v in state.items()}
