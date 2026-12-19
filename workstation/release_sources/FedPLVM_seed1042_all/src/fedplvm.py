"""
=============================================================================
Federated Learning Simulator: FedPLVM (Wang et al., NeurIPS 2024)
Title   : Taming Cross-Domain Representation Variance in Federated Prototype Learning
          with Heterogeneous Data Domains
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN Bus) & Trust-IoV (Inter-Vehicle V2X)
Core Mechanics (existing benchmark recipe; qualifications in the integration report):
  1. Parameter-Free FINCH Clustering:
     Self-contained First Integer Neighbor Clustering Hierarchy (FINCH) algorithm
     using cosine distance and graph connected components to extract multi-cluster
     centroids per class without manual hyperparameter tuning.
  2. Alpha-Sparsity Contrastive Loss (L_InfoNCE_alpha):
     Computes InfoNCE over global clustered prototypes pool:
     sim(z, g) = (cosine(z, g))^alpha / tau, mitigating representation variance.
  3. Representation Variance Correction Loss (L_corr):
     2 * MSE(cosine(z, g_bar_y), 1.0) pulls intra-class cosine similarity toward 1,
     counterbalancing alpha-concavity.
  4. Local Client Training Objective:
     L_total = L_CE + lambda * (L_InfoNCE_alpha + L_corr), where default lambda = 100.0,
     alpha = 0.25, tau = 0.07.
  5. Dual Server Aggregation:
     - Model weights averaged coordinate-wise via sample-weighted FedAvg.
     - Clustered prototypes aggregated via FINCH on server-collected local centroids.
  6. Inference:
     Standard global model classification head: y_hat = argmax Softmax(logits).
=============================================================================
"""

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# 1. PARAMETER-FREE FINCH CLUSTERING (CVPR 2019 / NEURIPS 2024)
# =============================================================================

def clust_rank(mat: np.ndarray, initial_rank=None, distance: str = "cosine"):
    s = mat.shape[0]
    if initial_rank is not None:
        orig_dist = []
    else:
        orig_dist = metrics.pairwise.pairwise_distances(mat, mat, metric=distance)
        np.fill_diagonal(orig_dist, 1e12)
        initial_rank = np.argmin(orig_dist, axis=1)

    A = sp.csr_matrix((np.ones_like(initial_rank, dtype=np.float32), (np.arange(0, s), initial_rank)), shape=(s, s))
    A = A + sp.eye(s, dtype=np.float32, format="csr")
    A = A @ A.T
    A = A.tolil()
    A.setdiag(0)
    return A, orig_dist


def get_clust(a, orig_dist, min_sim=None):
    if min_sim is not None and len(orig_dist) > 0:
        a[np.where((orig_dist * a.toarray()) > min_sim)] = 0
    num_clust, u = sp.csgraph.connected_components(csgraph=a, directed=True, connection="weak", return_labels=True)
    return u, num_clust


def cool_mean(M: np.ndarray, u: np.ndarray) -> np.ndarray:
    s = M.shape[0]
    un, nf = np.unique(u, return_counts=True)
    umat = sp.csr_matrix((np.ones(s, dtype="float32"), (np.arange(0, s), u)), shape=(s, len(un)))
    return (umat.T @ M) / nf[..., np.newaxis]


def get_merge(c, u, data):
    if len(c) != 0:
        _, ig = np.unique(c, return_inverse=True)
        c = u[ig]
    else:
        c = u
    mat = cool_mean(data, c)
    return c, mat


def FINCH(data: np.ndarray, initial_rank=None, req_clust=None, distance: str = "cosine",
          ensure_early_exit: bool = False, verbose: bool = False):
    data = data.astype(np.float32)
    s = data.shape[0]
    if s <= 1:
        c = np.zeros((s, 1), dtype=np.int64)
        return c, [s], c[:, 0] if req_clust is not None else None

    min_sim = None
    adj, orig_dist = clust_rank(data, initial_rank, distance)
    group, num_clust = get_clust(adj, [], min_sim)
    c, mat = get_merge([], group, data)

    if ensure_early_exit and orig_dist.shape[-1] > 2:
        min_sim = np.max(orig_dist * adj.toarray())

    exit_clust = 2
    c_ = c
    k = 1
    num_clust = [num_clust]

    while exit_clust > 1:
        adj, orig_dist = clust_rank(mat, initial_rank=None, distance=distance)
        u, num_clust_curr = get_clust(adj, orig_dist, min_sim)
        c_, mat = get_merge(c_, u, data)

        num_clust.append(num_clust_curr)
        c = np.column_stack((c, c_))
        exit_clust = num_clust[-2] - num_clust_curr

        if num_clust_curr == 1 or exit_clust < 1:
            num_clust = num_clust[:-1]
            c = c[:, :-1]
            break
        k += 1

    return c, num_clust, None


def cluster_protos_finch(protos_dict: dict[int, list[np.ndarray]]) -> tuple[dict[int, list[np.ndarray]], float]:
    agg_protos = {}
    total_clusters = 0
    for label, proto_list in protos_dict.items():
        if len(proto_list) == 0:
            continue
        proto_arr = np.stack(proto_list).astype(np.float32)
        if len(proto_arr) <= 2:
            agg_protos[label] = [np.mean(proto_arr, axis=0)]
            total_clusters += 1
            continue

        c, num_clust, _ = FINCH(proto_arr, distance="cosine", ensure_early_exit=False, verbose=False)
        labels_partition = c if c.ndim == 1 else c[:, -1]
        unique_clusters = np.unique(labels_partition)
        cluster_centers = []
        for cl_idx in unique_clusters:
            mask = (labels_partition == cl_idx)
            center = np.mean(proto_arr[mask], axis=0)
            cluster_centers.append(center)

        agg_protos[label] = cluster_centers
        total_clusters += len(cluster_centers)

    avg_clusters = total_clusters / max(1, len(protos_dict))
    return agg_protos, avg_clusters


def local_cluster_collect(local_cluster_protos: dict[int, dict[int, list[np.ndarray]]]) -> dict[int, list[np.ndarray]]:
    global_collected = {}
    for cid, client_dict in local_cluster_protos.items():
        for label, proto_centers in client_dict.items():
            if label not in global_collected:
                global_collected[label] = []
            for center in proto_centers:
                global_collected[label].append(center)
    return global_collected


def proto_aggregation_cluster(global_cluster_protos: dict[int, list[np.ndarray]]) -> dict[int, np.ndarray]:
    global_avg = {}
    for label, center_list in global_cluster_protos.items():
        if len(center_list) > 1:
            global_avg[label] = np.mean(np.stack(center_list), axis=0)
        elif len(center_list) == 1:
            global_avg[label] = np.array(center_list[0])
    return global_avg


# ADDITIONAL CLASSIFIER: CANONICAL COMPACT DAGSNET
"""Resource-conscious DAGSNet reconstruction, Khan et al., Sci Rep15:12236.

Preserves Eqs38-50 and the stated BN/dropout/attention/pruning/quantization.
Widths, depths, attention form and compression policy are explicit assumptions.
INT8-grid training uses FP32 kernels; packed export stores actual INT8 weights.
No claim of recovered author code or reproduction of the full EDL-CMSO pipeline.
"""

DAGSNET_CONFIG = {
    "classifier": "DAGSNet", "configuration_id": "dagsnet_compact_native16_v2",
    "source_doi": "10.1038/s41598-025-94445-9", "author_code_recovered": False,
    "input": "B1WF_native_numeric_no_resize_or_scale_change",
    "branch_order": ["DenseNet_style", "GoogLeNet_style", "AlexNet_style", "SqueezeNet_style"],
    "dense": {"stem": 16, "growth": 8, "blocks": [2, 2, 2], "bottleneck": 32, "compression": 0.5},
    "inception": {"stem": [16, 24], "modules": 3, "kernels": [1, 3, 5], "pool_path": True},
    "alex": {"channels": [16, 24, 32, 32, 32], "kernels": [3, 3, 3, 3, 3], "pool_after": [1, 2, 5]},
    "squeeze": {"stem": 16, "fire_modules": 8, "final_channels": 32, "global_average_pool": True},
    "attention": "per_branch_squeeze_excitation_ratio8_min_hidden4",
    "fusion": "flatten_four_branch_maps_then_concatenate",
    "raw_feature_dim_for_canonical_inputs": 864, "latent_dim": 128,
    "projection": "Linear128_ReLU_Dropout0.2", "head": "Linear128toC_logits_predict_proba_softmax",
    "pruning": {"fraction": 0.1, "kind": "layerwise_unstructured_magnitude", "schedule": "effective_mask_each_forward", "master_parameters_retained": True},
    "quantization": {"bits": 8, "kind": "symmetric_per_output_weight_only_Conv_and_Linear", "training": "straight_through_quantize_dequantize", "compute": "FP32_dense", "packed_export": "actual_int8_weights_float32_scales", "BN_bias_activations": "FP32"},
    "pretrained_weights": False,
    "initialization": "Conv_Kaiming_normal_BN1_bias0_Linear_defaults",
    "training": "existing_FedCD_losses_and_Adam_lr0.001_user_batch64",
    "excluded_full_pipeline": ["CMSO", "DWT", "ViT", "GAT", "cryptography"],
}

def _dags_weight_components(weight):
    absolute = weight.detach().abs()
    count = int(weight.numel() * DAGSNET_CONFIG["pruning"]["fraction"])
    mask = absolute > absolute.flatten().kthvalue(count).values if count else torch.ones_like(weight, dtype=torch.bool)
    pruned = weight * mask
    scale = pruned.detach().abs().amax(tuple(range(1, weight.ndim)), keepdim=True).clamp_min(1e-8) / 127
    integer = (pruned.detach() / scale).round().clamp(-127, 127).to(torch.int8)
    return pruned, integer, scale, mask

def _dags_weight(weight):
    pruned, integer, scale, _ = _dags_weight_components(weight)
    return pruned, integer, scale

class DAGSWeight:
    compression_frozen = False

    def _apply(self, fn, recurse=True):
        # Derived device-local tensors must not survive device/dtype changes.
        self.__dict__.pop("_dags_cache", None)
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self.__dict__.pop("_dags_cache", None)
        return super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self):
        state = super().__getstate__()
        # Client copies need their own cache, not copies of server GPU tensors.
        state.pop("_dags_cache", None)
        return state

    def effective_weight(self):
        if self.compression_frozen:
            return self.weight
        weight = self.weight
        key = (weight._version, weight.data_ptr(), weight.device, weight.dtype, tuple(weight.shape))
        cache = self.__dict__.get("_dags_cache")
        if cache is None or cache[0] != key:
            with torch.no_grad():
                _, integer, scale, mask = _dags_weight_components(weight)
                cache = (key, integer.to(weight.dtype) * scale, mask)
            self._dags_cache = cache
        if not torch.is_grad_enabled() or not weight.requires_grad:
            return cache[1]
        # Preserve the same STE gradient on every training forward.
        pruned = weight * cache[2]
        return cache[1] + (pruned - pruned.detach())

class DAGSConv(DAGSWeight, nn.Conv2d):
    def forward(self, x):
        return self._conv_forward(x, self.effective_weight(), self.bias)

class DAGSLinear(DAGSWeight, nn.Linear):
    def forward(self, x):
        return F.linear(x, self.effective_weight(), self.bias)

def _dags_conv(inputs, outputs, kernel=3, padding=1, bn=True):
    layers = [DAGSConv(inputs, outputs, kernel, padding=padding, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(outputs))
    return nn.Sequential(*layers, nn.ReLU())

class DAGSDenseLayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(nn.BatchNorm2d(channels), nn.ReLU(), DAGSConv(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), DAGSConv(32, 8, 3, padding=1, bias=False))
    def forward(self, earlier):
        return self.body(torch.cat(earlier, dim=1))

class DAGSDenseBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.ModuleList([DAGSDenseLayer(channels), DAGSDenseLayer(channels + 8)])
    def forward(self, x):
        earlier = [x]
        for layer in self.layers:
            earlier.append(layer(earlier))
        return torch.cat(earlier, dim=1)

class DAGSInception(nn.Module):
    def __init__(self, inputs, c1, r3, c3, r5, c5, pool):
        super().__init__()
        self.paths = nn.ModuleList([
            _dags_conv(inputs, c1, 1, 0),
            nn.Sequential(_dags_conv(inputs, r3, 1, 0), _dags_conv(r3, c3, 3, 1)),
            nn.Sequential(_dags_conv(inputs, r5, 1, 0), _dags_conv(r5, c5, 5, 2)),
            nn.Sequential(nn.MaxPool2d(3, 1, 1), _dags_conv(inputs, pool, 1, 0)),
        ])
    def forward(self, x):
        return torch.cat([path(x) for path in self.paths], dim=1)

class DAGSFire(nn.Module):
    def __init__(self, inputs, squeeze, expand):
        super().__init__()
        self.squeeze = _dags_conv(inputs, squeeze, 1, 0, False)
        self.expand = nn.ModuleList([_dags_conv(squeeze, expand, 1, 0, False), _dags_conv(squeeze, expand, 3, 1, False)])
    def forward(self, x):
        squeezed = self.squeeze(x)
        return torch.cat([path(squeezed) for path in self.expand], dim=1)

class DAGSAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(4, channels // 8)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), DAGSConv(channels, hidden, 1), nn.ReLU(), DAGSConv(hidden, channels, 1), nn.Sigmoid())
    def forward(self, x):
        return x * self.gate(x)

class DAGSNet(nn.Module):
    def __init__(self, window_size=16, n_features=8, n_classes=6):
        super().__init__()
        if min(window_size, n_features) < 1 or n_classes < 2:
            raise ValueError("Invalid DAGSNet dimensions")
        self.window_size, self.n_features, self.n_classes = window_size, n_features, n_classes
        self.latent_dim = 128
        raw = 96 * ((window_size + 3) // 4) * ((n_features + 3) // 4) + 32 * ((window_size + 7) // 8) * ((n_features + 7) // 8) + 32
        self.feature_dims = (raw, 128)
        dense = nn.Sequential(_dags_conv(1, 16), DAGSDenseBlock(16), _dags_conv(32, 16, 1, 0), nn.AvgPool2d(2, ceil_mode=True), DAGSDenseBlock(16), _dags_conv(32, 16, 1, 0), nn.AvgPool2d(2, ceil_mode=True), DAGSDenseBlock(16), nn.BatchNorm2d(32), nn.ReLU())
        google = nn.Sequential(_dags_conv(1, 16), nn.MaxPool2d(3, 2, 1), _dags_conv(16, 24, 1, 0), DAGSInception(24, 8, 8, 12, 4, 4, 8), DAGSInception(32, 12, 12, 16, 4, 8, 12), nn.MaxPool2d(3, 2, 1), DAGSInception(48, 16, 16, 24, 8, 8, 16))
        alex_layers, inputs = [], 1
        for index, outputs in enumerate([16, 24, 32, 32, 32], 1):
            alex_layers.append(_dags_conv(inputs, outputs, bn=False))
            if index in (1, 2, 5):
                alex_layers.append(nn.MaxPool2d(3, 2, 1))
            inputs = outputs
        squeeze = nn.Sequential(_dags_conv(1, 16, bn=False), nn.MaxPool2d(3, 2, 1), DAGSFire(16, 4, 8), DAGSFire(16, 4, 8), nn.MaxPool2d(3, 2, 1), DAGSFire(16, 4, 12), DAGSFire(24, 4, 12), nn.MaxPool2d(3, 2, 1), DAGSFire(24, 6, 16), DAGSFire(32, 6, 16), DAGSFire(32, 8, 24), DAGSFire(48, 8, 24), _dags_conv(48, 32, 1, 0, False), nn.AdaptiveAvgPool2d(1))
        self.branches = nn.ModuleList([dense, google, nn.Sequential(*alex_layers), squeeze])
        self.attention = nn.ModuleList([DAGSAttention(c) for c in (32, 64, 32, 32)])
        self.encoder, self.head = DAGSLinear(raw, 128), DAGSLinear(128, n_classes)
        self.dropout = nn.Dropout(0.2)
        for module in self.modules():
            if isinstance(module, DAGSConv):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def adapt_input(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.window_size, self.n_features):
            raise ValueError("DAGSNet expects configured (batch,window,features)")
        return x.unsqueeze(1)

    def forward_features(self, x):
        image = self.adapt_input(x)
        early = torch.cat([gate(branch(image)).flatten(1) for branch, gate in zip(self.branches, self.attention)], dim=1)
        return early, self.dropout(F.relu(self.encoder(early)))

    def extract_features(self, x):
        return self.forward_features(x)[1]

    def forward(self, x):
        _, latent = self.forward_features(x)
        return self.head(latent), latent

    def predict_proba(self, x):
        return self(x)[0].softmax(dim=-1)

    @torch.no_grad()
    def compressed_state_dict(self):
        state = {name: value.detach().cpu().clone() for name, value in self.state_dict().items()}
        for name, module in self.named_modules():
            if isinstance(module, (DAGSConv, DAGSLinear)):
                _, integer, scale = _dags_weight(module.weight)
                state[name + ".weight"] = {"int8": integer.cpu(), "scale": scale.cpu()}
        return {"configuration": DAGSNET_CONFIG, "model_state_dict": state}

    @torch.no_grad()
    def load_compressed_state_dict(self, packed):
        if packed["configuration"] != DAGSNET_CONFIG:
            raise ValueError("DAGSNet compression configuration mismatch")
        state = {name: value["int8"].float() * value["scale"] if isinstance(value, dict) else value for name, value in packed["model_state_dict"].items()}
        self.load_state_dict(state, strict=True)
        for module in self.modules():
            if isinstance(module, (DAGSConv, DAGSLinear)):
                module.compression_frozen = True
        return self.eval().requires_grad_(False)


# =============================================================================
# 2. CANONICAL STANDARDIZED ARCHITECTURES (~130k - 160k params)
# =============================================================================

class StandardMLP(nn.Module):
    """Standardized Multi-Layer Perceptron (~134k params, identical to centralized baseline)."""
    def __init__(self, in_features: int = 128, n_classes: int = 6, dropout: float = 0.2):
        super().__init__()
        self.latent_dim = 128
        self.n_classes = n_classes
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),

            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        logits = self.head(z)
        return logits, z


class Standard1DCNN(nn.Module):
    """Standardized 1-D CNN (~160k params, identical to FedAvg/FedProto/FedNH)."""
    def __init__(self, window_size: int = 16, n_features: int = 8, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.window_size = window_size
        self.latent_dim = 128
        self.n_classes = n_classes
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        feats = self.conv_blocks(x)
        return self.encoder(feats)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        logits = self.head(z)
        return logits, z


class StandardGRU(nn.Module):
    """Standardized 2-Layer Canonical GRU with Dual Pooling (~147k params, identical to FedAvg/FedProto/FedNH)."""
    def __init__(
        self,
        n_features: int = 8,
        n_classes: int = 6,
        hidden_dim: int = 112,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.latent_dim = 128
        self.n_classes = n_classes
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
        )
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        self.gru.flatten_parameters()
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        max_pooled = out.max(dim=1)[0]
        pooled = torch.cat([last_step, max_pooled], dim=-1)
        return self.encoder(pooled)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        logits = self.head(z)
        return logits, z


class LightweightBERT(nn.Module):
    """
    Lightweight BERT Transformer Encoder for IoV Intrusion Detection (~3.20M params).
    Strictly adheres to the Fed-CALiBER architectural specifications:
      4 Transformer encoder layers, d_model=256, 4 heads, d_ff=1024, GELU activations.
    Standardized to interface with DACN canonical benchmark (latent_dim=128).
    """
    def __init__(
        self,
        window_size: int = 16,
        n_features: int = 8,
        n_classes: int = 6,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 1024,
        n_layers: int = 4,
        latent_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window_size = window_size
        self.n_features = n_features
        self.n_classes = n_classes
        self.d_model = d_model
        self.latent_dim = latent_dim

        self.input_projection = nn.Linear(n_features, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.pos_embedding = nn.Parameter(torch.zeros(1, window_size + 1, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.emb_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.encoder = nn.Sequential(
            nn.Linear(d_model, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(latent_dim, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        B, W, D = x.shape
        x_proj = self.input_projection(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_seq = torch.cat([cls_tokens, x_proj], dim=1)
        x_seq = x_seq + self.pos_embedding[:, : W + 1, :]
        x_seq = self.emb_dropout(x_seq)
        enc_out = self.transformer_encoder(x_seq)
        cls_rep = enc_out[:, 0, :]
        z = self.encoder(cls_rep)
        return z

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, W, D = x.shape
        x_proj = self.input_projection(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_seq = torch.cat([cls_tokens, x_proj], dim=1)
        x_seq = x_seq + self.pos_embedding[:, : W + 1, :]
        x_seq = self.emb_dropout(x_seq)
        enc_out = self.transformer_encoder(x_seq)
        cls_rep = enc_out[:, 0, :]
        z = self.encoder(cls_rep)
        return cls_rep, z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        logits = self.head(z)
        return logits, z


class EXLSTMCell(nn.Module):
    """ReLU LSTM recurrence plus the paper's input-gated hidden interpolation."""
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.weight_ih = nn.Parameter(torch.empty(4 * hidden_dim, input_dim))
        self.weight_hh = nn.Parameter(torch.empty(4 * hidden_dim, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(4 * hidden_dim))
        nn.init.xavier_uniform_(self.weight_ih)
        nn.init.orthogonal_(self.weight_hh)
        # Keras-style unit forget bias; initialization is not specified by paper.
        with torch.no_grad():
            self.bias[hidden_dim:2 * hidden_dim].fill_(1.0)

    def forward(self, x, h_prev, c_prev):
        gates = F.linear(x, self.weight_ih, self.bias) + F.linear(h_prev, self.weight_hh)
        ing, fog, candidate, out = gates.chunk(4, dim=-1)
        ing, fog, out = ing.sigmoid(), fog.sigmoid(), out.sigmoid()
        c = fog * c_prev + ing * F.relu(candidate)
        h = out * F.relu(c)
        his = (1 - ing) * h_prev + ing * h
        return h, c, his


class EXLSTMBidirectionalLayer(nn.Module):
    """Aligned forward/backward interpolated hidden outputs at every frame."""
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.forward_cell = EXLSTMCell(input_dim, hidden_dim)
        self.backward_cell = EXLSTMCell(input_dim, hidden_dim)

    def forward(self, x):
        batch, steps, _ = x.shape
        h_f = x.new_zeros(batch, self.hidden_dim)
        c_f = x.new_zeros(batch, self.hidden_dim)
        h_b, c_b = h_f.clone(), c_f.clone()
        forward, backward = [], []
        for t in range(steps):
            h_f, c_f, his_f = self.forward_cell(x[:, t], h_f, c_f)
            forward.append(his_f)
            h_b, c_b, his_b = self.backward_cell(x[:, steps - 1 - t], h_b, c_b)
            backward.append(his_b)
        forward = torch.stack(forward, dim=1)
        backward = torch.stack(backward[::-1], dim=1)
        return forward, backward


class EXLSTM(nn.Module):
    """Paper-guided EX-LSTM backbone with raw128 features and a linear class head."""
    def __init__(self, window_size: int = 16, n_features: int = 8,
                 n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.window_size = window_size
        self.n_features = n_features
        self.latent_dim = 128
        self.feature_dims = (128, 128)
        self.layer1 = EXLSTMBidirectionalLayer(n_features, 64)
        self.layer2 = EXLSTMBidirectionalLayer(128, 32)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.Linear(64, self.latent_dim)
        self.head = nn.Linear(self.latent_dim, n_classes)

    def encode_sequence(self, x):
        if x.ndim != 3 or x.shape[1] != self.window_size or x.shape[2] != self.n_features:
            raise ValueError("EXLSTM expects (batch, configured_window_size, configured_features)")
        first_f, first_b = self.layer1(x)
        first = torch.cat((first_f, first_b), dim=-1)
        second_f, second_b = self.layer2(first)
        scores = (second_f * second_b).sum(dim=-1)
        attention = F.softmax(scores, dim=1)
        second = torch.cat((second_f, second_b), dim=-1)
        context = (attention.unsqueeze(-1) * second).sum(dim=1)
        return first, second, attention, context

    def forward_features(self, x):
        first, _, _, context = self.encode_sequence(x)
        # Retain the shared two-level feature interface for this backbone.
        early = first.mean(dim=1)
        latent = self.encoder(self.dropout(context))
        return early, latent

    def extract_features(self, x):
        return self.forward_features(x)[1]

    def forward(self, x):
        _, latent = self.forward_features(x)
        # FedPLVM uses the logits for CE and raw latent features for its losses.
        return self.head(latent), latent


# =============================================================================
# 3. METRICS FROM CONFUSION MATRIX (7 CANONICAL METRICS + MCC)
# =============================================================================

def metrics_from_confusion_matrix(cm_tensor: torch.Tensor, label_names: list[str]) -> dict:
    cm = cm_tensor.numpy().astype(np.float64)
    total_samples = float(cm.sum())

    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = total_samples - (tp + fn + fp)
    support = cm.sum(axis=1)

    prec_den = tp + fp
    rec_den = tp + fn
    prec_arr = np.divide(tp, prec_den, out=np.zeros_like(tp), where=(prec_den > 0))
    rec_arr = np.divide(tp, rec_den, out=np.zeros_like(tp), where=(rec_den > 0))
    f1_den = prec_arr + rec_arr
    f1_arr = np.divide(2.0 * prec_arr * rec_arr, f1_den, out=np.zeros_like(f1_den), where=(f1_den > 0))

    fpr_den = fp + tn
    fnr_den = fn + tp
    fpr_arr = np.divide(fp, fpr_den, out=np.zeros_like(fp), where=(fpr_den > 0))
    fnr_arr = np.divide(fn, fnr_den, out=np.zeros_like(fn), where=(fnr_den > 0))

    accuracy = float(tp.sum() / max(1.0, total_samples))
    macro_prec = float(np.mean(prec_arr))
    macro_rec = float(np.mean(rec_arr))
    macro_f1 = float(np.mean(f1_arr))

    weighted_prec = float(np.sum(prec_arr * support) / max(1.0, total_samples))
    weighted_rec = float(np.sum(rec_arr * support) / max(1.0, total_samples))
    weighted_f1 = float(np.sum(f1_arr * support) / max(1.0, total_samples))

    c = float(tp.sum())
    s = total_samples
    p_k = cm.sum(axis=0)
    t_k = cm.sum(axis=1)
    cov_xy = c * s - float(np.dot(p_k, t_k))
    cov_xx = s * s - float(np.dot(p_k, p_k))
    cov_yy = s * s - float(np.dot(t_k, t_k))
    denom = np.sqrt(max(0.0, cov_xx * cov_yy))
    mcc = float(cov_xy / denom) if denom > 0 else 0.0

    per_class = {}
    for i, cls in enumerate(label_names):
        per_class[cls] = {
            "precision": float(prec_arr[i]),
            "recall": float(rec_arr[i]),
            "f1-score": float(f1_arr[i]),
            "FPR": float(fpr_arr[i]),
            "FNR": float(fnr_arr[i]),
            "support": int(support[i]),
        }

    return {
        "accuracy": accuracy,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_prec,
        "weighted_recall": weighted_rec,
        "weighted_f1": weighted_f1,
        "micro_precision": accuracy,
        "micro_recall": accuracy,
        "micro_f1": accuracy,
        "mcc": mcc,
        "macro_fpr": float(np.mean(fpr_arr)),
        "macro_fnr": float(np.mean(fnr_arr)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# =============================================================================
# 4. FEDPLVM LOSS MODULES (NEURIPS 2024)
# =============================================================================

class FedPLVMInfoNCEAlphaLoss(nn.Module):
    """
    Alpha-sparsity contrastive loss over global clustered prototypes (Eq. 4).
    Author-code structure with the existing signed-cosine clamp adaptation.
    """
    def __init__(self, alpha: float = 0.25, tau: float = 0.07):
        super().__init__()
        self.alpha = alpha
        self.tau = tau

    def forward(self, features: torch.Tensor, labels: torch.Tensor,
                global_cluster_protos: dict[int, list[np.ndarray]]) -> torch.Tensor:
        device = features.device
        proto_list = []
        proto_keys = []
        for label, p_list in global_cluster_protos.items():
            for p in p_list:
                proto_list.append(torch.as_tensor(p, dtype=torch.float32, device=device))
                proto_keys.append(label)

        if len(proto_list) == 0:
            return torch.tensor(0.0, device=device)

        protos_tensor = torch.stack(proto_list, dim=0)
        proto_keys_t = torch.tensor(proto_keys, dtype=torch.long, device=device)

        feats_norm = F.normalize(features, p=2, dim=1)
        protos_norm = F.normalize(protos_tensor, p=2, dim=1)
        sim = torch.matmul(feats_norm, protos_norm.t())

        sim_clamped = torch.clamp(sim, min=1e-7, max=1.0)
        sim_alpha = sim_clamped.pow(self.alpha) / self.tau

        sim_max, _ = torch.max(sim_alpha, dim=1, keepdim=True)
        exp_logits = torch.exp(sim_alpha - sim_max.detach())
        sum_exp_logits = exp_logits.sum(dim=1, keepdim=True) + 1e-8

        labels_exp = labels.unsqueeze(1)
        proto_keys_exp = proto_keys_t.unsqueeze(0)
        mask = (labels_exp == proto_keys_exp).float()

        pos_logits = exp_logits * mask
        sum_pos_logits = pos_logits.sum(dim=1, keepdim=True)

        valid_samples = (mask.sum(dim=1, keepdim=True) > 0)
        ratio = (sum_pos_logits + 1e-8) / sum_exp_logits
        loss_per_sample = -torch.log(torch.clamp(ratio, min=1e-8))

        if valid_samples.sum() > 0:
            return (loss_per_sample * valid_samples.float()).sum() / valid_samples.float().sum()
        else:
            return torch.tensor(0.0, device=device)


class FedPLVMCorrectionLoss(nn.Module):
    """
    Representation Variance Correction Loss: 2 * MSE(cosine(z, g_bar_y), 1.0).
    Pulls intra-class cosine similarity toward 1, counterbalancing alpha-concavity.
    Faithful to author's criterion_correction in utils/update.py.
    """
    def __init__(self):
        super().__init__()

    def forward(self, features: torch.Tensor, labels: torch.Tensor,
                global_avg_protos: dict[int, np.ndarray]) -> torch.Tensor:
        device = features.device
        if len(global_avg_protos) == 0:
            return torch.tensor(0.0, device=device)

        bs = features.shape[0]
        target_protos = []
        valid_indices = []
        for i in range(bs):
            lbl = labels[i].item()
            if lbl in global_avg_protos:
                target_protos.append(torch.as_tensor(global_avg_protos[lbl], dtype=torch.float32, device=device))
                valid_indices.append(i)

        if len(valid_indices) == 0:
            return torch.tensor(0.0, device=device)
            
        target_protos_t = torch.stack(target_protos, dim=0)
        feat_subset = features[valid_indices]

        cos_sim = F.cosine_similarity(feat_subset, target_protos_t, dim=1)
        ones = torch.ones_like(cos_sim)
        loss = 2.0 * F.mse_loss(cos_sim, ones)
        return loss


# =============================================================================
# 5. DATASET & PREPROCESSING PIPELINE
# =============================================================================

def preprocess_trust_iov_df(df: pd.DataFrame, reference_df: pd.DataFrame = None) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    ref = reference_df if reference_df is not None else df

    id_cols = ["Trustor", "Trustee"]
    for col in id_cols:
        if col in df.columns:
            df[col] = (pd.to_numeric(df[col], errors="coerce").fillna(0.0) / 100.0).astype(np.float32)

    norm_cols = ["Experience of Interaction", "Frequency of Interaction", "Timeliness of Interaction", "Quality of Received Message"]
    for col in norm_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            min_val = ref[col].min()
            max_val = ref[col].max()
            if max_val > min_val:
                df[col] = ((df[col] - min_val) / (max_val - min_val)).astype(np.float32)
            else:
                df[col] = 0.0

    if "Total Trust" in df.columns:
        df["Total Trust"] = pd.to_numeric(df["Total Trust"], errors="coerce").fillna(ref["Total Trust"].median()).astype(np.float32)
    return df


def resolve_paths(dataset: str, num_clients: int = 10) -> tuple[Path, Path, Path, Path]:
    tr_name = "ciciov2024_train.csv" if dataset == "ciciov" else "trust_iov_train.csv"
    te_name = "ciciov2024_test.csv" if dataset == "ciciov" else "trust_iov_test.csv"

    kaggle_input = Path("/kaggle/input/")
    kaggle_proc = Path("/kaggle/working/processed/")
    local_proc = Path("data/processed/")
    local_raw = Path("data/raw/")

    tr_file, te_file = None, None
    if kaggle_input.exists():
        tr_matches = list(kaggle_input.glob(f"**/{tr_name}"))
        te_matches = list(kaggle_input.glob(f"**/{te_name}"))
        if tr_matches and te_matches:
            tr_file, te_file = tr_matches[0], te_matches[0]

    if tr_file is None or te_file is None:
        for candidate_dir in [kaggle_proc, local_proc, local_raw]:
            if (candidate_dir / tr_name).exists() and (candidate_dir / te_name).exists():
                tr_file, te_file = candidate_dir / tr_name, candidate_dir / te_name
                break

    if tr_file is None or te_file is None:
        raise FileNotFoundError(f"Could not resolve train/test CSVs for dataset: {dataset} ({tr_name}, {te_name})")

    part_dir = None
    if kaggle_input.exists():
        part_matches = list(kaggle_input.glob(f"**/federated_partitions/{dataset}/k{num_clients}"))
        if part_matches:
            part_dir = part_matches[0]

    if part_dir is None:
        for candidate_dir in [
            Path(f"/kaggle/working/federated_partitions/{dataset}/k{num_clients}/"),
            Path(f"reports/partitions/{dataset}/k{num_clients}/"),
            Path(f"data/partitions/{dataset}/k{num_clients}/")
        ]:
            if candidate_dir.exists():
                part_dir = candidate_dir
                break

    if part_dir is None:
        part_dir = Path(f"/kaggle/working/federated_partitions/{dataset}/k{num_clients}/")

    out_dir = Path(f"/kaggle/working/federated_results/{dataset}/k{num_clients}/")
    if not Path("/kaggle/working/").exists():
        out_dir = Path(f"reports/federated_results/{dataset}/k{num_clients}/")
    return tr_file, te_file, part_dir, out_dir


class SlidingWindowDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_cols: list, target_col: str, window_size: int, stride: int, label_encoder: LabelEncoder):
        self.window_size = window_size
        self.X = df[feature_cols].values.astype(np.float32)
        if target_col in df.columns:
            vals = df[target_col].values
            try:
                is_int = pd.api.types.is_integer_dtype(df[target_col]) or np.issubdtype(vals.dtype, np.integer)
            except Exception:
                is_int = False
            if is_int:
                self.y = vals.astype(np.int64)
            elif hasattr(label_encoder, "transform"):
                self.y = label_encoder.transform(vals.astype(str)).astype(np.int64)
            else:
                self.y = vals.astype(np.int64)
        else:
            self.y = np.zeros(len(self.X), dtype=np.int64)

        n_rows = len(self.X)
        if n_rows < window_size:
            self.starts = np.array([], dtype=np.int64)
        else:
            self.starts = np.arange(0, n_rows - window_size + 1, stride)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        end = start + self.window_size
        x_win = self.X[start:end]
        y_win = self.y[end - 1]
        return torch.from_numpy(x_win), torch.tensor(y_win, dtype=torch.long)


# =============================================================================
# 6. CLIENT & SERVER MODULES (FEDPLVM)
# =============================================================================

class FedPLVMClient:
    def __init__(self, client_id: int, dataset: Dataset, batch_size: int = 512, lr: float = 1e-3,
                 lamb: float = 100.0, device: str = "cuda"):
        self.client_id = client_id
        self.dataset = dataset
        self.batch_size = batch_size
        self.lr = lr
        self.lamb = lamb
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=(device == "cuda")
        )

    def train_epoch(self, model: nn.Module, global_cluster_protos: dict[int, list[np.ndarray]],
                    global_avg_protos: dict[int, np.ndarray], criterion_alpha: FedPLVMInfoNCEAlphaLoss,
                    criterion_corr: FedPLVMCorrectionLoss) -> float:
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)
        total_loss = 0.0
        batches = 0

        for x_b, y_b in self.loader:
            if len(x_b) < 2:
                continue
            x_b, y_b = x_b.to(self.device, non_blocking=True), y_b.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            logits, z = model(x_b)
            loss_ce = F.cross_entropy(logits, y_b)

            if global_cluster_protos and len(global_cluster_protos) > 0:
                loss_alpha = criterion_alpha(z, y_b, global_cluster_protos)
                loss_corr = criterion_corr(z, y_b, global_avg_protos)
                loss_reg = loss_alpha + loss_corr
            else:
                loss_reg = torch.tensor(0.0, device=self.device)

            loss = loss_ce + self.lamb * loss_reg
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            batches += 1

        return total_loss / max(1, batches)

    def extract_features_and_cluster(self, model: nn.Module, max_samples_per_class: int = 1500) -> dict[int, list[np.ndarray]]:
        model.eval()
        protos_dict = {}
        with torch.no_grad():
            for x_b, y_b in self.loader:
                x_b = x_b.to(self.device, non_blocking=True)
                _, feats = model(x_b)
                feats_np = feats.detach().cpu().numpy()
                y_np = y_b.numpy()
                for feat, label in zip(feats_np, y_np):
                    l_int = int(label)
                    if l_int not in protos_dict:
                        protos_dict[l_int] = []
                    if len(protos_dict[l_int]) < max_samples_per_class:
                        protos_dict[l_int].append(feat)

        local_cluster_dict, _ = cluster_protos_finch(protos_dict)
        return local_cluster_dict


class FedPLVMServer:
    def __init__(self, global_model: nn.Module, num_classes: int, latent_dim: int = 128, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.global_model = global_model.to(self.device)
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.global_cluster_protos = {}
        self.global_avg_protos = {}
        self.feature_cols = []

    def aggregate(self, client_models: list[nn.Module], client_weights: list[int],
                  client_cluster_protos: list[dict[int, list[np.ndarray]]]):
        total_samples = sum(client_weights)
        new_state = {}
        for k in self.global_model.state_dict().keys():
            t_stack = torch.stack([
                m.state_dict()[k].to(self.device).float() * (w / total_samples)
                for m, w in zip(client_models, client_weights)
            ], dim=0)
            new_state[k] = t_stack.sum(dim=0).to(self.global_model.state_dict()[k].dtype)
        self.global_model.load_state_dict(new_state)

        local_cluster_dict_by_client = {cid: protos for cid, protos in enumerate(client_cluster_protos)}
        global_collected = local_cluster_collect(local_cluster_dict_by_client)
        self.global_cluster_protos, _ = cluster_protos_finch(global_collected)
        self.global_avg_protos = proto_aggregation_cluster(self.global_cluster_protos)


def evaluate_global_model(model: nn.Module, test_loader: DataLoader, num_classes: int,
                          label_names: list[str], device: torch.device) -> tuple[float, float, dict]:
    model.eval()
    all_preds = []
    all_targets = []
    total_test_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b, y_b = x_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
            logits, _ = model(x_b)
            loss = F.cross_entropy(logits, y_b)
            total_test_loss += loss.item()
            num_batches += 1

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_b.cpu().numpy())

    all_preds_t = torch.tensor(all_preds, dtype=torch.long)
    all_targets_t = torch.tensor(all_targets, dtype=torch.long)

    cm_tensor = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(all_targets_t, all_preds_t):
        cm_tensor[t, p] += 1

    metrics = metrics_from_confusion_matrix(cm_tensor, label_names)
    avg_loss = total_test_loss / max(1, num_batches)
    metrics["loss"] = avg_loss
    return avg_loss, metrics["accuracy"], metrics


# =============================================================================
# 7. BENCHMARK SIMULATION HARNESS
# =============================================================================

def run_fedplvm_simulation(
    mode: str,
    num_clients: int,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    alpha_sparsity: float,
    tau: float,
    lamb: float,
    model_name: str,
    window_size: int,
    train_stride: int,
    feature_cols: list[str],
    target_col: str,
    train_df: pd.DataFrame,
    test_dataset: Dataset,
    partition_map: dict,
    label_names: list[str],
    le: LabelEncoder,
    device: str,
    seed: int,
    dataset_name: str,
    out_dir: Path,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_classes = len(label_names)

    print(f"\n{'=' * 80}", flush=True)
    print(f"  RUNNING FEDPLVM: {model_name.upper()} | {dataset_name.upper()} | {mode.upper()}", flush=True)
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}", flush=True)
    print(f"  FedPLVM Hyperparams: alpha-sparsity={alpha_sparsity} | tau={tau} | lambda={lamb}", flush=True)
    print(f"  Device: {device}", flush=True)
    print(f"{'=' * 80}", flush=True)

    if model_name == "StandardMLP":
        in_dim = len(feature_cols) * window_size
        global_model = StandardMLP(in_features=in_dim, n_classes=num_classes)
    elif model_name == "Standard1DCNN":
        global_model = Standard1DCNN(window_size=window_size, n_features=len(feature_cols), n_classes=num_classes)
    elif model_name == "StandardGRU":
        global_model = StandardGRU(n_features=len(feature_cols), n_classes=num_classes)
    elif model_name == "LightweightBERT":
        global_model = LightweightBERT(window_size=window_size, n_features=len(feature_cols), n_classes=num_classes)
    elif model_name == "EXLSTM":
        global_model = EXLSTM(window_size=window_size, n_features=len(feature_cols), n_classes=num_classes)
    elif model_name == "DAGSNet":
        global_model = DAGSNet(window_size=window_size, n_features=len(feature_cols), n_classes=num_classes)
    else:
        raise ValueError(f"Unknown model architecture: {model_name}")

    latent_dim = global_model.latent_dim
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        drop_last=False,
        pin_memory=(device == "cuda")
    )

    clients = []
    for cid in range(num_clients):
        indices = partition_map.get(str(cid), partition_map.get(cid, []))
        if len(indices) == 0:
            continue
        c_idxs = sorted(indices)
        client_sub_df = train_df.iloc[c_idxs].reset_index(drop=True)
        c_ds = SlidingWindowDataset(client_sub_df, feature_cols, target_col, window_size, train_stride, le)
        if len(c_ds) > 0:
            c_obj = FedPLVMClient(cid, c_ds, batch_size=batch_size, lr=lr, lamb=lamb, device=device)
            clients.append(c_obj)

    print(f"  Active Clients: {len(clients)} | Model: {model_name} (Latent Dim d={latent_dim})", flush=True)
    print(f"  Train Windows: {sum(len(c.dataset) for c in clients):,} | Test Windows: {len(test_dataset):,}", flush=True)

    server = FedPLVMServer(global_model, num_classes=num_classes, latent_dim=latent_dim, device=device)
    criterion_alpha = FedPLVMInfoNCEAlphaLoss(alpha=alpha_sparsity, tau=tau)
    criterion_corr = FedPLVMCorrectionLoss()

    round_history = []

    ckpt_dir = out_dir / "checkpoints" / model_name / f"{mode}_k{num_clients}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "DAGSNet":
        with open(ckpt_dir / "classifier_config.json", "w") as f:
            json.dump(DAGSNET_CONFIG, f, indent=2)

    for r in range(1, rounds + 1):
        t0 = time.time()
        client_models = []
        client_weights = []
        client_protos = []
        round_train_loss = 0.0

        for client in clients:
            local_model = copy.deepcopy(server.global_model)
            loss_epoch = client.train_epoch(
                local_model, server.global_cluster_protos, server.global_avg_protos,
                criterion_alpha, criterion_corr
            )
            protos_dict = client.extract_features_and_cluster(local_model)

            client_models.append(local_model)
            client_weights.append(len(client.dataset))
            client_protos.append(protos_dict)
            round_train_loss += loss_epoch

        server.aggregate(client_models, client_weights, client_protos)

        test_loss, test_acc, eval_metrics = evaluate_global_model(
            server.global_model, test_loader, num_classes, label_names, server.device
        )
        elapsed = time.time() - t0
        train_loss = round_train_loss / max(1, len(clients))

        # Direct canonical evaluation update & history tracking (Exact parity with FedAvg/FedNH)
        eval_metrics["round"] = r
        eval_metrics["train_loss"] = float(train_loss)
        eval_metrics["elapsed_s"] = float(elapsed)
        round_history.append(eval_metrics)

        # Sequential trajectory auditing checkpoint (Exact parity with FedAvg/FedNH)
        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "seed": seed,
            "method": "FedPLVM",
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "eval_metrics": eval_metrics,
            "class_names": label_names,
            **({"classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if model_name == "DAGSNet" else {}),
        }, round_ckpt_path)
        if model_name == "DAGSNet" and r == rounds:
            packed = server.global_model.compressed_state_dict()
            torch.save(packed, ckpt_dir / f"classifier_int8_round_{r:02d}.pt")

        print(
            f"  Round {r:>2}/{rounds} ({elapsed:.1f}s) | "
            f"Loss: {eval_metrics['loss']:.4f} | "
            f"Acc: {eval_metrics['accuracy']*100:.2f}% | "
            f"Macro-F1: {eval_metrics['macro_f1']:.4f} | "
            f"MCC: {eval_metrics['mcc']:.4f}",
            flush=True
        )

    return {
        "dataset": dataset_name,
        "method": "FedPLVM",
        "model": model_name,
        "mode": mode,
        "num_clients": num_clients,
        "rounds": rounds,
        "round_history": round_history,
        "final_metrics": round_history[-1] if round_history else {},
    }


# =============================================================================
# 8. CLI ENTRYPOINT
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="FedPLVM Benchmark Simulator (NeurIPS 2024)")
    parser.add_argument("--dataset", type=str, choices=["ciciov", "trustiov"], required=True)
    parser.add_argument("--model", type=str, choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"], required=True)
    parser.add_argument("--clients", type=int, choices=[10, 100], required=True)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--modes", nargs="+", default=["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"])
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--test_stride", type=int, default=1)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha_sparsity", type=float, default=0.25)
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--lamb", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--train_csv", type=str)
    parser.add_argument("--test_csv", type=str)
    parser.add_argument("--partition_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    return parser.parse_args()



def _portable_paths(args):
    from pathlib import Path
    values = [args.train_csv, args.test_csv, args.partition_dir, args.output_dir]
    if not any(values):
        return resolve_paths(args.dataset, num_clients=args.clients)
    if not all(values):
        raise ValueError("Explicit paths require --train_csv, --test_csv, --partition_dir and --output_dir")
    paths = tuple(Path(x).expanduser().resolve() for x in values)
    if not paths[0].is_file() or not paths[1].is_file() or not paths[2].is_dir():
        raise FileNotFoundError("Missing explicit CSV or partition directory")
    return paths

def main():
    args = parse_args()
    rounds = args.rounds if args.rounds is not None else (10 if args.dataset == "ciciov" else 30)

    print("=" * 80)
    print("  FEDPLVM BENCHMARK EXPERIMENT INITIALIZATION")
    print(f"  Dataset: {args.dataset.upper()} | Model: {args.model} | Fleet: K={args.clients}")
    print(f"  Rounds: {rounds} | Hyperparams: alpha={args.alpha_sparsity}, tau={args.tau}, lambda={args.lamb}")
    print("=" * 80)

    tr_file, te_file, part_dir, out_dir = _portable_paths(args)
    if args.model == "DAGSNet":
        out_dir = out_dir / "dagsnet_compact_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "ciciov":
        train_stride = 4
        target_col = "specific_class"
        raw_tr = pd.read_csv(tr_file, low_memory=False)
        raw_te = pd.read_csv(te_file, low_memory=False)
        train_df = raw_tr.fillna(0)
        test_df = raw_te.fillna(0)
        feature_cols = ["DATA_0", "DATA_1", "DATA_2", "DATA_3", "DATA_4", "DATA_5", "DATA_6", "DATA_7"]
        class_names = sorted(train_df[target_col].unique().tolist())
    else:
        train_stride = 2
        target_col = "multiclass_attack_type"
        raw_tr = pd.read_csv(tr_file, low_memory=False)
        raw_te = pd.read_csv(te_file, low_memory=False)

        for d in (raw_tr, raw_te):
            if target_col not in d.columns or d[target_col].nunique() < 4:
                conds = [
                    (d["MaliciousVehicle"].astype(str).str.strip() == "No"),
                    (d["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (pd.to_numeric(d["Trustor"], errors="coerce").fillna(0).isin([81, 82, 83, 85, 87])),
                    (d["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (pd.to_numeric(d["Trustor"], errors="coerce").fillna(0).isin([80, 84, 86])),
                    (d["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (pd.to_numeric(d["Trustor"], errors="coerce").fillna(0).isin([88, 89, 90, 91, 92, 94])),
                ]
                d[target_col] = np.select(conds, ["BENIGN", "ON_OFF", "SELF_PROMOTING", "OPPORTUNISTIC"], default="BENIGN")
            else:
                d[target_col] = d[target_col].astype(str).str.strip().replace({
                    "ON_OFF_SELF_PROMOTING": "SELF_PROMOTING",
                    "SELF_PROMO": "SELF_PROMOTING"
                })

        train_df = preprocess_trust_iov_df(raw_tr, reference_df=raw_tr)
        test_df = preprocess_trust_iov_df(raw_te, reference_df=raw_tr)
        feature_cols = [
            "Trustor",
            "Trustee",
            "Experience of Interaction",
            "Frequency of Interaction",
            "Timeliness of Interaction",
            "Quality of Received Message",
            "Total Trust",
        ]
        class_names = ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]

    le = LabelEncoder()
    le.fit(class_names)

    test_dataset = SlidingWindowDataset(test_df, feature_cols, target_col, args.window_size, args.test_stride, le)
    print(f"\n  [Loaded Dataset] {args.dataset.upper()} | Train Rows: {len(train_df):,} | Test Windows: {len(test_dataset):,}", flush=True)
    print(f"  [Taxonomy Classes ({len(class_names)})]: {class_names}", flush=True)

    results = {}
    for mode in args.modes:
        part_file = part_dir / f"client_indices_{mode}.json"
        if not part_file.exists():
            part_file = part_dir / f"client_indices_{mode}_k{args.clients}.json"
        if not part_file.exists():
            matches = list(part_dir.glob(f"*client_indices_{mode}*.json"))
            if matches:
                part_file = matches[0]
            else:
                raise FileNotFoundError(f"Partition map not found: mode={mode}, dir={part_dir}")

        with open(part_file, "r") as f:
            partition_map = json.load(f)

        res = run_fedplvm_simulation(
            mode=mode,
            num_clients=args.clients,
            rounds=rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            alpha_sparsity=args.alpha_sparsity,
            tau=args.tau,
            lamb=args.lamb,
            model_name=args.model,
            window_size=args.window_size,
            train_stride=train_stride,
            feature_cols=feature_cols,
            target_col=target_col,
            train_df=train_df,
            test_dataset=test_dataset,
            partition_map=partition_map,
            label_names=class_names,
            le=le,
            device=args.device,
            seed=args.seed,
            dataset_name=args.dataset,
            out_dir=out_dir,
        )
        results[mode] = res

    tag = args.model.lower()
    summary_json_path = out_dir / f"fedplvm_benchmark_results_{tag}_k{args.clients}.json"
    with open(summary_json_path, "w") as f:
        summary_to_save = {
            m: {
                "dataset": args.dataset,
                "method": "FedPLVM",
                "model": args.model,
                "num_clients": args.clients,
                "seed": args.seed,
                "final_macro_f1": results[m]["final_metrics"]["macro_f1"],
                "final_metrics": results[m]["final_metrics"],
                "round_history": results[m]["round_history"],
                **({"classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if args.model == "DAGSNet" else {}),
            }
            for m in args.modes
        }
        json.dump(summary_to_save, f, indent=2)
    print(f"\n  [SUCCESS] Saved Summary JSON -> {summary_json_path}", flush=True)


if __name__ == "__main__":
    main()
