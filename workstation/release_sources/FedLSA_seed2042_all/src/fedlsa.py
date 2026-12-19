"""
=============================================================================
Federated Learning Simulator: FedLSA (Fu et al., AAAI-2025)
Title   : Beyond Federated Prototype Learning: Learnable Semantic Anchors
          with Hyperspherical Contrast for Domain-Skewed Data
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN Bus) & Trust-IoV (Inter-Vehicle V2X)
The benchmark retains its existing class-balanced focal task loss.
EXLSTM uses the documented shared backbone with normalized FedLSA features.
Core Mechanics (existing IoV benchmark implementation):
  1. Hyperspherical Normalization: Embeddings projected to S^{L-1} via
     h_i = nor(phi_m(psi_m(x_i))) where nor(x) = x / ||x||_2.
  2. Server Learnable Semantic Anchors (LSA):
     A = Theta(R) parameterized by R in R^{C x I} through 2-layer MLP Theta.
  3. Server Inter-Class Separability Optimization (Eq. 3, 4, 5):
     L_LSA = L_ACE + alpha * L_SEP
     where L_ACE aligns anchors with global classifier phi_glo(a_i),
     and L_SEP explicitly repulses anchors on S^{L-1} to widen margins.
  4. Client Intra-Class Compactness via von Mises-Fisher Contrast (Eq. 8, 9, 10):
     L_HC = L_cls + lambda * L_COM
     where L_COM enforces NLL alignment of local embeddings with anchors A.
  5. Model Aggregation: Global model parameters updated via Federated Averaging
     Phi_glo = sum_m (|D_m| / |D|) Phi_m.
=============================================================================
"""

import argparse
import copy
import json
import os
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# 1. CANONICAL STANDARDIZED MODEL ARCHITECTURES
#    (100% IDENTICAL PARAMETER BUDGETS TO CANONICAL BENCHMARKS)
# =============================================================================

class StandardMLP(nn.Module):
    """Standardized Multi-Layer Perceptron with Hyperspherical Normalization (~134k params)."""
    def __init__(self, in_features: int = 128, n_classes: int = 6, dropout: float = 0.2):
        super().__init__()
        self.latent_dim = 128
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
        self.projector = nn.Identity()  # Maps R^128 -> R^128
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def project_features(self, z: torch.Tensor) -> torch.Tensor:
        # Hyperspherical embedding h_i = nor(phi(z_i)) in S^{L-1}
        proj = self.projector(z)
        return F.normalize(proj, p=2, dim=-1)

    def classify(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        h = self.project_features(z)
        logits = self.classify(h)
        return logits, h


class Standard1DCNN(nn.Module):
    """Standardized 1-D CNN with Hyperspherical Normalization (~160k params)."""
    def __init__(self, window_size: int = 16, n_features: int = 8, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.window_size = window_size
        self.latent_dim = 128
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),

            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.projector = nn.Identity()  # Maps R^128 -> R^128
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # Permute (B, W, D) -> (B, D, W)
        x_p = x.transpose(1, 2)
        h = self.conv_blocks(x_p)
        h = self.pool(h).squeeze(-1)
        return h

    def project_features(self, z: torch.Tensor) -> torch.Tensor:
        # Hyperspherical embedding h_i = nor(phi(z_i)) in S^{L-1}
        proj = self.projector(z)
        return F.normalize(proj, p=2, dim=-1)

    def classify(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        h = self.project_features(z)
        logits = self.classify(h)
        return logits, h


class StandardGRU(nn.Module):
    """Standardized Gated Recurrent Unit with Hyperspherical Normalization (~145k params)."""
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
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.encoder = nn.Sequential(
            nn.Linear(2 * hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
        )
        self.projector = nn.Identity()  # Maps R^128 -> R^128
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        max_pooled = out.max(dim=1)[0]
        pooled = torch.cat([last_step, max_pooled], dim=-1)
        return self.encoder(pooled)

    def project_features(self, z: torch.Tensor) -> torch.Tensor:
        # Hyperspherical embedding h_i = nor(phi(z_i)) in S^{L-1}
        proj = self.projector(z)
        return F.normalize(proj, p=2, dim=-1)

    def classify(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        h = self.project_features(z)
        logits = self.classify(h)
        return logits, h


class LightweightBERT(nn.Module):
    """
    Lightweight BERT Transformer Encoder for IoV Intrusion Detection (~3.20M params).
    Strictly adheres to the Fed-CALiBER architectural specifications:
      4 Transformer encoder layers, d_model=256, 4 heads, d_ff=1024, GELU activations.
    Standardized to interface with FedLSA hyperspherical projection:
      project_features(z) -> h in S^{L-1} (nor(h) = h / ||h||_2).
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
        self.projector = nn.Identity()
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

    def project_features(self, z: torch.Tensor) -> torch.Tensor:
        # Hyperspherical embedding h_i = nor(phi(z_i)) in S^{L-1}
        proj = self.projector(z)
        return F.normalize(proj, p=2, dim=-1)

    def classify(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        h = self.project_features(z)
        logits = self.classify(h)
        return logits, h


# Shared EX-LSTM backbone with the FedLSA feature interface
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
    """Shared EX-LSTM reconstruction with FedLSA hyperspherical features."""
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
        self.projector = nn.Identity()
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
        early = first.mean(dim=1)
        latent = self.encoder(self.dropout(context))
        return early, latent

    def extract_features(self, x):
        return self.forward_features(x)[1]

    def project_features(self, z):
        return F.normalize(self.projector(z), p=2, dim=-1)

    def classify(self, h):
        return self.head(h)

    def forward(self, x):
        z = self.extract_features(x)
        h = self.project_features(z)
        return self.classify(h), h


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


DAGSNET_FEDLSA_ADAPTER = {
    "method": "FedLSA", "projector": "Identity_no_parameters",
    "representation": "L2_normalize_raw128", "classifier": "unchanged_DAGSNet_head",
    "training": "existing_FedLSA_local_objective_and_server_anchor_optimization",
}

class FedLSADAGSNet(DAGSNet):
    """Canonical DAGSNet with FedLSA's existing hyperspherical interface."""
    def __init__(self, window_size=16, n_features=8, n_classes=6):
        super().__init__(window_size=window_size, n_features=n_features, n_classes=n_classes)
        self.projector = nn.Identity()

    def project_features(self, z):
        return F.normalize(self.projector(z), p=2, dim=-1)

    def classify(self, h):
        return self.head(h)

    def forward(self, x):
        z = self.extract_features(x)
        h = self.project_features(z)
        return self.classify(h), h


# =============================================================================
# 2. SERVER LEARNABLE SEMANTIC ANCHOR GENERATOR (AAAI-2025 Paper Section 3)
# =============================================================================

class AnchorGenerator(nn.Module):
    """
    Server Learnable Semantic Anchors (A = Theta(R)):
      - R in R^{C x I} initialized as learnable base vectors.
      - Theta(.) implemented as a 2-layer MLP.
      - Normalizes mapped vectors to unit hypersphere S^{L-1}.
    """
    def __init__(self, num_classes: int, latent_dim: int):
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        # Learnable base vectors R
        self.R = nn.Parameter(torch.randn(num_classes, latent_dim))
        # Two-layer MLP mapping function Theta
        self.theta = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self) -> torch.Tensor:
        # A = nor(Theta(R)) in S^{L-1}
        mapped = self.theta(self.R)
        return F.normalize(mapped, p=2, dim=-1)


# =============================================================================
# 3. CLASS-BALANCED FOCAL LOSS & METRICS
# =============================================================================

def compute_class_balanced_weights(class_counts: np.ndarray, beta: float = 0.9999, device: str = "cpu") -> torch.Tensor:
    effective_num = 1.0 - np.power(beta, class_counts)
    weights = (1.0 - beta) / np.where(effective_num == 0, 1e-8, effective_num)
    weights = weights / weights.sum() * len(class_counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_factor = (1.0 - p_t).clamp(min=0.0, max=1.0) ** self.gamma
        ce_loss = F.cross_entropy(logits, targets, weight=self.class_weights, reduction="none")
        loss = focal_factor * ce_loss
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def metrics_from_confusion_matrix(cm_tensor: torch.Tensor, label_names: list[str]) -> dict:
    """Computes all 7 canonical metrics + MCC + per-class diagnostics directly from confusion matrix."""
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

    # Gorodkin multiclass MCC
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
            "f1_score": float(f1_arr[i]),
            "fpr": float(fpr_arr[i]),
            "fnr": float(fnr_arr[i]),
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
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# =============================================================================
# 4. PREPROCESSING & UNIVERSAL PATH RESOLUTION
# =============================================================================

def preprocess_trust_iov_df(df: pd.DataFrame, reference_df: pd.DataFrame = None) -> pd.DataFrame:
    df = df.copy()
    ref = reference_df if reference_df is not None else df

    for col in ["Trustor", "Trustee"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float32)
            max_id = float(ref[col].max()) if col in ref.columns and ref[col].max() > 0 else 100.0
            df[col] = (df[col] / max_id).astype(np.float32)

    int_cols = [
        "Experience of Interaction",
        "Frequency of Interaction",
        "Timeliness of Interaction",
        "Quality of Received Message",
    ]
    for col in int_cols:
        if col in df.columns:
            median_val = ref[col].median()
            df[col] = df[col].fillna(median_val)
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
    """
    Universal path resolver: seamlessly detects pre-partitioned benchmark datasets
    from /kaggle/input/ (e.g. iov-federated-benchmark-data) or falls back to /kaggle/working/.
    """
    tr_name = "ciciov2024_train.csv" if dataset == "ciciov" else "trust_iov_train.csv"
    te_name = "ciciov2024_test.csv" if dataset == "ciciov" else "trust_iov_test.csv"

    kaggle_input = Path("/kaggle/input/")
    kaggle_proc = Path("/kaggle/working/processed/")
    local_proc = Path("data/processed/")
    data_clients_proc = Path("Data_Clients/processed/")

    tr_file, te_file = None, None
    # 1. Search attached input datasets
    if kaggle_input.exists():
        tr_matches = list(kaggle_input.glob(f"**/{tr_name}"))
        te_matches = list(kaggle_input.glob(f"**/{te_name}"))
        if tr_matches and te_matches:
            tr_file, te_file = tr_matches[0], te_matches[0]

    # 2. Search local working directories
    if tr_file is None or te_file is None:
        if (kaggle_proc / tr_name).exists() and (kaggle_proc / te_name).exists():
            tr_file, te_file = kaggle_proc / tr_name, kaggle_proc / te_name
        elif (data_clients_proc / tr_name).exists() and (data_clients_proc / te_name).exists():
            tr_file, te_file = data_clients_proc / tr_name, data_clients_proc / te_name
        elif (local_proc / tr_name).exists() and (local_proc / te_name).exists():
            tr_file, te_file = local_proc / tr_name, local_proc / te_name

    if tr_file is None or te_file is None:
        raise FileNotFoundError(f"Could not resolve train/test CSVs for dataset: {dataset} ({tr_name}, {te_name})")

    # 3. Resolve partition directory (input dataset -> working directory -> local fallback)
    part_dir = None
    if kaggle_input.exists():
        part_matches = list(kaggle_input.glob(f"**/federated_partitions/{dataset}/k{num_clients}"))
        if part_matches:
            part_dir = part_matches[0]

    if part_dir is None:
        kw_part = Path(f"/kaggle/working/federated_partitions/{dataset}/k{num_clients}/")
        if kw_part.exists():
            part_dir = kw_part

    if part_dir is None:
        local_part = Path(f"reports/partitions/{dataset}/k{num_clients}/")
        data_clients_part = Path(f"Data_Clients/federated_partitions/{dataset}/k{num_clients}/")
        legacy_part = Path(f"/kaggle/working/federated_partitions/{dataset}/k{num_clients}/")
        data_part = Path(f"data/federated_partitions/{dataset}/k{num_clients}/")
        if local_part.exists():
            part_dir = local_part
        elif data_clients_part.exists():
            part_dir = data_clients_part
        elif legacy_part.exists():
            part_dir = legacy_part
        elif data_part.exists():
            part_dir = data_part
        else:
            part_dir = Path(f"/kaggle/working/federated_partitions/{dataset}/k{num_clients}/")

    out_dir = Path(f"/kaggle/working/federated_results/{dataset}/k{num_clients}/")
    if not Path("/kaggle/working/").exists():
        out_dir = Path(f"reports/federated_results/{dataset}/k{num_clients}/")

    return tr_file, te_file, part_dir, out_dir

# =============================================================================
# 5. TEMPORAL SLIDING WINDOW DATASET
# =============================================================================

class SlidingWindowDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        class_col: str,
        window_size: int = 16,
        stride: int = 4,
        label_encoder: LabelEncoder = None,
    ):
        self.window_size = window_size
        self.stride = stride
        self.feature_cols = feature_cols
        self.X = df[feature_cols].values.astype(np.float32)

        if class_col in df.columns and label_encoder is not None:
            vals = df[class_col].values
            if hasattr(vals, "dtype") and isinstance(vals.dtype, np.dtype) and np.issubdtype(vals.dtype, np.integer):
                self.y = vals.astype(np.int64)
            else:
                self.y = label_encoder.transform(vals.astype(str)).astype(np.int64)
        else:
            self.y = np.zeros(len(df), dtype=np.int64)
        
        n_rows = len(df)
        if n_rows < window_size:
            self.starts = np.array([], dtype=np.int64)
        else:
            self.starts = np.arange(0, n_rows - window_size + 1, stride)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.starts[idx]
        e = s + self.window_size
        x = torch.from_numpy(self.X[s:e])
        y = torch.tensor(self.y[e - 1], dtype=torch.long)
        return x, y


# =============================================================================
# 6. FEDLSA CLIENT & SERVER (AAAI-2025 FAITHFUL IMPLEMENTATION)
# =============================================================================

class FedLSAClient:
    """
    Local Client in FedLSA (Fu et al., AAAI-2025):
      1. Receives global model weights Phi_glo and semantic anchors A in S^{L-1}.
      2. Projects features to hyperspherical space: h_i = nor(phi_m(psi_m(x_i))).
      3. Optimizes composite loss (Eq. 10):
           L_HC = L_cls + lambda * L_COM
         where L_COM is negative log-likelihood under von Mises-Fisher distribution (Eq. 8):
           L_COM = - log( exp(a_{y_i}^T h_i / tau) / sum_j exp(a_j^T h_i / tau) )
      4. Uploads updated model weights Phi_m to server.
    """
    def __init__(
        self,
        client_id: int,
        dataset: Dataset,
        model: nn.Module,
        batch_size: int,
        device: str,
        lr: float = 1e-3,
        lambda_reg: float = 0.5,
        tau: float = 0.1,
    ):
        self.client_id = client_id
        self.num_samples = len(dataset)
        self.model = model
        self.device = device
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.tau = tau
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=(device == "cuda")
        ) if self.num_samples >= 1 else None

    def train_epoch(
        self,
        global_weights: dict,
        anchors: torch.Tensor,
        criterion: nn.Module,
        local_epochs: int = 1,
    ) -> tuple[dict, float]:
        # Synchronize local model with global model weights Phi_glo
        self.model.load_state_dict(global_weights)

        if self.loader is None or self.num_samples <= 0:
            return {k: v.cpu().clone() for k, v in self.model.state_dict().items()}, 0.0

        self.model.train()
        self.model.to(self.device)
        total_loss, total_steps = 0.0, 0

        for _ in range(local_epochs):
            for x, y in self.loader:
                if x.size(0) <= 1:
                    continue

                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)

                # 1. Forward pass: logits q_i and hyperspherical embedding h_i in S^{L-1}
                logits, h = self.model(x)

                # 2. Local Classification Loss (Eq. 9 / Canonical Task Loss)
                loss_cls = criterion(logits, y)

                # 3. Hyperspherical Compactness Loss via von Mises-Fisher contrast (Eq. 8):
                #    L_COM = - log( exp(a_{y_i}^T h_i / tau) / sum_j exp(a_j^T h_i / tau) )
                sim_logits = torch.matmul(h, anchors.to(self.device).t()) / self.tau
                loss_com = F.cross_entropy(sim_logits, y)

                # 4. Total Local Objective (Eq. 10)
                loss = loss_cls + self.lambda_reg * loss_com
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                total_loss += loss.item()
                total_steps += 1

        avg_loss = float(total_loss / max(1, total_steps))
        updated_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
        return updated_weights, avg_loss


class FedLSAServer:
    """
    Central Server in FedLSA (Fu et al., AAAI-2025):
      1. Aggregates local models via Federated Averaging: Phi_glo = sum_m (|D_m| / |D|) Phi_m.
      2. Optimizes Learnable Semantic Anchors (LSA) on unit hypersphere S^{L-1} over E_s epochs:
           L_LSA = L_ACE + alpha * L_SEP
         - L_ACE: Aligns anchors with global semantic classifier phi_glo(a_i) (Eq. 3).
         - L_SEP: Repulses anchors to guarantee wide angular inter-class margins (Eq. 4).
      3. Broadcasts updated Phi_glo and semantic anchors A to clients.
      4. Evaluates global model on unseen test set using canonical automotive metrics.
    """
    def __init__(
        self,
        global_model: nn.Module,
        test_dataset: Dataset,
        class_names: list[str],
        latent_dim: int,
        batch_size: int,
        device: str,
        alpha: float = 0.1,
        tau: float = 0.1,
        server_epochs: int = 100,
        server_lr: float = 1e-2,
    ):
        self.global_model = global_model
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.latent_dim = latent_dim
        self.batch_size = batch_size
        self.device = device
        self.alpha = alpha
        self.tau = tau
        self.server_epochs = server_epochs
        self.server_lr = server_lr

        # Server Learnable Semantic Anchor Generator A = Theta(R)
        self.anchor_generator = AnchorGenerator(self.num_classes, self.latent_dim).to(self.device)
        self.anchor_optimizer = torch.optim.Adam(self.anchor_generator.parameters(), lr=self.server_lr)
        self.current_anchors = None

        self.test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size * 2,
            shuffle=False,
            drop_last=False,
            pin_memory=(device == "cuda")
        )

    def aggregate(self, client_updates: list[tuple[dict, int]]) -> None:
        """Coordinate-wise sample-weighted parameter averaging (FedAvg)."""
        total_samples = sum(n for _, n in client_updates)
        if total_samples <= 0:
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

    def optimize_anchors(self) -> torch.Tensor:
        """
        Server-side Anchor Training Loop (Algorithm 1, lines 16-25):
          L_ACE = - sum 1_{y_i} log(softmax(phi_glo(a_i))) (Eq. 3)
          L_SEP = log( sum_{j != i} exp(a_i a_j^T / tau) / (C - 1) ) (Eq. 4)
          L_LSA = L_ACE + alpha * L_SEP (Eq. 5)
        """
        self.global_model.eval()
        self.global_model.to(self.device)
        self.anchor_generator.train()

        target_labels = torch.arange(self.num_classes, dtype=torch.long, device=self.device)

        for _ in range(self.server_epochs):
            self.anchor_optimizer.zero_grad(set_to_none=True)
            # Synthesize anchors on S^{L-1}: A = Theta(R)
            anchors = self.anchor_generator()

            # 1. Global semantic classifier alignment loss (Eq. 3)
            logits = self.global_model.classify(anchors)
            loss_ace = F.cross_entropy(logits, target_labels)

            # 2. Separation loss via repulsive contrast (Eq. 4)
            if self.num_classes > 1:
                sim_matrix = torch.matmul(anchors, anchors.t()) / self.tau
                diag_mask = ~torch.eye(self.num_classes, dtype=torch.bool, device=self.device)
                exp_sim = torch.exp(sim_matrix) * diag_mask.float()
                sum_exp = exp_sim.sum(dim=1) / max(1, self.num_classes - 1)
                loss_sep = torch.log(sum_exp.clamp(min=1e-8)).mean()
            else:
                loss_sep = torch.tensor(0.0, device=self.device)

            # 3. Composite server anchor loss (Eq. 5)
            loss_lsa = loss_ace + self.alpha * loss_sep
            loss_lsa.backward()
            self.anchor_optimizer.step()

        with torch.no_grad():
            self.current_anchors = self.anchor_generator().detach()
        return self.current_anchors

    @torch.no_grad()
    def evaluate(self, criterion: nn.Module) -> dict:
        """Evaluates synchronized global model Phi_glo on unseen test dataset."""
        self.global_model.eval()
        self.global_model.to(self.device)

        total_loss, total_batches = 0.0, 0
        cm_accum = torch.zeros((self.num_classes, self.num_classes), device=self.device)

        for x, y in self.test_loader:
            x = x.to(self.device, non_blocking=True)
            y_dev = y.to(self.device, non_blocking=True)
            total_batches += 1

            logits, _ = self.global_model(x)
            loss = criterion(logits, y_dev)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=-1)
            flat_idx = y_dev * self.num_classes + preds
            cm_b = torch.bincount(flat_idx, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes).float()
            cm_accum += cm_b

        avg_loss = float(total_loss / max(1, total_batches))
        metrics = metrics_from_confusion_matrix(cm_accum.cpu(), self.class_names)
        metrics["loss"] = avg_loss
        return metrics


# =============================================================================
# 7. MODEL BUILDER
# =============================================================================

def build_model(model_name: str, window_size: int, n_features: int, n_classes: int) -> tuple[nn.Module, int]:
    if model_name == "StandardMLP":
        m = StandardMLP(in_features=window_size * n_features, n_classes=n_classes)
        return m, m.latent_dim
    elif model_name == "Standard1DCNN":
        m = Standard1DCNN(window_size=window_size, n_features=n_features, n_classes=n_classes)
        return m, m.latent_dim
    elif model_name == "StandardGRU":
        m = StandardGRU(n_features=n_features, n_classes=n_classes)
        return m, m.latent_dim
    elif model_name == "LightweightBERT":
        m = LightweightBERT(window_size=window_size, n_features=n_features, n_classes=n_classes)
        return m, m.latent_dim
    elif model_name == "EXLSTM":
        m = EXLSTM(window_size=window_size, n_features=n_features, n_classes=n_classes)
        return m, m.latent_dim
    elif model_name == "DAGSNet":
        m = FedLSADAGSNet(window_size=window_size, n_features=n_features, n_classes=n_classes)
        return m, m.latent_dim
    raise ValueError(f"Unknown model name: {model_name}")



# =============================================================================
# 8. FEDLSA SIMULATION ORCHESTRATOR
# =============================================================================

def run_fedlsa_simulation(
    mode: str,
    model_name: str,
    train_df: pd.DataFrame,
    test_dataset: Dataset,
    partition_dir: Path,
    feature_cols: list,
    class_col: str,
    class_names: list,
    le: LabelEncoder,
    criterion: nn.Module,
    window_size: int = 16,
    train_stride: int = 4,
    rounds: int = 10,
    local_epochs: int = 1,
    batch_size: int = 512,
    lr: float = 1e-3,
    lambda_reg: float = 0.5,
    alpha: float = 0.1,
    tau: float = 0.1,
    server_epochs: int = 100,
    server_lr: float = 1e-2,
    device: str = "cuda",
    seed: int = 42,
    dataset_name: str = "ciciov",
    out_dir: Path = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("\n" + "=" * 80)
    print(f"  RUNNING FEDLSA: {model_name.upper()} | {dataset_name.upper()} | {mode.upper()}")
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}")
    print(f"  FedLSA Hyperparams: lambda (Compactness)={lambda_reg} | alpha (Separation)={alpha} | tau (Temp)={tau}")
    print(f"  Device: {device}")
    print("=" * 80)

    json_path = partition_dir / f"client_indices_{mode}.json"
    if not json_path.exists():
        matches = list(partition_dir.glob(f"*client_indices_{mode}*.json"))
        if matches:
            json_path = matches[0]
        else:
            raise FileNotFoundError(f"Partition file not found: mode={mode}, dir={partition_dir}")

    with open(json_path, "r") as f:
        client_indices_raw = json.load(f)
    client_indices = {int(k): v for k, v in client_indices_raw.items()}
    num_clients = len(client_indices)

    ckpt_dir = out_dir / "checkpoints" / model_name / f"{mode}_k{num_clients}" if out_dir else Path(f"checkpoints/{model_name}/{mode}_k{num_clients}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "DAGSNet":
        with open(ckpt_dir / "classifier_config.json", "w") as f:
            json.dump({"classifier": DAGSNET_CONFIG, "adapter": DAGSNET_FEDLSA_ADAPTER}, f, indent=2)

    # Initialize clients with private local datasets and model instances
    clients = []
    total_tr_windows = 0
    for client_id in range(num_clients):
        c_idxs = sorted(client_indices[client_id])
        df_client = train_df.iloc[c_idxs].reset_index(drop=True)
        c_ds = SlidingWindowDataset(df_client, feature_cols, class_col, window_size, train_stride, le)
        total_tr_windows += len(c_ds)

        local_model, latent_dim = build_model(model_name, window_size, len(feature_cols), len(class_names))
        client = FedLSAClient(
            client_id=client_id,
            dataset=c_ds,
            model=local_model,
            batch_size=batch_size,
            device=device,
            lr=lr,
            lambda_reg=lambda_reg,
            tau=tau,
        )
        clients.append(client)

    # Initialize server global model and anchor generator
    global_model, latent_dim = build_model(model_name, window_size, len(feature_cols), len(class_names))
    global_model.to(device)

    server = FedLSAServer(
        global_model=global_model,
        test_dataset=test_dataset,
        class_names=class_names,
        latent_dim=latent_dim,
        batch_size=batch_size,
        device=device,
        alpha=alpha,
        tau=tau,
        server_epochs=server_epochs,
        server_lr=server_lr,
    )

    print(f"  Active Clients: {num_clients} | Model: {model_name} (Latent Dim d={latent_dim}) | Train Windows: {total_tr_windows:,} | Test Windows: {len(test_dataset):,}")

    # Initial server anchor generation before round 1
    anchors = server.optimize_anchors()
    round_history = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        client_updates = []
        client_losses = []
        global_state = server.global_model.state_dict()

        # 1. Local Client Training with Hyperspherical Contrastive Guidance (Eq. 8, 10)
        for client in clients:
            c_state, c_loss = client.train_epoch(
                global_weights=global_state,
                anchors=anchors,
                criterion=criterion,
                local_epochs=local_epochs,
            )
            client_updates.append((c_state, client.num_samples))
            client_losses.append(c_loss)

        # 2. Server Federated Aggregation (FedAvg)
        server.aggregate(client_updates)

        # 3. Server Learnable Semantic Anchors Optimization (Eq. 3, 4, 5)
        anchors = server.optimize_anchors()

        # 4. Global Evaluation on Unseen Global Test Set
        eval_metrics = server.evaluate(criterion)
        elapsed = time.time() - t0

        avg_loss = float(np.mean(client_losses)) if client_losses else 0.0
        eval_metrics["round"] = r
        eval_metrics["train_loss"] = avg_loss
        eval_metrics["elapsed_s"] = elapsed
        round_history.append(eval_metrics)

        # 5. Save per-round checkpoint
        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "seed": seed,
            "method": "FedLSA",
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "anchors": anchors.cpu().clone(),
            "eval_metrics": eval_metrics,
            "class_names": class_names,
            **({"classifier_extension": copy.deepcopy(DAGSNET_CONFIG), "classifier_adapter": copy.deepcopy(DAGSNET_FEDLSA_ADAPTER)} if model_name == "DAGSNet" else {}),
        }, round_ckpt_path)
        if model_name == "DAGSNet" and r == rounds:
            packed = server.global_model.compressed_state_dict()
            packed["classifier_adapter"] = copy.deepcopy(DAGSNET_FEDLSA_ADAPTER)
            packed.update(seed=seed, round=r)
            torch.save(packed, ckpt_dir / f"classifier_int8_round_{r:02d}.pt")

        print(
            f"  Round {r:>2}/{rounds} ({elapsed:.1f}s) | "
            f"Loss: {eval_metrics['loss']:.4f} | "
            f"Acc: {eval_metrics['accuracy']*100:.2f}% | "
            f"Macro-F1: {eval_metrics['macro_f1']:.4f} | "
            f"MCC: {eval_metrics['mcc']:.4f}"
        )

    return {
        "mode": mode,
        "model": model_name,
        "num_clients": num_clients,
        "round_history": round_history,
        "final_metrics": round_history[-1],
    }



# =============================================================================
# 9. MAIN DRIVER
# =============================================================================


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
    parser = argparse.ArgumentParser(description="Federated Learning Simulator (FedLSA)")
    parser.add_argument("--dataset", type=str, default="ciciov", choices=["ciciov", "trustiov"])
    parser.add_argument("--model", type=str, default="LightweightBERT", choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"])
    parser.add_argument("--clients", type=int, default=10, choices=[10, 100])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_reg", type=float, default=0.5, help="Intra-class compactness regularizer (lambda in Eq. 10)")
    parser.add_argument("--alpha", type=float, default=0.1, help="Inter-class anchor separation weight (alpha in Eq. 5)")
    parser.add_argument("--tau", type=float, default=0.1, help="von Mises-Fisher temperature (tau in Eq. 4, 8)")
    parser.add_argument("--server_epochs", type=int, default=100, help="Server anchor optimization epochs (E_s)")
    parser.add_argument("--server_lr", type=float, default=1e-2, help="Server anchor optimizer learning rate")
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--test_stride", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modes", nargs="+", default=["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"])
    parser.add_argument("--train_csv", type=str)
    parser.add_argument("--test_csv", type=str)
    parser.add_argument("--partition_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    args = parser.parse_args()

    tr_file, te_file, part_dir, out_dir = _portable_paths(args)
    if args.output_dir is None:
        out_dir = out_dir.parents[1] / f"seed_{args.seed}" / out_dir.parent.name / out_dir.name
    if args.model == "DAGSNet":
        out_dir = out_dir / "dagsnet_compact_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    rounds = 10 if args.dataset == "ciciov" else 30
    if args.rounds:
        rounds = args.rounds

    tag = args.model.lower()
    summary_json_path = out_dir / f"fedlsa_benchmark_results_{tag}_k{args.clients}.json"
    if summary_json_path.exists():
        try:
            with open(summary_json_path, "r") as f:
                existing = json.load(f)
            if all(
                existing.get(mode, {}).get("seed") == args.seed
                and existing[mode].get("method") == "FedLSA"
                and existing[mode].get("dataset") == args.dataset
                and existing[mode].get("model") == args.model
                and existing[mode].get("num_clients") == args.clients
                and existing[mode].get("final_metrics", {}).get("round") == rounds
                and (args.model != "DAGSNet" or (
                    existing[mode].get("classifier_extension") == DAGSNET_CONFIG
                    and existing[mode].get("classifier_adapter") == DAGSNET_FEDLSA_ADAPTER
                    and existing[mode].get("final_metrics", {}).get("confusion_matrix")
                ))
                for mode in args.modes
            ):
                print(f"\n  [CACHE HIT] Benchmark already complete for {args.model} | {args.dataset} | K={args.clients}", flush=True)
                print(f"              Skipping redundant re-run -> {summary_json_path}\n", flush=True)
                return
        except Exception:
            pass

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
        
        # Fallback multi-class labeling if raw files only had MaliciousVehicle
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
    train_labels = le.transform(train_df[target_col].values)

    test_dataset = SlidingWindowDataset(test_df, feature_cols, target_col, args.window_size, args.test_stride, le)
    print(f"\n  [Loaded Dataset] {args.dataset.upper()} | Train Rows: {len(train_df):,} | Test Windows: {len(test_dataset):,}", flush=True)
    print(f"  [Taxonomy Classes ({len(class_names)})]: {class_names}", flush=True)

    class_counts = np.bincount(train_labels, minlength=len(class_names))
    class_weights = compute_class_balanced_weights(class_counts, device=args.device)
    criterion = ClassBalancedFocalLoss(class_weights=class_weights, gamma=2.0)

    results = {}
    for mode in args.modes:
        res = run_fedlsa_simulation(
            mode=mode,
            model_name=args.model,
            train_df=train_df,
            test_dataset=test_dataset,
            partition_dir=part_dir,
            feature_cols=feature_cols,
            class_col=target_col,
            class_names=class_names,
            le=le,
            criterion=criterion,
            window_size=args.window_size,
            train_stride=train_stride,
            rounds=rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            lambda_reg=args.lambda_reg,
            alpha=args.alpha,
            tau=args.tau,
            server_epochs=args.server_epochs,
            server_lr=args.server_lr,
            device=args.device,
            seed=args.seed,
            dataset_name=args.dataset,
            out_dir=out_dir,
        )
        results[mode] = res

    with open(summary_json_path, "w") as f:
        summary_to_save = {
            m: {
                "dataset": args.dataset,
                "method": "FedLSA",
                "model": args.model,
                "num_clients": args.clients,
                "seed": args.seed,
                "final_macro_f1": results[m]["final_metrics"]["macro_f1"],
                "final_metrics": results[m]["final_metrics"],
                "round_history": results[m]["round_history"],
                **({"classifier_extension": copy.deepcopy(DAGSNET_CONFIG), "classifier_adapter": copy.deepcopy(DAGSNET_FEDLSA_ADAPTER)} if args.model == "DAGSNet" else {}),
            }
            for m in args.modes
        }
        json.dump(summary_to_save, f, indent=2)
    print(f"\n  [SUCCESS] Saved Summary JSON -> {summary_json_path}", flush=True)


if __name__ == "__main__":
    main()
