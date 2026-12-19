"""
=============================================================================
Federated Learning Simulator: FedCD (Li et al., AAAI 2026)
Title   : FedCD: Towards Consolidated Distillation for Heterogeneous Federated Learning
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN Bus) & Trust-IoV (Inter-Vehicle V2X)
Core Mechanics (100% Faithful to Published Paper):
  1. Local Client Training (Private Data D_k):
     Clients optimize standard Cross-Entropy Loss on local private partitions.
  2. Server Parameter Aggregation (Eq. 2):
     Initial parameter average via FedAvg: w_hat = sum_k (|D_k| / |D|) * w_k.
  3. Adaptive Feature Fusion on Proxy Dataset P (Eq. 4-7):
     Cross-layer attention G_k^{l, m} = Softmax(Q_k^l [K_k^l]^T / sqrt(d_k))
     fuses intermediate layer representations using linear projectors and SiLU activation.
  4. GMMs-based Distribution Prediction (Eq. 8-10):
     Fused features mapped through 3 linear heads predicting mixture weights pi, means mu, 
     and positive-definite diagonal covariances Sigma = diag(exp(W_sigma * h)) for J=3 components.
  5. Consolidated Distillation Loss on Proxy Dataset P (Eq. 3, 10, 11, 12):
     - L_feature = (1 / K*J) * sum (||mu_k^j - mu_s^j||_2 + ||Sigma_k^j - Sigma_s^j||_F) 
                   + lambda * exp(-||phi^(s) - phi^(t)||^2) with lambda=0.1
     - L_logit = KL( (1/K) * sum s(w_k; x) || s(w_s; x) ) with temperature tau=2.0
     - Total Loss: L_total = 0.5 * L_feature + 0.5 * L_logit (Eq. 12)
  6. Final-Round Model Inference:
     Standard distilled student model forward pass evaluated strictly at final communication round T.
=============================================================================
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# 1. CANONICAL STANDARDIZED ARCHITECTURES & LIGHTWEIGHT BERT
# =============================================================================

class StandardMLP(nn.Module):
    """Standardized Multi-Layer Perceptron (~134k params, identical to centralized baseline)."""
    def __init__(self, in_features: int = 128, n_classes: int = 6, dropout: float = 0.2):
        super().__init__()
        self.latent_dim = 128
        self.n_classes = n_classes
        self.flatten = nn.Flatten()
        self.layer1 = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
        )
        self.layer3 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(128, n_classes)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_flat = self.flatten(x)
        f1 = self.layer1(x_flat)
        f2 = self.layer2(f1)  # (B, 256)
        f3 = self.layer3(f2)  # (B, 128)
        return f2, f3

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f2, f3 = self.forward_features(x)
        logits = self.head(f3)
        return logits, f3


class Standard1DCNN(nn.Module):
    """Standardized 1-D CNN (~160k params, identical to FedAvg/FedNH)."""
    def __init__(self, window_size: int = 16, n_features: int = 8, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.window_size = window_size
        self.latent_dim = 128
        self.n_classes = n_classes
        self.block1 = nn.Sequential(
            nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.block3 = nn.Sequential(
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

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_p = x.permute(0, 2, 1)
        b1 = self.block1(x_p)
        b2 = self.block2(b1)  # (B, 128, W/4)
        b2_pool = b2.mean(dim=-1)  # (B, 128)
        b3 = self.block3(b2)
        z = self.encoder(b3)  # (B, 128)
        return b2_pool, z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b2_pool, z = self.forward_features(x)
        logits = self.head(z)
        return logits, z


class StandardGRU(nn.Module):
    """Standardized 2-Layer Canonical GRU with Dual Pooling (~147k params, identical to FedAvg/FedNH)."""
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

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.gru.flatten_parameters()
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        max_pooled = out.max(dim=1)[0]
        pooled = torch.cat([last_step, max_pooled], dim=-1)  # (B, 224)
        z = self.encoder(pooled)                             # (B, 128)
        return pooled, z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, z = self.forward_features(x)
        logits = self.head(z)
        return logits, z


class LightweightBERT(nn.Module):
    """
    Lightweight BERT Transformer Encoder for IoV Intrusion Detection (~3.20M params).
    Strictly adheres to the Fed-CALiBER architectural specifications:
      4 Transformer encoder layers, d_model=256, 4 heads, d_ff=1024, GELU activations.
    Standardized to interface with DACN canonical benchmark (latent_dim=128).
    Exposes forward_features returning (cls_rep, z) for FedCD multi-layer feature fusion.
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

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        _, z = self.forward_features(x)
        return z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, z = self.forward_features(x)
        logits = self.head(z)
        return logits, z


# Paper-guided EX-LSTM backbone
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
    """EX-LSTM-only reconstruction; tuple and two-level features support FedCD."""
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
        # FedCD uses these vector-valued cross-layer taps, as for its backbones.
        early = first.mean(dim=1)
        latent = self.encoder(self.dropout(context))
        return early, latent

    def extract_features(self, x):
        return self.forward_features(x)[1]

    def forward(self, x):
        _, latent = self.forward_features(x)
        # CE/distillation consume logits. Softmax is for prediction probabilities.
        return self.head(latent), latent


# ADDITIONAL CLASSIFIER: COMPACT DAGSNET RECONSTRUCTION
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
# 2. FEDCD MODULES: ADAPTIVE FEATURE FUSION & GMM PREDICTION (Eq. 4-10)
# =============================================================================

class FedCDFeatureFusionAndGMM(nn.Module):
    """Implements Section IV-B (Adaptive Feature Fusion) and Section IV-C (GMM Distribution Prediction).
    Cross-layer attention fuses layer 1 and layer 2 features with SiLU activation.
    Three parallel heads predict GMM weights pi, means mu, and covariances Sigma for J=3 components.
    """
    def __init__(self, dim_l: int, dim_m: int, fused_dim: int = 128, num_components_J: int = 3):
        super().__init__()
        self.J = num_components_J
        self.fused_dim = fused_dim

        # Eq. 4: Linear / 1x1 Conv Projectors
        self.proj_q = nn.Linear(dim_l, fused_dim)
        self.proj_k = nn.Linear(dim_m, fused_dim)
        self.proj_v = nn.Linear(dim_m, fused_dim)

        # Eq. 7: Channel concatenation fusion with SiLU activation
        self.fuse_layer = nn.Sequential(
            nn.Linear(dim_l + fused_dim, fused_dim),
            nn.SiLU(),
        )

        # Eq. 9: Three parallel heads for GMM distribution parameter estimation
        self.head_pi = nn.Linear(fused_dim, num_components_J)
        self.head_mu = nn.Linear(fused_dim, num_components_J * fused_dim)
        self.head_sigma = nn.Linear(fused_dim, num_components_J * fused_dim)

    def forward(self, feat_l: torch.Tensor, feat_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = feat_l.size(0)

        # Eq. 4: Compute Q and K
        q = self.proj_q(feat_l)  # (B, d)
        k = self.proj_k(feat_m)  # (B, d)
        v = self.proj_v(feat_m)  # (B, d)

        # Eq. 5: Cross-layer Attention Weights G
        score = (q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.fused_dim)  # (B, 1)
        attn = torch.sigmoid(score)  # Pairwise cross-layer gate

        # Eq. 6 & 7: Integrated Fused Feature F with SiLU activation
        f_tilde = attn * v  # (B, d)
        cat_feat = torch.cat([feat_l, f_tilde], dim=-1)  # (B, dim_l + d)
        F_feat = self.fuse_layer(cat_feat)  # (B, d)

        # Eq. 8 & 9: Predict GMM Parameters
        pi = F.softmax(self.head_pi(F_feat), dim=-1)  # (B, J)
        mu = self.head_mu(F_feat).view(B, self.J, self.fused_dim)  # (B, J, d)
        # Exponential activation guarantees positive-definite diagonal covariances
        sigma = torch.exp(torch.clamp(self.head_sigma(F_feat).view(B, self.J, self.fused_dim), min=-5.0, max=5.0))  # (B, J, d)

        return F_feat, pi, mu, sigma


# =============================================================================
# 3. CONSOLIDATED DISTILLATION LOSS (Eq. 3, 10, 11, 12)
# =============================================================================

class FedCDConsolidatedLoss(nn.Module):
    """Implements Section IV-D: Joint Feature Distribution & Logit Distillation.
    L_feature: Moment alignment + RBF-MMD distribution matching (lambda=0.1).
               Uses pi-weighted mixture expectations matching Eq. 10 & 11.
    L_logit: KL divergence between teacher ensemble soft logits and student logits (tau=2.0).
    Total: L_total = 0.5 * L_feature + 0.5 * L_logit (Eq. 12).
    """
    def __init__(self, lambda_mmd: float = 0.1, tau: float = 2.0):
        super().__init__()
        self.lambda_mmd = lambda_mmd
        self.tau = tau

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits_list: list[torch.Tensor],
        student_gmm: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        teacher_gmm_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = student_logits.size(0)
        K = len(teacher_logits_list)

        # 1. Logit-based Distillation Loss L_logit (Eq. 3)
        soft_teachers = [F.softmax(t_l / self.tau, dim=-1) for t_l in teacher_logits_list]
        ensemble_teacher_probs = torch.stack(soft_teachers, dim=0).mean(dim=0)  # (B, C)
        student_log_probs = F.log_softmax(student_logits / self.tau, dim=-1)  # (B, C)
        loss_logit = F.kl_div(student_log_probs, ensemble_teacher_probs, reduction="batchmean") * (self.tau ** 2)

        # 2. Feature-based Distillation Loss L_feature (Eq. 10 & 11)
        s_pi, s_mu, s_sigma = student_gmm  # (B, J), (B, J, d), (B, J, d)
        loss_moments = 0.0
        all_t_expected_mu = []

        for t_pi, t_mu, t_sigma in teacher_gmm_list:
            # Moment alignment: mean L2 distance + covariance Frobenius distance
            mu_diff = torch.norm(t_mu - s_mu, p=2, dim=-1).mean()
            sigma_diff = torch.norm(t_sigma - s_sigma, p="fro", dim=-1).mean()
            loss_moments += (mu_diff + sigma_diff)
            all_t_expected_mu.append(torch.sum(t_pi.unsqueeze(-1) * t_mu, dim=1))  # (B, d)

        loss_moments = loss_moments / max(1, K)

        # RBF MMD Distribution Alignment between Student GMM and Teacher Ensemble (Eq. 10 & 11)
        # Expected mean of student GMM: sum_j (pi_j * mu_j)
        s_expected_mu = torch.sum(s_pi.unsqueeze(-1) * s_mu, dim=1)  # (B, d)
        avg_t_mu = torch.stack(all_t_expected_mu, dim=0).mean(dim=0)  # (B, d)
        dist_sq = torch.norm(s_expected_mu - avg_t_mu, p=2, dim=-1) ** 2
        loss_mmd = torch.exp(-dist_sq / 2.0).mean()

        loss_feature = loss_moments + self.lambda_mmd * loss_mmd

        # Eq. 12: Total Consolidated Distillation Loss
        loss_total = 0.5 * loss_feature + 0.5 * loss_logit

        return loss_total, loss_feature, loss_logit


# =============================================================================
# 4. METRICS FROM CONFUSION MATRIX (7 CANONICAL METRICS + MCC)
# =============================================================================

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
        "mcc": mcc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# =============================================================================
# 5. PREPROCESSING & UNIVERSAL PATH RESOLVER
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
        df["Total Trust"] = pd.to_numeric(df["Total Trust"], errors="coerce").fillna(0.0).astype(np.float32)

    return df


def resolve_paths(dataset: str, clients: int) -> tuple[Path, Path, Path, Path]:
    is_kaggle = Path("/kaggle/input").exists()
    if is_kaggle:
        root_input = Path("/kaggle/input")
        root_out = Path(f"/kaggle/working/federated_results/{dataset}/k{clients}")
        if dataset == "ciciov":
            tr = list(root_input.glob("**/ciciov2024_train.csv"))
            te = list(root_input.glob("**/ciciov2024_test.csv"))
            tr_file = tr[0] if tr else root_input / "ciciov2024_train.csv"
            te_file = te[0] if te else root_input / "ciciov2024_test.csv"
            p_dirs = list(root_input.glob(f"**/federated_partitions_proxy/ciciov/k{clients}"))
            if not p_dirs:
                p_dirs = list(root_input.glob(f"**/federated_partitions/ciciov/k{clients}"))
            part_dir = p_dirs[0] if p_dirs else root_input / f"federated_partitions/ciciov/k{clients}"
        else:
            tr = list(root_input.glob("**/trust_iov_train.csv"))
            te = list(root_input.glob("**/trust_iov_test.csv"))
            tr_file = tr[0] if tr else root_input / "trust_iov_train.csv"
            te_file = te[0] if te else root_input / "trust_iov_test.csv"
            p_dirs = list(root_input.glob(f"**/federated_partitions_proxy/trustiov/k{clients}"))
            if not p_dirs:
                p_dirs = list(root_input.glob(f"**/federated_partitions/trustiov/k{clients}"))
            part_dir = p_dirs[0] if p_dirs else root_input / f"federated_partitions/trustiov/k{clients}"
    else:
        root_local = Path(".")
        root_out = Path(f"reports/federated_results/{dataset}/k{clients}")
        if dataset == "ciciov":
            tr_file = root_local / "data" / "ciciov2024" / "ciciov2024_train.csv"
            te_file = root_local / "data" / "ciciov2024" / "ciciov2024_test.csv"
            part_dir = root_local / "data" / "federated_partitions_proxy" / "ciciov" / f"k{clients}"
            if not part_dir.exists():
                part_dir = root_local / "data" / "federated_partitions" / "ciciov" / f"k{clients}"
        else:
            tr_file = root_local / "data" / "trust_iov" / "trust_iov_train.csv"
            te_file = root_local / "data" / "trust_iov" / "trust_iov_test.csv"
            part_dir = root_local / "data" / "federated_partitions_proxy" / "trustiov" / f"k{clients}"
            if not part_dir.exists():
                part_dir = root_local / "data" / "federated_partitions" / "trustiov" / f"k{clients}"

    return tr_file, te_file, part_dir, root_out


# =============================================================================
# 6. DATASET & SLIDING WINDOW IMPLEMENTATION
# =============================================================================

class SlidingWindowDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_cols: list, target_col: str, window_size: int, stride: int, label_encoder: LabelEncoder):
        self.window_size = window_size
        self.X = df[feature_cols].values.astype(np.float32)
        if target_col in df.columns:
            vals = df[target_col].values
            if hasattr(vals, "dtype") and isinstance(vals.dtype, np.dtype) and np.issubdtype(vals.dtype, np.integer):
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
        x_window = torch.from_numpy(self.X[start:end])
        y_val = torch.tensor(self.y[end - 1], dtype=torch.long)
        return x_window, y_val


# =============================================================================
# 7. CLIENT & SERVER MODULES
# =============================================================================

class FedCDClient:
    """Local Client Worker optimizing Cross-Entropy on Private D_k (Eq. 1)."""
    def __init__(self, client_id: int, dataset: Dataset, batch_size: int = 512, lr: float = 1e-3, device: str = "cuda"):
        self.client_id = client_id
        self.dataset = dataset
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=(device == "cuda")
        )

    def train_epoch(self, model: nn.Module) -> float:
        """Local private training on private D_k using Cross-Entropy (Eq. 1)."""
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)
        total_loss = 0.0
        batches = 0

        for x_b, y_b in self.loader:
            if len(x_b) < 2:
                continue
            x_b, y_b = x_b.to(self.device, non_blocking=True), y_b.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            logits, _ = model(x_b)
            loss = F.cross_entropy(logits, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            batches += 1

        return total_loss / max(1, batches)


class FedCDServer:
    """Server-Side Consolidated Distillation on Proxy Dataset P (Eq. 2, 4-12)."""
    def __init__(
        self,
        global_model: nn.Module,
        fusion_gmm_module: FedCDFeatureFusionAndGMM,
        proxy_loader: DataLoader,
        lr: float = 1e-3,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.global_model = global_model.to(self.device)
        self.fusion_gmm = fusion_gmm_module.to(self.device)
        self.proxy_loader = proxy_loader
        self.distill_criterion = FedCDConsolidatedLoss(lambda_mmd=0.1, tau=2.0)
        self.optimizer = torch.optim.Adam(
            list(self.global_model.parameters()) + list(self.fusion_gmm.parameters()),
            lr=lr,
            weight_decay=1e-4
        )

    def aggregate_parameters(self, client_models: list[nn.Module], client_weights: list[int]):
        """Eq. 2: Initial parameter averaging via FedAvg before distillation."""
        total_samples = sum(client_weights)
        global_dict = self.global_model.state_dict()
        for k in global_dict.keys():
            global_dict[k] = torch.zeros_like(global_dict[k], dtype=torch.float32)
        for c_model, n_samples in zip(client_models, client_weights):
            weight = n_samples / max(1, total_samples)
            c_dict = c_model.state_dict()
            for k in global_dict.keys():
                global_dict[k] += weight * c_dict[k].to(global_dict[k].device).float()
        self.global_model.load_state_dict(global_dict)

    def distill_on_proxy(self, teacher_models: list[nn.Module], max_steps: int = 15) -> tuple[float, float, float]:
        """Consolidated Distillation on Proxy Dataset P (Eq. 3, 11, 12)."""
        self.global_model.train()
        self.fusion_gmm.train()
        for tm in teacher_models:
            tm.eval()

        total_loss, total_feat_loss, total_logit_loss = 0.0, 0.0, 0.0
        steps = 0

        for x_p, _ in self.proxy_loader:
            if len(x_p) < 2:
                continue
            x_p = x_p.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)

            # 1. Teachers Forward Passes (No Gradients)
            teacher_logits_list = []
            teacher_gmm_list = []
            with torch.no_grad():
                for tm in teacher_models:
                    if isinstance(tm, DAGSNet):
                        tm.to(self.device)
                    t_logits, _ = tm(x_p)
                    t_fl, t_fm = tm.forward_features(x_p)
                    _, t_pi, t_mu, t_sigma = self.fusion_gmm(t_fl, t_fm)
                    teacher_logits_list.append(t_logits)
                    teacher_gmm_list.append((t_pi, t_mu, t_sigma))
                    if isinstance(tm, DAGSNet):
                        tm.cpu()

            # 2. Student Forward Pass (Requires Gradients)
            s_logits, _ = self.global_model(x_p)
            s_fl, s_fm = self.global_model.forward_features(x_p)
            _, s_pi, s_mu, s_sigma = self.fusion_gmm(s_fl, s_fm)
            student_gmm = (s_pi, s_mu, s_sigma)

            # 3. Consolidated Distillation Loss L_total = 0.5 * L_feature + 0.5 * L_logit
            loss_total, loss_feat, loss_logit = self.distill_criterion(
                s_logits, teacher_logits_list, student_gmm, teacher_gmm_list
            )

            loss_total.backward()
            nn.utils.clip_grad_norm_(self.global_model.parameters(), max_norm=1.0)
            nn.utils.clip_grad_norm_(self.fusion_gmm.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss_total.item()
            total_feat_loss += loss_feat.item()
            total_logit_loss += loss_logit.item()
            steps += 1

            if steps >= max_steps:
                break

        denom = max(1, steps)
        return total_loss / denom, total_feat_loss / denom, total_logit_loss / denom


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    num_classes: int,
    label_names: list[str],
    device: torch.device,
) -> tuple[float, float, dict]:
    model.eval()
    all_preds, all_targets = [], []
    total_test_loss, num_batches = 0.0, 0

    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b, y_b = x_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
            logits, _ = model(x_b)
            loss = F.cross_entropy(logits, y_b)
            total_test_loss += loss.item()
            num_batches += 1

            preds = torch.argmax(logits, dim=-1)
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
# 8E. TRUST-IOV EPISODE ADAPTER (data path and resumable case runner)
# =============================================================================
# Everything above this banner is copied verbatim from the frozen FedCD notebook
# (federated_train_src/Src/FedCD.ipynb). This section replaces only the data path
# (behavior features, episode maps, episode proxy split) and adds exact resume
# between Kaggle sessions. The training round reproduces run_fedcd_simulation.
import hashlib
import random
from contextlib import redirect_stdout
from importlib.metadata import version as package_version
import shutil
import traceback
from tempfile import TemporaryDirectory

from torch.utils.data import Subset

TARGET = "multiclass_attack_type"
TRUST_FEATURES = [
    "Experience of Interaction",
    "Frequency of Interaction",
    "Timeliness of Interaction",
    "Quality of Received Message",
    "Total Trust",
]
TRUST_CLASSES = ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]
BACKBONES = ("StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet")
CLIENT_COUNTS = (10, 100)
ALPHAS = ("0.01", "0.1", "0.5")
SEEDS = (42, 1042, 2042)
ROUNDS = 30
WINDOW = 16
TRAIN_STRIDE = 1
TEST_STRIDE = 1
CLIENT_BATCH = 64
EVAL_BATCH = 1024
LEARNING_RATE = 1e-3
DISTILL_STEPS = 15
RUN_ROOT = "fedcd_trustiov"


def proxy_batch(model_name: str) -> int:
    """Server distillation batch of the frozen Trust-IoV FedCD runs (DAGSNet used 64)."""
    return 64 if model_name == "DAGSNet" else 512


def case_name(model_name: str, clients: int, alpha: str, seed: int) -> str:
    return f"fedcd_trustiov_k{clients}_{model_name.lower()}_alpha_{alpha}_seed{seed}"


def make_case(model_name: str, clients: int, alpha: str, seed: int) -> dict:
    if model_name not in BACKBONES or clients not in CLIENT_COUNTS or alpha not in ALPHAS or seed not in SEEDS:
        raise ValueError(f"Not a campaign case: {model_name}, K={clients}, alpha={alpha}, seed={seed}")
    return dict(id=case_name(model_name, clients, alpha, seed), method="FedCD", dataset="trustiov",
                model=model_name, clients=clients, alpha=alpha, seed=seed, rounds=ROUNDS,
                window_size=WINDOW, train_stride=TRAIN_STRIDE, test_stride=TEST_STRIDE,
                client_batch=CLIENT_BATCH, proxy_batch=proxy_batch(model_name), lr=LEARNING_RATE,
                distill_steps=DISTILL_STEPS, features=TRUST_FEATURES, classes=TRUST_CLASSES,
                partition="episode_windows_v1 length 3 seed 42",
                proxy="episode_proxy_split_v1 5% contiguous per client seed 42")


def campaign() -> list[dict]:
    return [make_case(model_name, clients, alpha, seed)
            for model_name in BACKBONES for clients in CLIENT_COUNTS for alpha in ALPHAS for seed in SEEDS]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def input_names(clients: int, alpha: str) -> dict:
    partitions = f"federated_partitions/trustiov/k{clients}"
    return {
        "train": "processed/trust_iov_train.csv",
        "test": "processed/trust_iov_test.csv",
        "windows": f"{partitions}/client_windows_dirichlet_alpha_{alpha}.json",
        "proxy": f"{partitions}/proxy_split_dirichlet_alpha_{alpha}.json",
    }


def locate_inputs(root: Path, manifest: dict, clients: int, alpha: str) -> tuple[dict, dict]:
    """Find each required input exactly once under root and check its recorded SHA-256."""
    paths, expected = {}, {}
    for key, name in input_names(clients, alpha).items():
        matches = [path for path in root.rglob(Path(name).name) if path.as_posix().endswith(name)]
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected exactly one {name} under {root}, found {len(matches)}")
        if file_sha256(matches[0]) != manifest[name]:
            raise ValueError(f"Input differs from the recorded checksum: {name}")
        paths[key], expected[name] = matches[0], manifest[name]
    return paths, expected


def load_trust_frames(train_path: Path, test_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = [pd.read_csv(path, low_memory=False) for path in (train_path, test_path)]
    for frame in frames:
        frame[TARGET] = frame[TARGET].astype(str).str.strip().replace({
            "ON_OFF_SELF_PROMOTING": "SELF_PROMOTING",
            "SELF_PROMO": "SELF_PROMOTING",
        })
    selected = [frame[[*TRUST_FEATURES, TARGET]] for frame in frames]
    for frame in selected:
        if frame[TRUST_FEATURES].isna().any().any():
            raise ValueError("Behavior features contain missing values")
        if sorted(frame[TARGET].unique()) != TRUST_CLASSES:
            raise ValueError(f"Unexpected Trust-IoV taxonomy: {sorted(frame[TARGET].unique())}")
    train = preprocess_trust_iov_df(selected[0], reference_df=selected[0])
    test = preprocess_trust_iov_df(selected[1], reference_df=selected[0])
    return train, test


def window_view(full: SlidingWindowDataset, starts) -> SlidingWindowDataset:
    view = copy.copy(full)  # shares X and y; only the window starts differ
    view.starts = np.asarray(starts, dtype=np.int64)
    return view


def load_episode_data(paths: dict, clients: int):
    """Client training views, the unlabeled server proxy view and the test set."""
    encoder = LabelEncoder()
    encoder.fit(TRUST_CLASSES)
    train, test = load_trust_frames(paths["train"], paths["test"])
    full = SlidingWindowDataset(train, TRUST_FEATURES, TARGET, WINDOW, TRAIN_STRIDE, encoder)
    spec = read_json(paths["windows"])
    split = read_json(paths["proxy"])
    if (spec.get("format"), spec.get("episode_len"), spec.get("seed")) != ("episode_windows_v1", 3, 42):
        raise ValueError("Not a length-3, seed-42 episode window map")
    if (spec["classes"], spec["window_size"], spec["stride"], spec["train_rows"], spec["num_clients"]) != (
            TRUST_CLASSES, WINDOW, TRAIN_STRIDE, len(full.X), clients):
        raise ValueError("Episode map does not match the data, window or client count")
    if (split.get("format"), split.get("source_sha256"), split.get("num_clients")) != (
            "episode_proxy_split_v1", file_sha256(paths["windows"]), clients):
        raise ValueError("Proxy split was not derived from this episode map")
    if set(spec["clients"]) != {str(cid) for cid in range(clients)} or set(split["clients"]) != set(spec["clients"]):
        raise ValueError(f"Expected exactly client IDs 0 through {clients - 1}")
    labels = full.y[full.starts + WINDOW - 1]
    for cid in range(clients):
        starts = np.asarray(spec["clients"][str(cid)], dtype=np.int64)
        counts = np.bincount(labels[starts], minlength=len(TRUST_CLASSES)).tolist()
        if counts != spec["label_counts"][str(cid)]:
            raise ValueError(f"Client {cid}: window labels differ from the map")
    owned = np.sort(np.concatenate([np.asarray(v, dtype=np.int64) for v in split["clients"].values()]
                                   + [np.asarray(split["proxy"], dtype=np.int64)]))
    if not np.array_equal(owned, full.starts):
        raise ValueError("Client and proxy windows must cover every training window exactly once")
    views = [window_view(full, sorted(split["clients"][str(cid)])) for cid in range(clients)]
    proxy = window_view(full, sorted(split["proxy"]))
    test_set = SlidingWindowDataset(test, TRUST_FEATURES, TARGET, WINDOW, TEST_STRIDE, encoder)
    return views, proxy, test_set


def pilot_subset(dataset, count: int):
    return Subset(dataset, np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int).tolist())


def pilot_test(test_set: SlidingWindowDataset, count: int):
    labels = test_set.y[test_set.starts + test_set.window_size - 1]
    keep = sorted(int(index) for label in range(len(TRUST_CLASSES)) for index in np.flatnonzero(labels == label)[:count])
    return Subset(test_set, keep)


def build_fedcd_models(model_name: str, num_features: int, num_classes: int):
    """Same constructors and fusion widths as run_fedcd_simulation."""
    window_size = WINDOW
    if model_name == "StandardMLP":
        in_dim = num_features * window_size
        global_model = StandardMLP(in_features=in_dim, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=256, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "Standard1DCNN":
        global_model = Standard1DCNN(window_size=window_size, n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=128, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "StandardGRU":
        global_model = StandardGRU(n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=224, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "LightweightBERT":
        global_model = LightweightBERT(window_size=window_size, n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=256, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "EXLSTM":
        global_model = EXLSTM(window_size=window_size, n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=128, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "DAGSNet":
        global_model = DAGSNet(window_size=window_size, n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=global_model.feature_dims[0], dim_m=128, fused_dim=128, num_components_J=3)
    else:
        raise ValueError(f"Unknown model architecture: {model_name}")
    return global_model, fusion_gmm


def rng_state(device: torch.device) -> dict:
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None)


def restore_rng(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if device.type == "cuda":
        if state["cuda"] is None:
            raise ValueError("A CUDA run cannot resume from a CPU segment")
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(content, path: Path) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(content, temp)
    temp.replace(path)


def run_case(directory: Path, case: dict, paths: dict, device: str, pilot: int, rounds: int, stop_after: int) -> None:
    model_name, num_clients, seed = case["model"], case["clients"], case["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_classes = len(TRUST_CLASSES)
    label_names = TRUST_CLASSES

    views, proxy_dataset, test_dataset = load_episode_data(paths, num_clients)
    if pilot:
        views = [pilot_subset(view, pilot) for view in views]
        proxy_dataset = pilot_subset(proxy_dataset, pilot * 4)
        test_dataset = pilot_test(test_dataset, pilot)

    print(f"\n{'=' * 80}", flush=True)
    print(f"  RUNNING FEDCD: {model_name.upper()} | TRUSTIOV EPISODE | K={num_clients} | ALPHA {case['alpha']}", flush=True)
    print(f"  Rounds: {rounds} | Client Batch: {CLIENT_BATCH} | Proxy Batch: {case['proxy_batch']}", flush=True)
    print(f"  Distillation Setup: GMM Components J=3 | MMD lambda=0.1 | Temperature tau=2.0", flush=True)
    print(f"  Device: {device}", flush=True)
    print(f"{'=' * 80}", flush=True)

    global_model, fusion_gmm = build_fedcd_models(model_name, len(TRUST_FEATURES), num_classes)
    latent_dim = global_model.latent_dim
    test_loader = DataLoader(test_dataset, batch_size=EVAL_BATCH, shuffle=False, drop_last=False,
                             pin_memory=(device == "cuda"))
    proxy_loader = DataLoader(proxy_dataset, batch_size=case["proxy_batch"], shuffle=True, drop_last=False,
                              pin_memory=(device == "cuda"))
    clients = []
    for cid, view in enumerate(views):
        if len(view) > 0:
            clients.append(FedCDClient(cid, view, batch_size=CLIENT_BATCH, lr=case["lr"], device=device))
    if len(clients) != num_clients:
        raise ValueError("Every client must keep at least one training window")

    print(f"  Active Clients: {len(clients)} | Model: {model_name} (Latent Dim d={latent_dim})", flush=True)
    print(f"  Train Windows: {sum(len(c.dataset) for c in clients):,} | Proxy Windows: {len(proxy_dataset):,} | Test Windows: {len(test_dataset):,}", flush=True)

    server = FedCDServer(global_model, fusion_gmm, proxy_loader, lr=case["lr"], device=device)

    ckpt_dir = directory / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path = ckpt_dir / "server_state_latest.pt"
    if model_name == "DAGSNet":
        with open(ckpt_dir / "classifier_config.json", "w") as f:
            json.dump(DAGSNET_CONFIG, f, indent=2)

    round_history, start = [], 0
    if state_path.is_file():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        if saved["case_id"] != case["id"] or saved["pilot"] != pilot:
            raise ValueError("Resume state belongs to another case")
        start = saved["round"]
        server.global_model.load_state_dict(saved["model_state_dict"])
        server.fusion_gmm.load_state_dict(saved["fusion_gmm_state_dict"])
        server.optimizer.load_state_dict(saved["optimizer_state_dict"])
        round_history = saved["round_history"]
        restore_rng(saved["rng"], server.device)
        print(f"  Resumed after round {start}", flush=True)
    if not start < stop_after <= rounds:
        raise ValueError(f"Segment must advance from round {start} to at most {rounds}")

    for r in range(start + 1, stop_after + 1):
        t0 = time.time()
        client_models = []
        client_weights = []
        round_train_loss = 0.0

        # 1. Local Client Training (Private D_k)
        for client in clients:
            local_model = copy.deepcopy(server.global_model)
            loss_epoch = client.train_epoch(local_model)
            if model_name == "DAGSNet":
                # CPU teacher storage preserves FP32 weights and full participation.
                local_model.zero_grad(set_to_none=True)
                local_model.cpu()
            client_models.append(local_model)
            client_weights.append(len(client.dataset))
            round_train_loss += loss_epoch

        # 2. Server Parameter Aggregation (Eq. 2)
        server.aggregate_parameters(client_models, client_weights)

        # 3. Server Consolidated Distillation on Proxy Dataset P (Eq. 3, 11, 12)
        distill_loss, feat_loss, logit_loss = server.distill_on_proxy(client_models, max_steps=DISTILL_STEPS)
        del client_models

        # 4. Global Evaluation on Master Test Set
        test_loss, test_acc, eval_metrics = evaluate_model(
            server.global_model, test_loader, num_classes, label_names, server.device
        )
        elapsed = time.time() - t0
        train_loss = round_train_loss / max(1, len(clients))

        eval_metrics["round"] = r
        eval_metrics["train_loss"] = float(train_loss)
        eval_metrics["distill_loss"] = float(distill_loss)
        eval_metrics["elapsed_s"] = float(elapsed)
        round_history.append(eval_metrics)

        # Save per-round sequential trajectory checkpoint strictly for audit
        atomic_save({
            "round": r,
            "seed": seed,
            "model_name": model_name,
            "dataset": "trustiov",
            "mode": f"dirichlet_alpha_{case['alpha']}",
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "fusion_gmm_state_dict": {k: v.cpu().clone() for k, v in server.fusion_gmm.state_dict().items()},
            "eval_metrics": eval_metrics,
            "class_names": label_names,
            **({"method": "FedCD", "classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if model_name == "DAGSNet" else {}),
        }, ckpt_dir / f"round_{r:02d}.pt")
        if model_name == "DAGSNet" and r == rounds:
            packed = server.global_model.compressed_state_dict()
            packed.update(seed=seed, round=r)
            atomic_save(packed, ckpt_dir / f"classifier_int8_round_{r:02d}.pt")
        atomic_save({
            "case_id": case["id"], "pilot": pilot, "round": r,
            "model_state_dict": server.global_model.state_dict(),
            "fusion_gmm_state_dict": server.fusion_gmm.state_dict(),
            "optimizer_state_dict": server.optimizer.state_dict(),
            "round_history": round_history,
            "rng": rng_state(server.device),
        }, state_path)

        print(
            f"  Round {r:>2}/{rounds} ({elapsed:.1f}s) | "
            f"Loss: {eval_metrics['loss']:.4f} | "
            f"Acc: {eval_metrics['accuracy']*100:.2f}% | "
            f"Macro-F1: {eval_metrics['macro_f1']:.4f} | "
            f"Distill: {distill_loss:.4f} | "
            f"MCC: {eval_metrics['mcc']:.4f}",
            flush=True,
        )

    if stop_after == rounds:
        write_json(directory / "results.json", {
            "config": case, "pilot": pilot, "class_names": label_names, "method": "FedCD",
            "client_windows": [len(c.dataset) for c in clients], "proxy_windows": len(proxy_dataset),
            "test_windows": len(test_dataset), "round_history": round_history,
            "final_metrics": round_history[-1], "final_macro_f1": round_history[-1]["macro_f1"],
            **({"classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if model_name == "DAGSNet" else {}),
        })


# =============================================================================
# 9E. CASE COMMAND LINE (one case per call; Kaggle sessions chain segments)
# =============================================================================

def code_identity() -> dict:
    return {"runner": file_sha256(Path(__file__).resolve())}


def read_bundle(directory: Path, case: dict, identity: dict) -> dict:
    status = read_json(directory / "status.json")
    if status["state"] not in ("COMPLETE", "PAUSED") or status["case_id"] != case["id"] \
            or read_json(directory / "configuration.json") != case:
        raise ValueError(f"Not a committed segment of {case['id']}: {directory}")
    if read_json(directory / "run_identity.json") != identity:
        raise ValueError(f"Source, inputs or execution settings changed: {directory}")
    number = status["completed_round"]
    checkpoints = directory / "checkpoints"
    missing = [r for r in range(1, number + 1) if not (checkpoints / f"round_{r:02d}.pt").is_file()]
    if missing or not (checkpoints / "server_state_latest.pt").is_file():
        raise ValueError(f"Missing checkpoints in {directory}: {missing}")
    return status


def import_segment(source: Path, directory: Path) -> None:
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary) / "segment"
        staging.mkdir()
        shutil.copytree(source / "checkpoints", staging / "checkpoints")
        for name in ("configuration.json", "run_identity.json", "status.json", "case.log"):
            shutil.copyfile(source / name, staging / name)
        staging.replace(directory)


class CaseLog:
    def __init__(self, stream):
        self.stream = stream
        self.console = sys.stdout

    def write(self, message):
        self.console.write(message)
        return self.stream.write(message)

    def flush(self):
        self.console.flush()
        self.stream.flush()


def execute(args, case: dict) -> None:
    manifest = read_json(Path(args.inputs_manifest))
    paths, expected = locate_inputs(Path(args.data_root), manifest, case["clients"], case["alpha"])
    if args.pilot and (args.device != "cpu" or args.pilot < 2):
        raise ValueError("Use a CPU pilot with at least two windows per client")
    if not args.pilot and args.device != "cuda":
        raise ValueError("A formal case requires CUDA")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU accelerator before running a formal case")
    rounds = args.pilot_rounds if args.pilot else ROUNDS
    target = args.stop_after if args.stop_after is not None else rounds
    if not 1 <= target <= rounds:
        raise ValueError(f"Segment must end at a round between 1 and {rounds}")
    directory = Path(args.output) / ("pilots" if args.pilot else "runs") / case["id"]
    identity = dict(source=code_identity(), inputs=expected, pilot=args.pilot, rounds=rounds, device=args.device,
                    threads=args.threads,
                    versions={name: package_version(name) for name in ("torch", "numpy", "pandas", "scikit-learn")})
    directory.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume_from:
        previous = read_bundle(Path(args.resume_from), case, identity)
        start = previous["completed_round"]
        if previous["state"] != "PAUSED" or start >= target:
            raise ValueError("Requested end round must advance the resumed case")
        import_segment(Path(args.resume_from), directory)
    else:
        directory.mkdir(exist_ok=False)
    torch.set_num_threads(args.threads)
    write_json(directory / "configuration.json", case)
    write_json(directory / "run_identity.json", identity)
    status = dict(case_id=case["id"], state="RUNNING", completed_round=start, final_round=rounds, pilot=args.pilot,
                  resumed_from=str(args.resume_from) if args.resume_from else None,
                  gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None)
    write_json(directory / "status.json", status)
    with (directory / "case.log").open("a", encoding="utf-8", buffering=1) as stream:
        with redirect_stdout(CaseLog(stream)):
            print(f"  {case['id']} | {args.device} | rounds {start + 1}-{target}/{rounds}", flush=True)
            try:
                run_case(directory, case, paths, args.device, args.pilot, rounds, target)
            except Exception:
                traceback.print_exc(file=stream)
                write_json(directory / "status.json", dict(status, state="FAILED"))
                raise
    state = "COMPLETE" if target == rounds else "PAUSED"
    write_json(directory / "status.json", dict(status, state=state, completed_round=target))
    print(f"{state}: {directory} (round {target}/{rounds})", flush=True)


def main():
    parser = argparse.ArgumentParser(description="FedCD on Trust-IoV episode partitions, one case per call")
    parser.add_argument("action", choices=("audit", "run", "plan"))
    parser.add_argument("--model", choices=BACKBONES, default="StandardMLP")
    parser.add_argument("--clients", type=int, choices=CLIENT_COUNTS, default=100)
    parser.add_argument("--alpha", choices=ALPHAS, default="0.01")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--data-root", default="/kaggle/input")
    parser.add_argument("--inputs-manifest", required=True)
    parser.add_argument("--output", default=f"/kaggle/working/{RUN_ROOT}")
    parser.add_argument("--resume-from")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4, 8), default=4)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--pilot-rounds", type=int, default=2)
    args = parser.parse_args()
    if args.action == "plan":
        cases = campaign()
        if len({case["id"] for case in cases}) != 108:
            raise ValueError("Expected 108 unique cases")
        print(json.dumps(cases, indent=2))
        return
    case = make_case(args.model, args.clients, args.alpha, args.seed)
    manifest = read_json(Path(args.inputs_manifest))
    paths, _ = locate_inputs(Path(args.data_root), manifest, case["clients"], case["alpha"])
    print(f"Inputs verified for {case['id']}: " + ", ".join(f"{key}={path}" for key, path in paths.items()), flush=True)
    if args.action == "run":
        execute(args, case)


if __name__ == "__main__":
    main()
