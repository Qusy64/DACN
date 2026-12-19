"""
=============================================================================
Federated Learning Simulator: MP-FedCL (Qiao et al., IEEE IoT-J 2024)
Title   : MP-FedCL: Multiprototype Federated Contrastive Learning for Edge Intelligence
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN Bus) & Trust-IoV (Inter-Vehicle V2X)
Method-specific mechanics:
  1. Shared backbone fe maps each window to z in R^128; head fc trains L_S.
  2. Local K-Means computes up to K centroids per observed class (Eq. 6-7).
  3. Server preserves the client centroids grouped by class (Eq. 8).
     The global class mean supplies underfull client/class sets (Eq. 9-10).
     No server re-clustering or invented zero prototypes are used.
  4. Contrastive loss uses same-class positives, dot products, tau=0.07, and
     stable class-wise log-softmax at each client/prototype slot (Eq. 11).
     Interpretation: the source's contradictory P(y) wording is resolved by
     Section IV-C's same-class attraction objective. No feature normalization.
  5. L_total = L_S + L_R (Eq. 12); L_S uses canonical benchmark focal loss.
  6. Client model parameters are sample-weighted averaged (Algorithm 1, line 9).
  7. Inference bypasses fc and chooses the nearest Euclidean prototype across
     the full global pool (Section IV-D, Algorithm 2, Eq. 13).
Shared preprocessing, windows, metrics and backbones follow the IoV benchmark.
=============================================================================
"""

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# 1. CANONICAL STANDARDIZED ARCHITECTURES (~130k - 160k params, BERT ~3.20M)
#    (100% BIT-FOR-BIT IDENTICAL PARAMETERS TO FEDAVG, FEDPROTO, FEDNH)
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
    """Standardized 1-D CNN (~160k params)."""
    def __init__(self, window_size: int = 16, n_features: int = 8, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.window_size = window_size
        self.latent_dim = 128
        self.n_classes = n_classes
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
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x_p = x.transpose(1, 2)
        h = self.conv_blocks(x_p)
        h = self.pool(h).squeeze(-1)
        return h

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        logits = self.head(z)
        return logits, z


class StandardGRU(nn.Module):
    """Standardized Gated Recurrent Unit (~145k params)."""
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
            nn.Linear(2 * hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
        )
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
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


# Shared EX-LSTM backbone for MP-FedCL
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
    """Shared EX-LSTM reconstruction with logits and 128-D prototype features."""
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
        early = first.mean(dim=1)
        latent = self.encoder(self.dropout(context))
        return early, latent

    def extract_features(self, x):
        return self.forward_features(x)[1]

    def forward(self, x):
        _, latent = self.forward_features(x)
        # The supervised task loss consumes logits; MP-FedCL inference uses features.
        return self.head(latent), latent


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
# 2. CLASS-BALANCED FOCAL LOSS & METRICS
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
# 3. MP-FEDCL CONTRASTIVE LOSS (Eq. 11)
# =============================================================================

class MPFedCLContrastiveLoss(nn.Module):
    """Eq. (11): class normalization for each client/prototype slot.

    Each class pool has shape [N*K, d], ordered by client then local centroid.
    Same-class positives follow Section IV-C's stated attraction objective;
    the paper's contradictory wording for P(y) is not used as negative attraction.
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        if temperature <= 0:
            raise ValueError("MP-FedCL temperature must be positive")
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor, global_pool: dict[int, torch.Tensor]) -> torch.Tensor:
        if not global_pool:
            return features.sum() * 0.0

        classes = sorted(global_pool)
        class_ids = torch.tensor(classes, dtype=torch.long, device=features.device)
        positive_mask = labels.unsqueeze(1) == class_ids.unsqueeze(0)
        valid = positive_mask.any(dim=1)
        if not valid.any():
            return features.sum() * 0.0

        # [N*K, C, d]: Eq. (11) sums over classes at a fixed client/k slot.
        prototypes = torch.stack([
            global_pool[c].detach().to(device=features.device, dtype=features.dtype)
            for c in classes
        ], dim=1)
        scores = torch.einsum("bd,scd->bsc", features[valid], prototypes) / self.temperature
        log_probs = F.log_softmax(scores, dim=-1)
        targets = positive_mask[valid].long().argmax(dim=1)
        positive_log_probs = log_probs.gather(
            2, targets[:, None, None].expand(-1, scores.size(1), 1)
        )
        return -positive_log_probs.mean()


# =============================================================================
# 4. LOCAL MULTIPROTOTYPE EXTRACTION & SERVER AGGREGATION + PADDING
# =============================================================================

def extract_client_multiprototypes(
    model: nn.Module,
    dataloader: DataLoader,
    num_classes: int,
    K: int,
    device: torch.device,
) -> dict[int, torch.Tensor]:
    """Cluster all local class embeddings on the client (Eq. 6-7)."""
    if K <= 0:
        raise ValueError("MP-FedCL cluster count must be positive")
    model.to(device)
    model.eval()
    class_features = {c: [] for c in range(num_classes)}

    with torch.no_grad():
        for x_b, y_b in dataloader:
            x_b = x_b.to(device, non_blocking=True)
            z = model.extract_features(x_b).cpu()
            for c in range(num_classes):
                mask = y_b == c
                if mask.any():
                    class_features[c].append(z[mask])

    client_prototypes = {}
    for c in range(num_classes):
        if not class_features[c]:
            client_prototypes[c] = None
            continue
        feats = torch.cat(class_features[c], dim=0).numpy()
        n_clusters = min(K, len(feats))
        if n_clusters == 1:
            centers = feats.mean(axis=0, keepdims=True)
        else:
            kmeans = KMeans(n_clusters=n_clusters, n_init=2, max_iter=100, random_state=42)
            centers = kmeans.fit(feats).cluster_centers_
        client_prototypes[c] = torch.tensor(centers, dtype=torch.float32)

    return client_prototypes


def aggregate_and_pad_prototypes(
    client_protos: list[dict[int, torch.Tensor]],
    num_classes: int,
    K: int,
    latent_dim: int,
) -> dict[int, torch.Tensor]:
    """Collect client centroids (Eq. 8), using class means only for Eq. 9-10.

    Complete K-centroid sets are retained unchanged. Following the cases in
    Eq. (10), an underfull client/class set is replaced by K copies of the
    global class mean. A globally unobserved class is omitted, not invented.
    """
    if K <= 0:
        raise ValueError("MP-FedCL cluster count must be positive")
    global_pool = {}
    for c in range(num_classes):
        valid_protos = [
            client_dict[c].detach().cpu()
            for client_dict in client_protos
            if client_dict.get(c) is not None and client_dict[c].shape[0] > 0
        ]
        if not valid_protos:
            continue
        if any(p.ndim != 2 or p.shape[1] != latent_dim or p.shape[0] > K for p in valid_protos):
            raise ValueError(f"Invalid MP-FedCL local prototype shape for class {c}")

        mean_proto = torch.cat(valid_protos, dim=0).mean(dim=0, keepdim=True)
        padded_protos = []
        for client_dict in client_protos:
            prototypes = client_dict.get(c)
            if prototypes is None or prototypes.shape[0] < K:
                padded_protos.append(mean_proto.repeat(K, 1))
            else:
                padded_protos.append(prototypes.detach().cpu().clone())
        global_pool[c] = torch.cat(padded_protos, dim=0)

    return global_pool


# =============================================================================
# 5. NEAREST MULTI-PROTOTYPE EVALUATION (Algorithm 2 & Eq. 13)
# =============================================================================

def evaluate_multiprototype(
    model: nn.Module,
    global_pool: dict[int, torch.Tensor],
    test_loader: DataLoader,
    num_classes: int,
    label_names: list[str],
    device: torch.device,
) -> tuple[float, float, dict]:
    model.eval()
    model.to(device)
    if not global_pool:
        raise ValueError("Cannot evaluate MP-FedCL without observed prototypes")
    all_preds = []
    all_targets = []
    total_test_loss = 0.0
    num_batches = 0

    classes = sorted(global_pool)
    prototype_counts = [global_pool[c].shape[0] for c in classes]
    all_prototypes = torch.cat([global_pool[c] for c in classes], dim=0).to(device)

    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b, y_b = x_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
            z = model.extract_features(x_b)

            # Algorithm 2 / Eq. (13), retaining every uploaded centroid.
            # cdist avoids a [batch, classes, N*K, latent_dim] broadcast tensor.
            distances = torch.cdist(z, all_prototypes)
            min_dists_per_class = torch.full((z.size(0), num_classes), 1e9, device=device)
            for c, class_distances in zip(classes, distances.split(prototype_counts, dim=1)):
                min_dists_per_class[:, c] = class_distances.min(dim=1).values
            preds = torch.argmin(min_dists_per_class, dim=1)

            loss = F.cross_entropy(-min_dists_per_class, y_b)
            total_test_loss += loss.item()
            num_batches += 1

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_b.cpu().numpy())

    all_preds_t = torch.tensor(all_preds, dtype=torch.long)
    all_targets_t = torch.tensor(all_targets, dtype=torch.long)

    cm_tensor = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(all_targets_t, all_preds_t):
        cm_tensor[t, p] += 1

    metrics = metrics_from_confusion_matrix(cm_tensor, label_names)
    avg_loss = float(total_test_loss / max(1, num_batches))
    metrics["loss"] = avg_loss
    return avg_loss, metrics["accuracy"], metrics


# =============================================================================
# 6. DATASET & PATHS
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
# 7. CLIENT & SERVER
# =============================================================================

class MPFedCLClient:
    def __init__(self, client_id: int, dataset: Dataset, batch_size: int = 512, lr: float = 1e-3, device: str = "cuda"):
        self.client_id = client_id
        self.dataset = dataset
        self.num_samples = len(dataset)
        self.batch_size = batch_size
        self.lr = lr
        self.device = device
        use_drop_last = (self.num_samples > batch_size)
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=use_drop_last,
            pin_memory=(device == "cuda")
        ) if self.num_samples > 1 else None
        # Eq. (6) uses all local embeddings, including singleton/remainder rows.
        self.prototype_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            pin_memory=(device == "cuda")
        )

    def train_epoch(
        self,
        model: nn.Module,
        global_pool: dict[int, torch.Tensor],
        criterion_reg: MPFedCLContrastiveLoss,
        criterion_cls: nn.Module,
        local_epochs: int = 1,
    ) -> float:
        if self.loader is None or self.num_samples <= 1:
            return 0.0
        model.train()
        model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)

        total_loss, total_steps = 0.0, 0
        for _ in range(local_epochs):
            for x, y in self.loader:
                if x.size(0) <= 1:
                    continue

                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits, z = model(x)
                loss_s = criterion_cls(logits, y)
                loss_r = criterion_reg(z, y, global_pool)
                loss = loss_s + loss_r
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item()
                total_steps += 1

        avg_loss = total_loss / max(1, total_steps)
        return float(avg_loss)

    def compute_multiprototypes(self, model: nn.Module, num_classes: int, K: int) -> dict[int, torch.Tensor]:
        return extract_client_multiprototypes(model, self.prototype_loader, num_classes, K, self.device)


class MPFedCLServer:
    def __init__(self, global_model: nn.Module, num_classes: int, K: int, latent_dim: int, device: str = "cuda"):
        self.global_model = global_model.to(device)
        self.num_classes = num_classes
        self.K = K
        self.latent_dim = latent_dim
        self.device = device
        self.global_pool = {}

    def aggregate(self, client_updates: list[tuple[dict, int]], client_protos: list[dict[int, torch.Tensor]]) -> None:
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
        self.global_pool = aggregate_and_pad_prototypes(client_protos, self.num_classes, self.K, self.latent_dim)


# =============================================================================
# 8. SIMULATION ORCHESTRATOR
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
        m = DAGSNet(window_size=window_size, n_features=n_features, n_classes=n_classes)
        return m, m.latent_dim
    raise ValueError(f"Unknown model name: {model_name}")


def run_mpfedcl_simulation(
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
    num_clusters_K: int = 3,
    tau: float = 0.07,
    device: str = "cuda",
    seed: int = 42,
    dataset_name: str = "ciciov",
    out_dir: Path = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_classes = len(class_names)

    print(f"\n{'=' * 80}", flush=True)
    print(f"  RUNNING MP-FEDCL: {model_name.upper()} | {dataset_name.upper()} | {mode.upper()}", flush=True)
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}", flush=True)
    print(f"  MP-FedCL Hyperparams: K Clusters per Class={num_clusters_K} | Temperature (tau)={tau}", flush=True)
    print(f"  Device: {device}", flush=True)
    print(f"{'=' * 80}", flush=True)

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

    global_model, latent_dim = build_model(model_name, window_size, len(feature_cols), num_classes)
    global_model = global_model.to(device)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        drop_last=False,
        pin_memory=(device == "cuda")
    )

    clients = []
    for client_id in range(num_clients):
        c_idxs = sorted(client_indices[client_id])
        df_client = train_df.iloc[c_idxs].reset_index(drop=True)
        c_ds = SlidingWindowDataset(df_client, feature_cols, class_col, window_size, train_stride, le)
        client = MPFedCLClient(client_id, c_ds, batch_size=batch_size, lr=lr, device=device)
        clients.append(client)

    print(f"  Active Clients: {sum(c.num_samples > 0 for c in clients)} | Model: {model_name} (Latent Dim d={latent_dim}) | K Centroids: {num_clusters_K}", flush=True)
    print(f"  Train Windows: {sum(len(c.dataset) for c in clients):,} | Test Windows: {len(test_dataset):,}", flush=True)

    server = MPFedCLServer(global_model, num_classes=num_classes, K=num_clusters_K, latent_dim=latent_dim, device=device)
    criterion_reg = MPFedCLContrastiveLoss(temperature=tau)
    initial_protos = [c.compute_multiprototypes(server.global_model, num_classes, num_clusters_K) for c in clients]
    server.global_pool = aggregate_and_pad_prototypes(initial_protos, num_classes, num_clusters_K, latent_dim)
    if not server.global_pool:
        raise ValueError("No MP-FedCL training windows produce observed prototypes")

    round_history = []
    ckpt_dir = out_dir / "checkpoints" / model_name / f"{mode}_k{num_clients}" if out_dir else Path(f"checkpoints/{model_name}/{mode}_k{num_clients}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "DAGSNet":
        with open(ckpt_dir / "classifier_config.json", "w") as f:
            json.dump(DAGSNET_CONFIG, f, indent=2)

    for r in range(1, rounds + 1):
        t0 = time.time()
        client_updates = []
        client_losses = []
        client_protos = []

        for client in clients:
            local_model = copy.deepcopy(server.global_model)
            c_loss = client.train_epoch(local_model, server.global_pool, criterion_reg, criterion, local_epochs=local_epochs)
            protos_dict = client.compute_multiprototypes(local_model, num_classes, num_clusters_K)
            c_state = {k: v.cpu().clone() for k, v in local_model.state_dict().items()}
            client_updates.append((c_state, client.num_samples))
            client_losses.append(c_loss)
            client_protos.append(protos_dict)
            del local_model

        server.aggregate(client_updates, client_protos)
        test_loss, test_acc, eval_metrics = evaluate_multiprototype(
            server.global_model, server.global_pool, test_loader, num_classes, class_names, server.device
        )
        elapsed = time.time() - t0

        avg_loss = float(np.mean(client_losses)) if client_losses else 0.0
        eval_metrics["round"] = r
        eval_metrics["train_loss"] = avg_loss
        eval_metrics["elapsed_s"] = elapsed
        round_history.append(eval_metrics)

        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "seed": seed,
            "method": "MP-FedCL",
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "global_pool": {c: p.cpu().clone() for c, p in server.global_pool.items()},
            "eval_metrics": eval_metrics,
            "class_names": class_names,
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
            flush=True,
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
    parser = argparse.ArgumentParser(description="MP-FedCL Federated Simulator")
    parser.add_argument("--dataset", type=str, default="ciciov", choices=["ciciov", "trustiov"])
    parser.add_argument("--model", type=str, default="LightweightBERT", choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"])
    parser.add_argument("--clients", type=int, default=10, choices=[10, 100])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_clusters", type=int, default=3, help="Number of local cluster prototypes K per class")
    parser.add_argument("--tau", type=float, default=0.07, help="Temperature for contrastive loss")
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
    if args.model == "DAGSNet":
        out_dir = out_dir / "dagsnet_compact_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    rounds = 10 if args.dataset == "ciciov" else 30
    if args.rounds:
        rounds = args.rounds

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
    train_labels = le.transform(train_df[target_col].values)

    test_dataset = SlidingWindowDataset(test_df, feature_cols, target_col, args.window_size, args.test_stride, le)
    print(f"\n  [Loaded Dataset] {args.dataset.upper()} | Train Rows: {len(train_df):,} | Test Windows: {len(test_dataset):,}")
    print(f"  [Taxonomy Classes ({len(class_names)})]: {class_names}")

    class_counts = np.bincount(train_labels, minlength=len(class_names))
    class_weights = compute_class_balanced_weights(class_counts, device=args.device)
    criterion = ClassBalancedFocalLoss(class_weights=class_weights, gamma=2.0)

    results = {}
    for mode in args.modes:
        res = run_mpfedcl_simulation(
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
            num_clusters_K=args.num_clusters,
            tau=args.tau,
            device=args.device,
            seed=args.seed,
            dataset_name=args.dataset,
            out_dir=out_dir,
        )
        results[mode] = res

    tag = args.model.lower()
    summary_json_path = out_dir / f"mpfedcl_benchmark_results_{tag}_k{args.clients}.json"
    with open(summary_json_path, "w") as f:
        summary_to_save = {
            m: {
                "dataset": args.dataset,
                "method": "MP-FedCL",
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
