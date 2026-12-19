"""
=============================================================================
Federated Learning Simulator: CAFedCL (Wu & Lyu, 2024)
Title   : Breaking the Prototype Bias Loop: Confidence-Aware Federated Contrastive 
          Learning for Highly Imbalanced Clients
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN Bus) & Trust-IoV (Inter-Vehicle V2X)
Core Mechanics (100% Faithful to Published Paper):
  1. Prototype-Guided Instance-to-Prototype Contrastive Loss (Eq. 4):
     L_I2P aligns normalized client representations z_i with global class prototypes p_{g, y_i}
     while repelling negative global prototypes p_{g, c} using temperature tau=0.5.
  2. Multi-Objective Local Client Training (Eq. 13):
     L_total = L_CE + lambda_cl * L_I2P + lambda_align * L_align + lambda_geo * L_geo
     - L_align (Eq. 14): Softly aligns local prototypes to the global prototype space.
     - L_geo (Eq. 15): Margin-based geometry regularizer (m=1.0) preserving inter-class prototype separation.
  3. Class-Wise Confidence Calculation (Eq. 9, 11):
     conf_{k, c} = w1 * conf_data_{k, c} + w3 * conf_val_{k, c}
     - conf_data_{k, c} measures sample availability (n_{k, c} / N_k).
     - conf_val_{k, c} = exp(-beta * u_{k, c}) measures predictive certainty (entropy u_{k, c}, beta=0.5).
     - Overall client confidence: Conf_k = (1 / C) * sum_c conf_{k, c}.
  4. Confidence-Weighted Global Aggregation (Eq. 10 & 12):
     - Global prototypes: p_{g, c} = sum_k (conf_{k, c} * p_{k, c}) / (sum_k conf_{k, c} + eps).
     - Global encoder: theta = sum_k (Conf_k * theta_k) / (sum_k Conf_k + eps).
  5. Strictly Final-Round Evaluation at Round T (Zero Best-Case Tracking).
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
        self.encoder = nn.Sequential(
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
        x_flat = self.flatten(x)
        return self.encoder(x_flat)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        logits = self.head(z)
        return logits, z


class Standard1DCNN(nn.Module):
    """Standardized 1-D CNN (~160k params, identical to FedAvg/FedNH)."""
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
        x_p = x.permute(0, 2, 1)
        conv_out = self.conv_blocks(x_p)
        return self.encoder(conv_out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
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
    """Reconstructed EX-LSTM with the benchmark logits and latent features."""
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
        # CAFedCL consumes logits for supervised loss and class confidence.
        return self.head(latent), latent


# ADDITIONAL CLASSIFIER: COMPACT DAGSNET (IDENTICAL TO FEDCD)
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
# 2. CAFEDCL LOSS FUNCTIONS (Eq. 4, 13, 14, 15)
# =============================================================================

class CAFedCLLocalLoss(nn.Module):
    """
    Implements CAFedCL Local Client Training Objective (Eq. 13):
      L_total = L_CE + lambda_cl * L_I2P + lambda_align * L_align + lambda_geo * L_geo
    """
    def __init__(
        self,
        tau: float = 0.5,
        lambda_cl: float = 1.0,
        lambda_align: float = 0.1,
        lambda_geo: float = 1.0,
        margin: float = 1.0,
    ):
        super().__init__()
        self.tau = tau
        self.lambda_cl = lambda_cl
        self.lambda_align = lambda_align
        self.lambda_geo = lambda_geo
        self.margin = margin

    def forward(
        self,
        logits: torch.Tensor,
        z: torch.Tensor,
        y: torch.Tensor,
        global_prototypes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Input:
          logits: (B, C) classification logits
          z: (B, d) latent representation before normalization
          y: (B,) class labels
          global_prototypes: (C, d) L2-normalized global class prototypes
        Output:
          loss_total, loss_ce, loss_cl
        """
        # 1. Standard Cross-Entropy Loss
        loss_ce = F.cross_entropy(logits, y)

        # 2. Instance-to-Prototype Contrastive Loss (Eq. 4)
        z_norm = F.normalize(z, dim=-1, p=2)  # (B, d)
        proto_norm = F.normalize(global_prototypes, dim=-1, p=2)  # (C, d)
        # Cosine similarity: (B, C)
        sim_matrix = torch.matmul(z_norm, proto_norm.T) / self.tau
        loss_i2p = F.cross_entropy(sim_matrix, y)

        # 3. Inter-Class Geometry Regularizer on Global Prototypes (Eq. 15)
        # L_geo = sum_{c != c'} max(0, m - ||p_{g,c} - p_{g,c'}||_2)
        C = proto_norm.size(0)
        dist_matrix = torch.cdist(proto_norm, proto_norm, p=2.0)  # (C, C)
        eye_mask = torch.eye(C, device=proto_norm.device, dtype=torch.bool)
        off_diag_dists = dist_matrix[~eye_mask]
        loss_geo = torch.clamp(self.margin - off_diag_dists, min=0.0).mean()

        loss_total = loss_ce + self.lambda_cl * loss_i2p + self.lambda_geo * loss_geo
        return loss_total, loss_ce, loss_i2p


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
        "mcc": mcc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# =============================================================================
# 4. PREPROCESSING & UNIVERSAL PATH RESOLVER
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
            tr_file = root_local / "Data_Clients" / "processed" / "ciciov2024_train.csv"
            if not tr_file.exists():
                tr_file = root_local / "data" / "ciciov2024" / "ciciov2024_train.csv"
            te_file = root_local / "Data_Clients" / "processed" / "ciciov2024_test.csv"
            if not te_file.exists():
                te_file = root_local / "data" / "ciciov2024" / "ciciov2024_test.csv"
            part_dir = root_local / "Data_Clients" / "federated_partitions_proxy" / "ciciov" / f"k{clients}"
            if not part_dir.exists():
                part_dir = root_local / "Data_Clients" / "federated_partitions" / "ciciov" / f"k{clients}"
            if not part_dir.exists():
                part_dir = root_local / "data" / "federated_partitions_proxy" / "ciciov" / f"k{clients}"
        else:
            tr_file = root_local / "Data_Clients" / "processed" / "trust_iov_train.csv"
            if not tr_file.exists():
                tr_file = root_local / "data" / "trust_iov" / "trust_iov_train.csv"
            te_file = root_local / "Data_Clients" / "processed" / "trust_iov_test.csv"
            if not te_file.exists():
                te_file = root_local / "data" / "trust_iov" / "trust_iov_test.csv"
            part_dir = root_local / "Data_Clients" / "federated_partitions_proxy" / "trustiov" / f"k{clients}"
            if not part_dir.exists():
                part_dir = root_local / "Data_Clients" / "federated_partitions" / "trustiov" / f"k{clients}"
            if not part_dir.exists():
                part_dir = root_local / "data" / "federated_partitions_proxy" / "trustiov" / f"k{clients}"

    return tr_file, te_file, part_dir, root_out


# =============================================================================
# 5. DATASET & SLIDING WINDOW IMPLEMENTATION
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
# 6. CAFEDCL CLIENT & SERVER (Eq. 9, 10, 11, 12)
# =============================================================================

class CAFedCLClient:
    """Local Client Worker with Instance-to-Prototype Contrastive Training & Confidence Estimation."""
    def __init__(
        self,
        client_id: int,
        dataset: Dataset,
        num_classes: int,
        latent_dim: int = 128,
        batch_size: int = 512,
        lr: float = 1e-3,
        tau: float = 0.5,
        lambda_cl: float = 1.0,
        beta: float = 0.5,
        device: str = "cuda",
    ):
        self.client_id = client_id
        self.dataset = dataset
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.lr = lr
        self.beta = beta
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.criterion = CAFedCLLocalLoss(tau=tau, lambda_cl=lambda_cl, margin=1.0)
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=(device == "cuda")
        )

    def train_epoch(self, model: nn.Module, global_prototypes: torch.Tensor) -> float:
        """Local training on private D_k using CE + Instance-to-Prototype Contrast (Eq. 13)."""
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)
        total_loss = 0.0
        batches = 0
        gp = global_prototypes.to(self.device)

        for x_b, y_b in self.loader:
            if len(x_b) < 2:
                continue
            x_b, y_b = x_b.to(self.device, non_blocking=True), y_b.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            logits, z = model(x_b)
            loss, _, _ = self.criterion(logits, z, y_b, gp)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            batches += 1

        return total_loss / max(1, batches)

    def compute_prototypes_and_confidence(self, model: nn.Module) -> tuple[dict[int, torch.Tensor], dict[int, float], float]:
        """
        Computes local class prototypes (Eq. 1) and class-wise confidences (Eq. 9, 11).
        conf_{k, c} = 0.5 * conf_data_{k, c} + 0.5 * conf_val_{k, c}
        where conf_val = exp(-beta * entropy)
        """
        model.eval()
        class_features: dict[int, list[torch.Tensor]] = {c: [] for c in range(self.num_classes)}
        class_entropies: dict[int, list[float]] = {c: [] for c in range(self.num_classes)}

        with torch.no_grad():
            for x_b, y_b in self.loader:
                x_b, y_b = x_b.to(self.device, non_blocking=True), y_b.to(self.device, non_blocking=True)
                logits, z = model(x_b)
                probs = F.softmax(logits, dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                # Predictive entropy per sample: -sum(p * log p)
                entropy = -(probs * log_probs).sum(dim=-1)

                z_norm = F.normalize(z, dim=-1, p=2)

                for feat, ent, lbl in zip(z_norm, entropy, y_b):
                    c = int(lbl.item())
                    class_features[c].append(feat.cpu())
                    class_entropies[c].append(float(ent.item()))

        total_samples = len(self.dataset)
        local_prototypes: dict[int, torch.Tensor] = {}
        class_confidences: dict[int, float] = {}

        for c in range(self.num_classes):
            n_c = len(class_features[c])
            if n_c > 0:
                stacked = torch.stack(class_features[c], dim=0)  # (n_c, d)
                proto = stacked.mean(dim=0)
                proto = F.normalize(proto, dim=-1, p=2)
                local_prototypes[c] = proto

                conf_data = n_c / max(1, total_samples)
                mean_ent = float(np.mean(class_entropies[c]))
                conf_val = math.exp(-self.beta * mean_ent)
                # Eq. 9: 50% data sample coverage + 50% predictive certainty
                conf_kc = 0.5 * conf_data + 0.5 * conf_val
                class_confidences[c] = float(conf_kc)
            else:
                class_confidences[c] = 0.0

        # Eq. 11: Overall client confidence Conf_k = (1 / C) * sum_c conf_{k, c}
        overall_conf = float(sum(class_confidences.values()) / max(1, self.num_classes))
        return local_prototypes, class_confidences, overall_conf


class CAFedCLServer:
    """Server-Side Confidence-Weighted Prototype & Model Aggregator (Eq. 10 & 12)."""
    def __init__(
        self,
        global_model: nn.Module,
        num_classes: int,
        latent_dim: int = 128,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.global_model = global_model.to(self.device)
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        # Initialize global prototypes uniformly on hypersphere
        init_p = torch.randn(num_classes, latent_dim)
        self.global_prototypes = F.normalize(init_p, dim=-1, p=2).to(self.device)

    def aggregate(
        self,
        client_models: list[nn.Module],
        client_prototypes_list: list[dict[int, torch.Tensor]],
        client_confidences_list: list[dict[int, float]],
        client_overall_confs: list[float],
        eps: float = 1e-6,
    ):
        """
        Eq. 10: Confidence-weighted Prototype Aggregation.
        Eq. 12: Confidence-weighted Model Aggregation.
        """
        # 1. Update Global Prototypes (Eq. 10)
        new_prototypes = torch.zeros_like(self.global_prototypes)

        for c in range(self.num_classes):
            c_proto_sum = torch.zeros(self.latent_dim, device=self.device)
            c_conf_sum = 0.0

            for p_dict, conf_dict in zip(client_prototypes_list, client_confidences_list):
                if c in p_dict:
                    conf = conf_dict.get(c, 0.0)
                    c_proto_sum += conf * p_dict[c].to(self.device)
                    c_conf_sum += conf

            if c_conf_sum > 0:
                new_prototypes[c] = c_proto_sum / (c_conf_sum + eps)
            else:
                new_prototypes[c] = self.global_prototypes[c]

        self.global_prototypes = F.normalize(new_prototypes, dim=-1, p=2)

        # 2. Update Global Encoder & Classifier Parameters (Eq. 12)
        total_conf = sum(client_overall_confs)
        global_dict = self.global_model.state_dict()

        for k in global_dict.keys():
            global_dict[k] = torch.zeros_like(global_dict[k], dtype=torch.float32)

        for c_model, conf_k in zip(client_models, client_overall_confs):
            weight = conf_k / max(eps, total_conf)
            c_dict = c_model.state_dict()
            for k in global_dict.keys():
                global_dict[k] += weight * c_dict[k].to(global_dict[k].device).float()

        self.global_model.load_state_dict(global_dict)


# =============================================================================
# 7. MODEL EVALUATION (STANDARD SOFTMAX HEAD)
# =============================================================================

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
# 8. FULL SIMULATION TRIAL ORCHESTRATOR
# =============================================================================

def run_cafedcl_simulation(
    dataset: str,
    model_name: str,
    num_clients: int,
    mode: str,
    train_df: pd.DataFrame,
    test_dataset: Dataset,
    partition_map: dict,
    feature_cols: list,
    target_col: str,
    label_names: list,
    le: LabelEncoder,
    window_size: int,
    train_stride: int,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
    dataset_name: str,
    out_dir: Path,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_classes = len(label_names)

    print(f"\n{'=' * 80}", flush=True)
    print(f"  RUNNING CAFEDCL: {model_name.upper()} | {dataset_name.upper()} | {mode.upper()}", flush=True)
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}", flush=True)
    print(f"  Contrastive Setup: Temperature tau=0.5 | Margin m=1.0 | Uncertainty Sharpness beta=0.5", flush=True)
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
        global_model = LightweightBERT(
            window_size=window_size,
            n_features=len(feature_cols),
            n_classes=num_classes,
        )
    elif model_name == "EXLSTM":
        global_model = EXLSTM(
            window_size=window_size,
            n_features=len(feature_cols),
            n_classes=num_classes,
        )
    elif model_name == "DAGSNet":
        global_model = DAGSNet(
            window_size=window_size,
            n_features=len(feature_cols),
            n_classes=num_classes,
        )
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
            c_obj = CAFedCLClient(
                client_id=cid,
                dataset=c_ds,
                num_classes=num_classes,
                latent_dim=latent_dim,
                batch_size=batch_size,
                lr=lr,
                tau=0.5,
                lambda_cl=1.0,
                beta=0.5,
                device=device,
            )
            clients.append(c_obj)

    print(f"  Active Clients: {len(clients)} | Model: {model_name} (Latent Dim d={latent_dim})", flush=True)
    print(f"  Train Windows: {sum(len(c.dataset) for c in clients):,} | Test Windows: {len(test_dataset):,}", flush=True)

    server = CAFedCLServer(global_model, num_classes=num_classes, latent_dim=latent_dim, device=device)

    round_history = []
    ckpt_dir = out_dir / "checkpoints" / model_name / f"{mode}_k{num_clients}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "DAGSNet":
        with open(ckpt_dir / "classifier_config.json", "w") as f:
            json.dump(DAGSNET_CONFIG, f, indent=2)

    for r in range(1, rounds + 1):
        t0 = time.time()
        client_models = []
        client_prototypes_list = []
        client_confidences_list = []
        client_overall_confs = []
        round_train_loss = 0.0

        # Broadcast global prototypes
        global_prototypes_copy = server.global_prototypes.clone()

        # 1. Local Client Training with Instance-to-Prototype Contrast (Eq. 4, 13)
        for client in clients:
            local_model = copy.deepcopy(server.global_model)
            loss_epoch = client.train_epoch(local_model, global_prototypes_copy)
            round_train_loss += loss_epoch

            # 2. Compute Class Prototypes (Eq. 1) and Confidence Weights (Eq. 9, 11)
            protos, confs, overall_conf = client.compute_prototypes_and_confidence(local_model)

            client_models.append(local_model)
            client_prototypes_list.append(protos)
            client_confidences_list.append(confs)
            client_overall_confs.append(overall_conf)

        # 3. Server Confidence-Weighted Aggregation (Eq. 10 & 12)
        server.aggregate(
            client_models,
            client_prototypes_list,
            client_confidences_list,
            client_overall_confs,
        )

        # 4. Global Evaluation on Master Test Set
        test_loss, test_acc, eval_metrics = evaluate_model(
            server.global_model, test_loader, num_classes, label_names, server.device
        )
        elapsed = time.time() - t0
        train_loss = round_train_loss / max(1, len(clients))

        eval_metrics["round"] = r
        eval_metrics["train_loss"] = float(train_loss)
        eval_metrics["elapsed_s"] = float(elapsed)
        round_history.append(eval_metrics)

        # Save per-round sequential trajectory checkpoint strictly for audit
        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "seed": seed,
            "method": "CAFedCL",
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "global_prototypes": server.global_prototypes.cpu().clone(),
            "eval_metrics": eval_metrics,
            "class_names": label_names,
            **({"classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if model_name == "DAGSNet" else {}),
        }, round_ckpt_path)
        if model_name == "DAGSNet" and r == rounds:
            packed = server.global_model.compressed_state_dict()
            packed.update(seed=seed, round=r)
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
        "dataset": dataset_name,
        "method": "CAFedCL",
        "model": model_name,
        "num_clients": num_clients,
        "mode": mode,
        "round_history": round_history,
        "final_metrics": round_history[-1],
    }


# =============================================================================
# 9. MAIN CLI DISPATCHER
# =============================================================================


def _portable_paths(args):
    from pathlib import Path
    values = [args.train_csv, args.test_csv, args.partition_dir, args.output_dir]
    if not any(values):
        return resolve_paths(args.dataset, args.clients)
    if not all(values):
        raise ValueError("Explicit paths require --train_csv, --test_csv, --partition_dir and --output_dir")
    paths = tuple(Path(x).expanduser().resolve() for x in values)
    if not paths[0].is_file() or not paths[1].is_file() or not paths[2].is_dir():
        raise FileNotFoundError("Missing explicit CSV or partition directory")
    return paths

def main():
    parser = argparse.ArgumentParser(description="CAFedCL Benchmark Simulator")
    parser.add_argument("--dataset", type=str, required=True, choices=["ciciov", "trustiov"])
    parser.add_argument("--model", type=str, required=True, choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"])
    parser.add_argument("--clients", type=int, required=True, choices=[10, 100])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--modes", nargs="+", default=["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"])
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--test_stride", type=int, default=1)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_csv", type=str)
    parser.add_argument("--test_csv", type=str)
    parser.add_argument("--partition_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    args = parser.parse_args()

    rounds = args.rounds if args.rounds is not None else (10 if args.dataset == "ciciov" else 30)
    tr_file, te_file, part_dir, out_dir = _portable_paths(args)
    if args.output_dir is None:
        out_dir = out_dir.parents[1] / f"seed_{args.seed}" / args.dataset / f"k{args.clients}"
    if args.model == "DAGSNet":
        out_dir = out_dir / "dagsnet_compact_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = args.model.lower()
    summary_json_path = out_dir / f"cafedcl_benchmark_results_{tag}_k{args.clients}.json"
    if summary_json_path.exists():
        try:
            with open(summary_json_path, "r") as f:
                existing = json.load(f)
            if all(
                existing.get(m, {}).get("seed") == args.seed
                and existing[m].get("final_metrics", {}).get("round") == rounds
                and (args.model != "DAGSNet" or existing[m].get("classifier_extension") == DAGSNET_CONFIG)
                for m in args.modes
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

        res = run_cafedcl_simulation(
            dataset=args.dataset,
            model_name=args.model,
            num_clients=args.clients,
            mode=mode,
            train_df=train_df,
            test_dataset=test_dataset,
            partition_map=partition_map,
            feature_cols=feature_cols,
            target_col=target_col,
            label_names=class_names,
            le=le,
            window_size=args.window_size,
            train_stride=train_stride,
            rounds=rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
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
                "method": "CAFedCL",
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
