"""TFL: paper-based reconstruction for the canonical IoV IDS benchmark.

Paper: Zhou et al., IEEE TVT 2021, DOI10.1109/TVT.2021.3077893.
Selected cloud, notation, context, optimizer and buffer choices are explicit in
METHOD_SPEC and exported method_config.json. This is not an author-code release.
EXLSTM is an authorized classifier extension using the established backbone-only
reconstruction and its trainable head; the original aggregation target is retained.
DAGSNet embeds the established compact-v2 classifier and trainable head verbatim.
Its missing-detail assumptions remain documented; compression uses FP32 kernels.
"""
import argparse
import base64
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder

class StandardMLP(nn.Module):
    """Standardized Multi-Layer Perceptron (~134k params, identical to centralized baseline)."""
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
        self.head = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.extract_features(x)
        logits = self.head(z)
        return logits, z


class Standard1DCNN(nn.Module):
    """Standardized 1-D CNN (~160k params, identical to FedAvg)."""
    def __init__(self, window_size: int = 16, n_features: int = 8, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.window_size = window_size
        self.latent_dim = 128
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
    """Standardized 2-Layer Canonical GRU with Dual Pooling (~147k params, identical to FedAvg)."""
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
    Lightweight BERT Transformer Encoder for IoV Intrusion Detection.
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

        # 1. Continuous Input Frame Projection to d_model embedding space
        self.input_projection = nn.Linear(n_features, d_model)

        # 2. Learnable [CLS] Token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # 3. Learnable Positional Embeddings for (window_size + 1) positions
        self.pos_embedding = nn.Parameter(torch.zeros(1, window_size + 1, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.emb_dropout = nn.Dropout(dropout)

        # 4. 4-Layer Transformer Encoder Stack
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

        # 5. Projection to Canonical Latent Space (d = 128)
        self.encoder = nn.Sequential(
            nn.Linear(d_model, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 6. Classification Head (128 -> n_classes)
        self.head = nn.Linear(latent_dim, n_classes)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts both intermediate Transformer encoder output (cls_rep) and projected latent (z).
        Required for multi-level feature distillation (e.g., FedCD).
        Input : (B, window_size, n_features)
        Output: tuple(cls_rep, z) where cls_rep is (B, d_model=256) and z is (B, latent_dim=128)
        """
        B, W, D = x.shape

        # Linear projection of input temporal frames: (B, W, d_model)
        x_proj = self.input_projection(x)

        # Prepend [CLS] token: (B, W + 1, d_model)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_seq = torch.cat([cls_tokens, x_proj], dim=1)

        # Add positional embeddings
        x_seq = x_seq + self.pos_embedding[:, : W + 1, :]
        x_seq = self.emb_dropout(x_seq)

        # Transformer Encoder pass
        enc_out = self.transformer_encoder(x_seq)

        # Extract [CLS] representation at index 0: (B, d_model)
        cls_rep = enc_out[:, 0, :]

        # Project to standardized latent dimension: (B, latent_dim=128)
        z = self.encoder(cls_rep)
        return cls_rep, z

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts the standardized 128-dimensional latent embedding vector z.
        Input : (B, window_size, n_features)
        Output: (B, latent_dim=128)
        """
        _, z = self.forward_features(x)
        return z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both classification logits and latent representation.
        Input : (B, window_size, n_features)
        Output: (logits, z) where logits is (B, n_classes) and z is (B, latent_dim)
        """
        _, z = self.forward_features(x)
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
    """Paper-guided EX-LSTM backbone with trainable latent128 and class head."""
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
        # Retain the shared feature interface; TFL uses logits and raw latent.
        early = first.mean(dim=1)
        latent = self.encoder(self.dropout(context))
        return early, latent

    def extract_features(self, x):
        return self.forward_features(x)[1]

    def forward(self, x):
        _, latent = self.forward_features(x)
        # TFL cross-entropy trains the same class head aggregated at both tiers.
        return self.head(latent), latent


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
    tr_name = "ciciov2024_train.csv" if dataset == "ciciov" else "trust_iov_train.csv"
    te_name = "ciciov2024_test.csv" if dataset == "ciciov" else "trust_iov_test.csv"

    kaggle_input = Path("/kaggle/input/")
    kaggle_proc = Path("/kaggle/working/processed/")
    local_proc = Path("data/processed/")
    data_clients_proc = Path("Data_Clients/processed/")

    tr_file, te_file = None, None
    if kaggle_input.exists():
        tr_matches = list(kaggle_input.glob(f"**/{tr_name}"))
        te_matches = list(kaggle_input.glob(f"**/{te_name}"))
        if tr_matches and te_matches:
            tr_file, te_file = tr_matches[0], te_matches[0]

    if tr_file is None or te_file is None:
        if (kaggle_proc / tr_name).exists() and (kaggle_proc / te_name).exists():
            tr_file, te_file = kaggle_proc / tr_name, kaggle_proc / te_name
        elif (data_clients_proc / tr_name).exists() and (data_clients_proc / te_name).exists():
            tr_file, te_file = data_clients_proc / tr_name, data_clients_proc / te_name
        elif (local_proc / tr_name).exists() and (local_proc / te_name).exists():
            tr_file, te_file = local_proc / tr_name, local_proc / te_name

    if tr_file is None or te_file is None:
        raise FileNotFoundError(f"Could not resolve train/test CSVs for dataset: {dataset} ({tr_name}, {te_name})")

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
    def __init__(self, df: pd.DataFrame, feature_cols: list, target_col: str, window_size: int, stride: int, label_encoder: LabelEncoder):
        self.window_size = window_size
        self.X = df[feature_cols].values.astype(np.float32)
        if target_col in df.columns:
            vals = df[target_col].values
            if pd.api.types.is_integer_dtype(vals.dtype):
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


# Frozen acquisition-context bytes selected before any benchmark outcomes.
EMBEDDED_CONTEXTS = {
    10: {"sha256": '291ba08c2ffcdfb091815a673003ed4e8c67ba8560d66b905d2b051ee018b2bf', "base64": (
        'ew0KICAiY2xpZW50cyI6IFsNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNC41MTU5MTA0NzM3MzYsDQogICAgICAiY2xpZW50X2lkIjogMCwN'
        'CiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTczMzM3Nzg3NywNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAzOTQ2OTI5ODE2LA0KICAgICAgInJhZGl1c19k'
        'ZWdyZWVzIjogMC4wMDAyNzE4NTI1MzUsDQogICAgICAicnN1X2lkIjogMiwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTcuOTE4ODQ1NjMxMzM3LA0KICAg'
        'ICAgInRoZXRhX2RlZ3JlZXMiOiA0OS44MjY2NjU1OTExNDkNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA0LjA2MjU3OTE2NDgw'
        'NCwNCiAgICAgICJjbGllbnRfaWQiOiAxLA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5Nzk0Mjc5NTUyLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOC45OTk4'
        'NDM2NzIxMzcsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDI1ODM3ODIxOCwNCiAgICAgICJyc3VfaWQiOiAwLA0KICAgICAgInNwZWVkX21fcGVy'
        'X3MiOiA4LjkxMjY1MjA3OTk5NiwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNTQuMDY5MDI3NTY5MjIxDQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmlu'
        'Z19yYWRpYW5zIjogMC45NzE0Mzc2MzgyMjEsDQogICAgICAiY2xpZW50X2lkIjogMiwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDE5NDkxMTA4OSwNCiAg'
        'ICAgICJsb25naXR1ZGUiOiAxMzkuMDAyMTMzMTYyNDI3LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyMzYwNTYyNzQsDQogICAgICAicnN1X2lk'
        'IjogMSwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjIuNzYxNDQzNzY4ODcsDQogICAgICAidGhldGFfZGVncmVlcyI6IDE2LjgxNTg4NDY0MzgzMw0KICAg'
        'IH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDQuOTg2NDg0OTYwMzE0LA0KICAgICAgImNsaWVudF9pZCI6IDMsDQogICAgICAibGF0aXR1'
        'ZGUiOiAzNC45OTk4NjgxNzI4MjQsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMjAzNzA2NjIyNiwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAw'
        'MTM2OTM5MDcyLA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDkuMzAxNTA4MTM2NzA2LA0KICAgICAgInRoZXRhX2RlZ3Jl'
        'ZXMiOiAxNC42NDEzODUzMDQ1ODgNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA0LjI4MzQ5MjgzODcwNywNCiAgICAgICJjbGll'
        'bnRfaWQiOiA0LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5Nzg1MDMxNTUzLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDc5MDE2OTgwMTEsDQogICAg'
        'ICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDIzNjM3ODMyOSwNCiAgICAgICJyc3VfaWQiOiA0LA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxMS4xMTU2OTMz'
        'MjA2OTQsDQogICAgICAidGhldGFfZGVncmVlcyI6IDU4LjI0NDg2NjU2MDUwMg0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDQu'
        'MzUwMDg3NjA1OTg0LA0KICAgICAgImNsaWVudF9pZCI6IDUsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk3MjYwODk1NSwNCiAgICAgICJsb25naXR1ZGUi'
        'OiAxMzkuMDAzODk2MTc5MDIsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDI5MjkyNjE1MiwNCiAgICAgICJyc3VfaWQiOiAyLA0KICAgICAgInNw'
        'ZWVkX21fcGVyX3MiOiAyNC43NDkyMzUyNDk0NDMsDQogICAgICAidGhldGFfZGVncmVlcyI6IDYwLjc0NjQ1NTY1NDI1OQ0KICAgIH0sDQogICAgew0KICAg'
        'ICAgImJlYXJpbmdfcmFkaWFucyI6IDMuNjQ2NjE1NjkzMzU4LA0KICAgICAgImNsaWVudF9pZCI6IDYsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk4NTY1'
        'NjYzOTYsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNzc0MDU1MjU2NiwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjk2NDU2MDE3LA0KICAg'
        'ICAgInJzdV9pZCI6IDQsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDE0Ljg5MDA4NzMwNDc5LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2NS42MDUxMDEz'
        'ODI1MDgNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAwLjgwMTcxMTcwMzM0NywNCiAgICAgICJjbGllbnRfaWQiOiA3LA0KICAg'
        'ICAgImxhdGl0dWRlIjogMzUuMDAwMTUxNjAwNjMsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMDE0NjczMzMxNiwNCiAgICAgICJyYWRpdXNfZGVncmVl'
        'cyI6IDAuMDAwMjEwOTgyMDMsDQogICAgICAicnN1X2lkIjogMCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjQuMDM1Mzg4MjE2Mjg1LA0KICAgICAgInRo'
        'ZXRhX2RlZ3JlZXMiOiAzMS40MzY4NDY2MTM4NjUNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjg1Mjk0MTQyNjczNSwNCiAg'
        'ICAgICJjbGllbnRfaWQiOiA4LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5ODc1MjE0MDkyLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDU4NTUyMTYw'
        'NDMsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDE5MTEzODQ3NiwNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAx'
        'My40MzAxODYwMDk1NTYsDQogICAgICAidGhldGFfZGVncmVlcyI6IDg2LjU1OTg3NDE3MzIxNA0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFk'
        'aWFucyI6IDQuMjM3Mzk1OTg4NDg4LA0KICAgICAgImNsaWVudF9pZCI6IDksDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk4MzkxMTk3NzcsDQogICAgICAi'
        'bG9uZ2l0dWRlIjogMTM5LjAwNTkxNzI2NTIxMywNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTgwOTA3NDEsDQogICAgICAicnN1X2lkIjogMywN'
        'CiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjAuMzcyMjgzMTAwMzU0LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA0NS4zNzU4NTIyOTMyNzINCiAgICB9DQog'
        'IF0sDQogICJjbG91ZF9wb3dlciI6IDEuMCwNCiAgImNvbmZpZ3VyZWRfcnN1cyI6IDUsDQogICJuZXR3b3JrX2NhcGFjaXR5IjogMTAsDQogICJwcm92ZW5h'
        'bmNlIjogIlN5bnRoZXRpYyBhY3F1aXNpdGlvbiBzbmFwc2hvdHMsIGluZGVwZW5kZW50IG9mIElEUyBmZWF0dXJlcy9sYWJlbHMvcmVzdWx0cy4iLA0KICAi'
        'cm91bmRfcG9saWN5IjogIlN0YXRpYyBhY3Jvc3Mgcm91bmRzOyBzYW1lIG1hbmlmZXN0IGFjcm9zcyBkYXRhc2V0cy9iYWNrYm9uZXMvc3BsaXRzIGZvciB0'
        'aGlzIEsuIiwNCiAgInJvdW5kaW5nIjogIjEyIGRlY2ltYWwgcGxhY2VzIGZvciByZWFsaXplZCBjb29yZGluYXRlcywgc3BlZWQsIHRoZXRhLCByYWRpdXMs'
        'IGJlYXJpbmcuIiwNCiAgInJzdXMiOiBbDQogICAgew0KICAgICAgImxhdGl0dWRlIjogMzUuMCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMCwNCiAgICAg'
        'ICJwb3dlciI6IDAuMSwNCiAgICAgICJyc3VfaWQiOiAwDQogICAgfSwNCiAgICB7DQogICAgICAibGF0aXR1ZGUiOiAzNS4wLA0KICAgICAgImxvbmdpdHVk'
        'ZSI6IDEzOS4wMDIsDQogICAgICAicG93ZXIiOiAwLjIsDQogICAgICAicnN1X2lkIjogMQ0KICAgIH0sDQogICAgew0KICAgICAgImxhdGl0dWRlIjogMzUu'
        'MCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA0LA0KICAgICAgInBvd2VyIjogMC4zLA0KICAgICAgInJzdV9pZCI6IDINCiAgICB9LA0KICAgIHsNCiAg'
        'ICAgICJsYXRpdHVkZSI6IDM1LjAsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNiwNCiAgICAgICJwb3dlciI6IDAuNCwNCiAgICAgICJyc3VfaWQiOiAz'
        'DQogICAgfSwNCiAgICB7DQogICAgICAibGF0aXR1ZGUiOiAzNS4wLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDgsDQogICAgICAicG93ZXIiOiAwLjUs'
        'DQogICAgICAicnN1X2lkIjogNA0KICAgIH0NCiAgXSwNCiAgInNjaGVtYSI6ICJ0ZmxfY25uX2NvbnRleHRfdjEiLA0KICAic2VlZCI6IDQyNDINCn0NCg=='
    )},
    100: {"sha256": '1f62bfc7e8b7fc6fb1b570cd4e5714928c28241b6957ed1a11c8c15c1a5c840c', "base64": (
        'ew0KICAiY2xpZW50cyI6IFsNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNC41MTU5MTA0NzM3MzYsDQogICAgICAiY2xpZW50X2lkIjogMCwN'
        'CiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTczMzM3Nzg3NywNCiAgICAgICJsb25naXR1ZGUiOiAxMzguOTk5OTQ2OTI5ODE2LA0KICAgICAgInJhZGl1c19k'
        'ZWdyZWVzIjogMC4wMDAyNzE4NTI1MzUsDQogICAgICAicnN1X2lkIjogMCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTcuOTE4ODQ1NjMxMzM3LA0KICAg'
        'ICAgInRoZXRhX2RlZ3JlZXMiOiA0OS44MjY2NjU1OTExNDkNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA0LjA2MjU3OTE2NDgw'
        'NCwNCiAgICAgICJjbGllbnRfaWQiOiAxLA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5Nzk0Mjc5NTUyLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDM4'
        'NDM2NzIxMzcsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDI1ODM3ODIxOCwNCiAgICAgICJyc3VfaWQiOiAyLA0KICAgICAgInNwZWVkX21fcGVy'
        'X3MiOiA4LjkxMjY1MjA3OTk5NiwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNTQuMDY5MDI3NTY5MjIxDQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmlu'
        'Z19yYWRpYW5zIjogMC45NzE0Mzc2MzgyMjEsDQogICAgICAiY2xpZW50X2lkIjogMiwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDE5NDkxMTA4OSwNCiAg'
        'ICAgICJsb25naXR1ZGUiOiAxMzkuMDA4MTMzMTYyNDI3LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyMzYwNTYyNzQsDQogICAgICAicnN1X2lk'
        'IjogNCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjIuNzYxNDQzNzY4ODcsDQogICAgICAidGhldGFfZGVncmVlcyI6IDE2LjgxNTg4NDY0MzgzMw0KICAg'
        'IH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDQuOTg2NDg0OTYwMzE0LA0KICAgICAgImNsaWVudF9pZCI6IDMsDQogICAgICAibGF0aXR1'
        'ZGUiOiAzNC45OTk4NjgxNzI4MjQsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMjAzNzA2NjIyNiwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAw'
        'MTM2OTM5MDcyLA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDkuMzAxNTA4MTM2NzA2LA0KICAgICAgInRoZXRhX2RlZ3Jl'
        'ZXMiOiAxNC42NDEzODUzMDQ1ODgNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA0LjI4MzQ5MjgzODcwNywNCiAgICAgICJjbGll'
        'bnRfaWQiOiA0LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5Nzg1MDMxNTUzLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDU5MDE2OTgwMTEsDQogICAg'
        'ICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDIzNjM3ODMyOSwNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxMS4xMTU2OTMz'
        'MjA2OTQsDQogICAgICAidGhldGFfZGVncmVlcyI6IDU4LjI0NDg2NjU2MDUwMg0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDQu'
        'MzUwMDg3NjA1OTg0LA0KICAgICAgImNsaWVudF9pZCI6IDUsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk3MjYwODk1NSwNCiAgICAgICJsb25naXR1ZGUi'
        'OiAxMzkuMDAzODk2MTc5MDIsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDI5MjkyNjE1MiwNCiAgICAgICJyc3VfaWQiOiAyLA0KICAgICAgInNw'
        'ZWVkX21fcGVyX3MiOiAyNC43NDkyMzUyNDk0NDMsDQogICAgICAidGhldGFfZGVncmVlcyI6IDYwLjc0NjQ1NTY1NDI1OQ0KICAgIH0sDQogICAgew0KICAg'
        'ICAgImJlYXJpbmdfcmFkaWFucyI6IDMuNjQ2NjE1NjkzMzU4LA0KICAgICAgImNsaWVudF9pZCI6IDYsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk4NTY1'
        'NjYzOTYsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMzc0MDU1MjU2NiwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjk2NDU2MDE3LA0KICAg'
        'ICAgInJzdV9pZCI6IDIsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDE0Ljg5MDA4NzMwNDc5LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2NS42MDUxMDEz'
        'ODI1MDgNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAwLjgwMTcxMTcwMzM0NywNCiAgICAgICJjbGllbnRfaWQiOiA3LA0KICAg'
        'ICAgImxhdGl0dWRlIjogMzUuMDAwMTUxNjAwNjMsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNjE0NjczMzMxNiwNCiAgICAgICJyYWRpdXNfZGVncmVl'
        'cyI6IDAuMDAwMjEwOTgyMDMsDQogICAgICAicnN1X2lkIjogMywNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjQuMDM1Mzg4MjE2Mjg1LA0KICAgICAgInRo'
        'ZXRhX2RlZ3JlZXMiOiAzMS40MzY4NDY2MTM4NjUNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjg1Mjk0MTQyNjczNSwNCiAg'
        'ICAgICJjbGllbnRfaWQiOiA4LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5ODc1MjE0MDkyLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDc4NTUyMTYw'
        'NDMsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDE5MTEzODQ3NiwNCiAgICAgICJyc3VfaWQiOiA0LA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAx'
        'My40MzAxODYwMDk1NTYsDQogICAgICAidGhldGFfZGVncmVlcyI6IDg2LjU1OTg3NDE3MzIxNA0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFk'
        'aWFucyI6IDQuMjM3Mzk1OTg4NDg4LA0KICAgICAgImNsaWVudF9pZCI6IDksDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk4MzkxMTk3NzcsDQogICAgICAi'
        'bG9uZ2l0dWRlIjogMTM5LjAwNTkxNzI2NTIxMywNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTgwOTA3NDEsDQogICAgICAicnN1X2lkIjogMywN'
        'CiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjAuMzcyMjgzMTAwMzU0LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA0NS4zNzU4NTIyOTMyNzINCiAgICB9LA0K'
        'ICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjM5MTQxODg5MDI0NywNCiAgICAgICJjbGllbnRfaWQiOiAxMCwNCiAgICAgICJsYXRpdHVkZSI6'
        'IDM0Ljk5OTk1NjM5Mzk0MSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA3ODI5MTAwOTU4LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxNzYz'
        'NzQ1MTksDQogICAgICAicnN1X2lkIjogNCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTEuMjAzNzQ3MDcyNTA5LA0KICAgICAgInRoZXRhX2RlZ3JlZXMi'
        'OiA2NC4yOTExODY2NDcyNA0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDUuNzY2OTAzMTI4NzUzLA0KICAgICAgImNsaWVudF9p'
        'ZCI6IDExLA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5OTUwOTI1Nzk0LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDAwODY0NTM3MDMsDQogICAgICAi'
        'cmFkaXVzX2RlZ3JlZXMiOiA5Ljk0MTA4NjdlLTA1LA0KICAgICAgInJzdV9pZCI6IDAsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDExLjQxMDA1MjIyMTI0'
        'MiwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogMzkuMDMwNzA0MjEzODU3DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMi45OTIx'
        'OTk5MDU1NjYsDQogICAgICAiY2xpZW50X2lkIjogMTIsDQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAwMzgzOTU0ODQsDQogICAgICAibG9uZ2l0dWRlIjog'
        'MTM5LjAwNzc0NDkwNDQ5NCwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjU3OTY4ODU1LA0KICAgICAgInJzdV9pZCI6IDQsDQogICAgICAic3Bl'
        'ZWRfbV9wZXJfcyI6IDIzLjYyOTE2Mzc0MzU1LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA0NC4wNTAzMzE0NzU3MzMNCiAgICB9LA0KICAgIHsNCiAgICAg'
        'ICJiZWFyaW5nX3JhZGlhbnMiOiAwLjY4NDQ2NDIxNDQ5NCwNCiAgICAgICJjbGllbnRfaWQiOiAxMywNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDEwODA2'
        'NjIzMSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA0MTMyNDIyNDcyLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxNzA5MjEwOTcsDQogICAg'
        'ICAicnN1X2lkIjogMiwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjAuMTA0NjU1NzcwNzQ5LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA4NS4wMzUzNzE4'
        'Nzk2MzMNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAwLjM5NjQwOTA5NTkyNCwNCiAgICAgICJjbGllbnRfaWQiOiAxNCwNCiAg'
        'ICAgICJsYXRpdHVkZSI6IDM1LjAwMDA2NDY5NzI4NCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA2MTU0NTY4NTkxLA0KICAgICAgInJhZGl1c19kZWdy'
        'ZWVzIjogMC4wMDAxNjc1NjI0OSwNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxNy4zMzc1NDYzODk4MzQsDQogICAgICAi'
        'dGhldGFfZGVncmVlcyI6IDU1LjY1NjUzMDI0OTEzMw0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDUuNzA4MTI0NzE4NjcyLA0K'
        'ICAgICAgImNsaWVudF9pZCI6IDE1LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5ODk4NzcyNTY2LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDAxNTYx'
        'ODM0NzMsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDE4NjExODk2OSwNCiAgICAgICJyc3VfaWQiOiAwLA0KICAgICAgInNwZWVkX21fcGVyX3Mi'
        'OiAyMi44NzU5MTk0NDExNjMsDQogICAgICAidGhldGFfZGVncmVlcyI6IDczLjY1MjU1NjQxNzY4Mg0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdf'
        'cmFkaWFucyI6IDEuMDk0MDA5MjMxOTcxLA0KICAgICAgImNsaWVudF9pZCI6IDE2LA0KICAgICAgImxhdGl0dWRlIjogMzUuMDAwMjM2NTkzOTk1LA0KICAg'
        'ICAgImxvbmdpdHVkZSI6IDEzOS4wMDQxMjIyMDg4MjcsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDI2NjI5MjUzOCwNCiAgICAgICJyc3VfaWQi'
        'OiAyLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxMi4yMDA2NjMwMDAyODEsDQogICAgICAidGhldGFfZGVncmVlcyI6IDI3Ljc3NjYzOTc5MTkwOA0KICAg'
        'IH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDQuMTU5MDM3Mjk1NTQ1LA0KICAgICAgImNsaWVudF9pZCI6IDE3LA0KICAgICAgImxhdGl0'
        'dWRlIjogMzQuOTk5OTIzODAzNTU4LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOC45OTk5NTI5MzE0NTMsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiA4Ljk1'
        'NjE5NjdlLTA1LA0KICAgICAgInJzdV9pZCI6IDAsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDE5LjgwMzg3MjMxMjY0MywNCiAgICAgICJ0aGV0YV9kZWdy'
        'ZWVzIjogNDQuMDg3MTgxNjA3NTI5DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMS40MjE0ODY4MjQ5MDYsDQogICAgICAiY2xp'
        'ZW50X2lkIjogMTgsDQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAxNTAzNjA0OTYsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMDAyMjYxODU4MiwNCiAg'
        'ICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTUyMDUyMjI1LA0KICAgICAgInJzdV9pZCI6IDAsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDE2LjI5OTAy'
        'NDU5MjY4OCwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogMS4xMDA0NTU2OTAyMzYNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAw'
        'LjM0NzUwNDg0MDE4OSwNCiAgICAgICJjbGllbnRfaWQiOiAxOSwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDAzODIyNDE4MywNCiAgICAgICJsb25naXR1'
        'ZGUiOiAxMzkuMDA4MTA1NTMyMzYsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDExMjI0MTU1NywNCiAgICAgICJyc3VfaWQiOiA0LA0KICAgICAg'
        'InNwZWVkX21fcGVyX3MiOiAyMi45MTk1MjU4NjEwMzYsDQogICAgICAidGhldGFfZGVncmVlcyI6IDczLjcyMjU1MjI3Nzg5DQogICAgfSwNCiAgICB7DQog'
        'ICAgICAiYmVhcmluZ19yYWRpYW5zIjogNS44MTE2OTI2NjY0MzYsDQogICAgICAiY2xpZW50X2lkIjogMjAsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk4'
        'OTQwNzE1NjcsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNDIwNzc2NTkxMSwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjMzMjExMjkyLA0K'
        'ICAgICAgInJzdV9pZCI6IDIsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDE3LjU0NzI0NTcyODEzMywNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogMS45MDUw'
        'NTU3NjcwNzENCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA1LjcxMDY5ODQzNDY3NywNCiAgICAgICJjbGllbnRfaWQiOiAyMSwN'
        'CiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTk3MDczNTYyLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDIwNDU0MDc1NDYsDQogICAgICAicmFkaXVzX2Rl'
        'Z3JlZXMiOiA1LjQwMjA4MjJlLTA1LA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDIxLjA5ODAxMzgwMjYxMSwNCiAgICAg'
        'ICJ0aGV0YV9kZWdyZWVzIjogNDcuNDc5MDQ2MDYzMTkzDQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNS42NDc4MzczOTk2MiwN'
        'CiAgICAgICJjbGllbnRfaWQiOiAyMiwNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTgyOTkxNzkwMSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA2MjMw'
        'NjcwNTM2LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyODY1OTUyMTQsDQogICAgICAicnN1X2lkIjogMywNCiAgICAgICJzcGVlZF9tX3Blcl9z'
        'IjogMTcuOTAzOTQ3ODQ3NzgzLA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2OS43NDAzMTQzMzU0NjINCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5n'
        'X3JhZGlhbnMiOiAyLjEzNTE0MjUxMjQ0MywNCiAgICAgICJjbGllbnRfaWQiOiAyMywNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDA5NzQxMjMzOCwNCiAg'
        'ICAgICJsb25naXR1ZGUiOiAxMzkuMDA3OTM4MzM1OTc5LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxMTUyODkyNjcsDQogICAgICAicnN1X2lk'
        'IjogNCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogNi40MDE5MjUxMzQ4MzYsDQogICAgICAidGhldGFfZGVncmVlcyI6IDYxLjY1MjM4MTA0MTAyNw0KICAg'
        'IH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDAuMTc0NTMxOTk2MjgyLA0KICAgICAgImNsaWVudF9pZCI6IDI0LA0KICAgICAgImxhdGl0'
        'dWRlIjogMzUuMDAwMDE5MjAzNDkyLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDQxMDg5MDkwMDcsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAw'
        'MDExMDU4OTA4NiwNCiAgICAgICJyc3VfaWQiOiAyLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAyNC44NTk5OTI0MTgyNTMsDQogICAgICAidGhldGFfZGVn'
        'cmVlcyI6IDgyLjk4NTMzMjM3ODg0NQ0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDMuNjU2MjYwNDI0ODQ4LA0KICAgICAgImNs'
        'aWVudF9pZCI6IDI1LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5ODg3MjQyNTY3LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDc4MDA2MDY4NDgsDQog'
        'ICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDIyOTA2NzM4NywNCiAgICAgICJyc3VfaWQiOiA0LA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAyMC4yNTUz'
        'NzIwMDE4OSwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNjYuNzk4MDgxNTc2OTg5DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjog'
        'NS4zNTQyODkzODc2NTksDQogICAgICAiY2xpZW50X2lkIjogMjYsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk4MDA3NzcxNTYsDQogICAgICAibG9uZ2l0'
        'dWRlIjogMTM5LjAwNDE0ODkxOTQ1NCwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjQ4NzMwMjY2LA0KICAgICAgInJzdV9pZCI6IDIsDQogICAg'
        'ICAic3BlZWRfbV9wZXJfcyI6IDExLjIyNTY2NzE2OTc1MSwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogMTkuMTI2MzcyMzM4NjEzDQogICAgfSwNCiAgICB7'
        'DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMy43NjkwNDQwNzk1ODQsDQogICAgICAiY2xpZW50X2lkIjogMjcsDQogICAgICAibGF0aXR1ZGUiOiAzNC45'
        'OTk4MjUxMDE3MDMsDQogICAgICAibG9uZ2l0dWRlIjogMTM4Ljk5OTc1ODgzMzY2NiwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjk3OTEwNDE0'
        'LA0KICAgICAgInJzdV9pZCI6IDAsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDcuMzQ2NTc5MzU5NTcyLA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAzOS42'
        'MTYzMjkxNjYwMTQNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjc5NjU3Mzc4MTUxOSwNCiAgICAgICJjbGllbnRfaWQiOiAy'
        'OCwNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTkwNzM3NDQ5OCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzguOTk5ODc5NDA4NjU2LA0KICAgICAgInJhZGl1'
        'c19kZWdyZWVzIjogMC4wMDAxNTIwNTgzOTYsDQogICAgICAicnN1X2lkIjogMCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogOS44MDgwMzI1Mzg5NjEsDQog'
        'ICAgICAidGhldGFfZGVncmVlcyI6IDUzLjc2MDcxMTMzMzM5OQ0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDMuMjczMTEyNzQ5'
        'MzIyLA0KICAgICAgImNsaWVudF9pZCI6IDI5LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5OTcxMjQwNDI4LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4w'
        'MDM3ODI1OTE3MjIsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDIxOTMwMjI0LA0KICAgICAgInJzdV9pZCI6IDIsDQogICAgICAic3BlZWRfbV9w'
        'ZXJfcyI6IDExLjMwODk5NjExOTEzMiwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNjEuNzY3MDM3NjU1MTgyDQogICAgfSwNCiAgICB7DQogICAgICAiYmVh'
        'cmluZ19yYWRpYW5zIjogMS4yNjEyNjYwMTI0NzIsDQogICAgICAiY2xpZW50X2lkIjogMzAsDQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAxMzMwNDY2MTQs'
        'DQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwODA0MjU0OTU5OCwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTM5Njg0ODk1LA0KICAgICAgInJz'
        'dV9pZCI6IDQsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDYuNTI1MjUxNjY1NTU2LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2LjYzMzE4MzY5MzAyMg0K'
        'ICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDUuMzc4ODIyNDMyMTk2LA0KICAgICAgImNsaWVudF9pZCI6IDMxLA0KICAgICAgImxh'
        'dGl0dWRlIjogMzQuOTk5ODY5Nzk4MDg1LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDYxMDIzOTkyOTUsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAw'
        'LjAwMDE2NTY0NDY2MywNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiA4Ljc5MjYwOTIxNTQ4MSwNCiAgICAgICJ0aGV0YV9k'
        'ZWdyZWVzIjogMzcuMTc3MDAwNTA2NjYyDQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNS4xOTEzMDM5MjU4OTksDQogICAgICAi'
        'Y2xpZW50X2lkIjogMzIsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk3ODkzNzcyOTMsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMjEwOTM2MjE1LA0K'
        'ICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyMzczMjI1NzUsDQogICAgICAicnN1X2lkIjogMSwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTkuMDMx'
        'MzEzNzM2MjA4LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAxNS4zMzY3NzQ5MDgzNDENCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMi'
        'OiA1LjY3MzAxNTg3ODk5OSwNCiAgICAgICJjbGllbnRfaWQiOiAzMywNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTg0MjI4ODI4MywNCiAgICAgICJsb25n'
        'aXR1ZGUiOiAxMzkuMDAwMjI1NTY5NTY0LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyNzUyMzU1NjEsDQogICAgICAicnN1X2lkIjogMCwNCiAg'
        'ICAgICJzcGVlZF9tX3Blcl9zIjogMjIuOTIxNDg3MzI4OTU4LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAxMi4yMzE5MTc0NTY1MjcNCiAgICB9LA0KICAg'
        'IHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjY5MzY0NzQ2OTE3MSwNCiAgICAgICJjbGllbnRfaWQiOiAzNCwNCiAgICAgICJsYXRpdHVkZSI6IDM0'
        'Ljk5OTg1NDE0OTgwMSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA1NzYzMjA1NTk1LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyNzgxMDc2'
        'NiwNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxNi4zOTUxNDg2NzgxNzgsDQogICAgICAidGhldGFfZGVncmVlcyI6IDc3'
        'Ljk3MzEzMjA2OTMwMQ0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDQuMjYyMTk3MzgzNTg4LA0KICAgICAgImNsaWVudF9pZCI6'
        'IDM1LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5Nzg0NzY5NDEzLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOC45OTk4OTU5ODA5MSwNCiAgICAgICJyYWRp'
        'dXNfZGVncmVlcyI6IDAuMDAwMjM5MDQ4NDgyLA0KICAgICAgInJzdV9pZCI6IDAsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDEwLjc1MjAxNTg3NTY5MSwN'
        'CiAgICAgICJ0aGV0YV9kZWdyZWVzIjogMzIuMjEyNzEwMDMwODA3DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMS4wODI5ODI2'
        'NDYxNzgsDQogICAgICAiY2xpZW50X2lkIjogMzYsDQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAxODI0MDQwNjksDQogICAgICAibG9uZ2l0dWRlIjogMTM5'
        'LjAwMjA5Njc4MDUxMywNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjA2NDg5MDEyLA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3BlZWRf'
        'bV9wZXJfcyI6IDEzLjQ3MDEwMjQ0Njc4MSwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNjAuNzI4MTk1MDM0OTINCiAgICB9LA0KICAgIHsNCiAgICAgICJi'
        'ZWFyaW5nX3JhZGlhbnMiOiAxLjY1NjI0NDA5MDA0NSwNCiAgICAgICJjbGllbnRfaWQiOiAzNywNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDIyMTQ5Nzg2'
        'OSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA3OTgxMDI3MzA1LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyMjIzMDg5NSwNCiAgICAgICJy'
        'c3VfaWQiOiA0LA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxNy4wMjc5OTQ0MTg0MDcsDQogICAgICAidGhldGFfZGVncmVlcyI6IDc3LjYzOTk2OTYwNzM3'
        'DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMy45NjY1MDI2MTE4MiwNCiAgICAgICJjbGllbnRfaWQiOiAzOCwNCiAgICAgICJs'
        'YXRpdHVkZSI6IDM0Ljk5OTgzNDA0NjAzMiwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAxODQ2NjY4MTU3LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjog'
        'MC4wMDAyMjU5NDU1MSwNCiAgICAgICJyc3VfaWQiOiAxLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiA5Ljc4MzA4NzQ4MzAwMywNCiAgICAgICJ0aGV0YV9k'
        'ZWdyZWVzIjogNTMuNjk5NTU2Nzk5MTM4DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMy4zMjg5MDI0NjYwNDYsDQogICAgICAi'
        'Y2xpZW50X2lkIjogMzksDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5NDY2OTMzMjcsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNTcxODc0NTE3LA0K'
        'ICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyODYyNjE5MDksDQogICAgICAicnN1X2lkIjogMywNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTkuODI3'
        'NTQ3OTE5NjE3LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2OS4yMDQxODA3MTc1NjQNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMi'
        'OiAwLjE2ODg5MzY3NDMzNSwNCiAgICAgICJjbGllbnRfaWQiOiA0MCwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDA0NTA0Mjc3MSwNCiAgICAgICJsb25n'
        'aXR1ZGUiOiAxMzkuMDA0MjY0MTUyNDE0LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyNjc5NjUyMDEsDQogICAgICAicnN1X2lkIjogMiwNCiAg'
        'ICAgICJzcGVlZF9tX3Blcl9zIjogMTguODg0NTc2OTA5OTI5LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA1Ni4yMjA4NzE3OTg3NjUNCiAgICB9LA0KICAg'
        'IHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAxLjUyNzM3OTcxNzc4OSwNCiAgICAgICJjbGllbnRfaWQiOiA0MSwNCiAgICAgICJsYXRpdHVkZSI6IDM1'
        'LjAwMDE3NzE5MTc5NSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAwMDA3Njk3OTA0LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxNzczNTg5'
        'MywNCiAgICAgICJyc3VfaWQiOiAwLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAyMi4xNjMzNjIzNTI4MTQsDQogICAgICAidGhldGFfZGVncmVlcyI6IDMz'
        'LjE2Mzg5NDY0ODQ5Ng0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDIuNjg3Mzk1MjczNDAyLA0KICAgICAgImNsaWVudF9pZCI6'
        'IDQyLA0KICAgICAgImxhdGl0dWRlIjogMzUuMDAwMDU2NTM1MzQ5LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOC45OTk4ODQyMDYzOTcsDQogICAgICAicmFk'
        'aXVzX2RlZ3JlZXMiOiAwLjAwMDEyODg1ODA3OCwNCiAgICAgICJyc3VfaWQiOiAwLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiA1LjU4NzgxMzk1MzQ1OSwN'
        'CiAgICAgICJ0aGV0YV9kZWdyZWVzIjogMzkuNjU5NDU3NjA1NTI3DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMC41Mzg0MDI5'
        'MjIyODYsDQogICAgICAiY2xpZW50X2lkIjogNDMsDQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAwOTQyMDA1MzgsDQogICAgICAibG9uZ2l0dWRlIjogMTM5'
        'LjAwMjE1NzcyMDk1NSwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTgzNzEwNzU0LA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3BlZWRf'
        'bV9wZXJfcyI6IDIzLjU3OTgzMjI1Mzk3MiwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNzUuMzY4NDIxMzY1ODA1DQogICAgfSwNCiAgICB7DQogICAgICAi'
        'YmVhcmluZ19yYWRpYW5zIjogNC40Mjk3NzIwNTgzMzIsDQogICAgICAiY2xpZW50X2lkIjogNDQsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5MDE3MzQ0'
        'NDIsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNzk3MTQ2NDY4NywNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTAyMzI0ODk0LA0KICAgICAg'
        'InJzdV9pZCI6IDQsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDEwLjk2NzI1NzkyNzQwNCwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNjcuNjQ4NzA1OTI3'
        'OTk2DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMS4yNjE0Njc1NzYzMTksDQogICAgICAiY2xpZW50X2lkIjogNDUsDQogICAg'
        'ICAibGF0aXR1ZGUiOiAzNS4wMDAyNzY2Nzc2ODIsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNjA4ODQyMjczOSwNCiAgICAgICJyYWRpdXNfZGVncmVl'
        'cyI6IDAuMDAwMjkwNDYzNjMsDQogICAgICAicnN1X2lkIjogMywNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjEuNzM1OTI2MDAxMDUxLA0KICAgICAgInRo'
        'ZXRhX2RlZ3JlZXMiOiA0MS4xNzcxNDY5Nzc4MDgNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjM4OTUwNzgwNTEyMSwNCiAg'
        'ICAgICJjbGllbnRfaWQiOiA0NiwNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTkzMzU5NzI3NCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA3NzM3NjY1'
        'NDY1LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyNzA2MDgwNzUsDQogICAgICAicnN1X2lkIjogNCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjog'
        'MjQuMDg1ODUzNDMzNzgyLA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2NC4wODAzODAwMzQ4ODQNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3Jh'
        'ZGlhbnMiOiAwLjE0MTUwMzUxNTIxMSwNCiAgICAgICJjbGllbnRfaWQiOiA0NywNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDAxMDEwNzUxNCwNCiAgICAg'
        'ICJsb25naXR1ZGUiOiAxMzkuMDA2MDcwOTUyMDMyLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogNy4xNjY4MzUyZS0wNSwNCiAgICAgICJyc3VfaWQiOiAz'
        'LA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAyMS40MDIwOTU5Mzk3MjEsDQogICAgICAidGhldGFfZGVncmVlcyI6IDc2LjYxMTA3NDg1Mzk5Ng0KICAgIH0s'
        'DQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDIuNzcyNTk5MzgwMzA0LA0KICAgICAgImNsaWVudF9pZCI6IDQ4LA0KICAgICAgImxhdGl0dWRl'
        'IjogMzUuMDAwMDI0MzI2OTE1LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDE5MzcwOTE4NzIsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiA2Ljc0NDc5'
        'OWUtMDUsDQogICAgICAicnN1X2lkIjogMSwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTkuOTQ3NzE4NzgyOTU3LA0KICAgICAgInRoZXRhX2RlZ3JlZXMi'
        'OiA2Ni41OTIzMzE4NjQ0MTUNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA1LjEwMTQ3MzM3ODUzNSwNCiAgICAgICJjbGllbnRf'
        'aWQiOiA0OSwNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTg4MjU1MjcxLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDYwNDgxNTE2MjgsDQogICAgICAi'
        'cmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDEyNjkzNDgwNywNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxOC40ODA3MTQ0MTQy'
        'MywNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNTEuNTc4Njg2NTk2MzgzDQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMi4wNDEz'
        'MzQzODg1MjQsDQogICAgICAiY2xpZW50X2lkIjogNTAsDQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAyMDA1OTM1MjEsDQogICAgICAibG9uZ2l0dWRlIjog'
        'MTM5LjAwMTg5Nzk2OTUxNCwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjI1MDUxMDYzLA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3Bl'
        'ZWRfbV9wZXJfcyI6IDYuNzI5NTU2MDgwMjU2LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAzMC40Njg0MzE4MzMyNzMNCiAgICB9LA0KICAgIHsNCiAgICAg'
        'ICJiZWFyaW5nX3JhZGlhbnMiOiAwLjkzMTA1NTExMzM0OSwNCiAgICAgICJjbGllbnRfaWQiOiA1MSwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDEwNDU5'
        'MTU1MywNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA2MDc3ODMwOTMyLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxMzAzNzI3MjMsDQogICAg'
        'ICAicnN1X2lkIjogMywNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjAuMDQzNTQyMjYwNTk4LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2LjkwNjcwMDYz'
        'MzY0OA0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDUuODUwNzExODUzMDYxLA0KICAgICAgImNsaWVudF9pZCI6IDUyLA0KICAg'
        'ICAgImxhdGl0dWRlIjogMzQuOTk5OTEyNzI3NTI3LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDAxODkwNTc3MjMsDQogICAgICAicmFkaXVzX2RlZ3Jl'
        'ZXMiOiAwLjAwMDIwODIyODk3OCwNCiAgICAgICJyc3VfaWQiOiAwLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiA5LjQzMTM0NzM5MzI3NiwNCiAgICAgICJ0'
        'aGV0YV9kZWdyZWVzIjogOS40OTU5NzM1OTg1MzQNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAwLjg1NjM0OTE3MzE1NCwNCiAg'
        'ICAgICJjbGllbnRfaWQiOiA1MywNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDEyODU3MDc3NSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA0MTExNTA4'
        'MjgyLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxNzAxODk3MjEsDQogICAgICAicnN1X2lkIjogMiwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjog'
        'Ny41NDQ1ODczODE1ODcsDQogICAgICAidGhldGFfZGVncmVlcyI6IDI3LjM0OTQ0NDc2MzUyOQ0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFk'
        'aWFucyI6IDMuNTM4Mjg2NTExMDk2LA0KICAgICAgImNsaWVudF9pZCI6IDU0LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5OTAzMTc2NzU2LA0KICAgICAg'
        'ImxvbmdpdHVkZSI6IDEzOS4wMDE3Njg4NjM5NDQsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDI1MDU5NjUyMiwNCiAgICAgICJyc3VfaWQiOiAx'
        'LA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAyMy4zOTc1NjAyMDAxMjMsDQogICAgICAidGhldGFfZGVncmVlcyI6IDI4LjA2MzgxMDM2NTE2Ng0KICAgIH0s'
        'DQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDQuODc0OTk2NDUxMDM4LA0KICAgICAgImNsaWVudF9pZCI6IDU1LA0KICAgICAgImxhdGl0dWRl'
        'IjogMzQuOTk5OTE4OTY2MzMxLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDYwMTMyOTQwNTcsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiA4LjIxMTY5'
        'MTNlLTA1LA0KICAgICAgInJzdV9pZCI6IDMsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDE4LjA0MDg5Nzc3OTYyNywNCiAgICAgICJ0aGV0YV9kZWdyZWVz'
        'IjogMjEuMzE2ODIwMzgzMjg0DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNC4xNzc4NTY5MTM5OTEsDQogICAgICAiY2xpZW50'
        'X2lkIjogNTYsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk3NzkxNzI5MTYsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMTg2OTI2NTY4OSwNCiAgICAg'
        'ICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjU2NjI0MzU4LA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDEyLjc1MTY2ODI0'
        'NDA4LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAyOC4wNDI4OTMzMDc0MTgNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAyLjM2'
        'MTY3NDg5ODc5NSwNCiAgICAgICJjbGllbnRfaWQiOiA1NywNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDEyNTkyNTI0OCwNCiAgICAgICJsb25naXR1ZGUi'
        'OiAxMzkuMDAxODcyNjg2ODg5LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxNzkwNjkyNSwNCiAgICAgICJyc3VfaWQiOiAxLA0KICAgICAgInNw'
        'ZWVkX21fcGVyX3MiOiAxNi43NDU0OTY4Mjc5NjIsDQogICAgICAidGhldGFfZGVncmVlcyI6IDI2Ljc5MDYyMzUwMzQzMQ0KICAgIH0sDQogICAgew0KICAg'
        'ICAgImJlYXJpbmdfcmFkaWFucyI6IDEuNjMwODQwMDUzNDM3LA0KICAgICAgImNsaWVudF9pZCI6IDU4LA0KICAgICAgImxhdGl0dWRlIjogMzUuMDAwMTc4'
        'MTIwNjczLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDc5ODkyOTIxLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxNzg0NDIyNDEsDQogICAg'
        'ICAicnN1X2lkIjogNCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTQuMzQ3NDQyMTgyNzk1LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAzOC43Mjc2Mjcz'
        'NTc1MTgNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjA0NTQxMzA2ODY2NiwNCiAgICAgICJjbGllbnRfaWQiOiA1OSwNCiAg'
        'ICAgICJsYXRpdHVkZSI6IDM1LjAwMDAxODIxMjQxMiwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAxODExMjI1ODUxLA0KICAgICAgInJhZGl1c19kZWdy'
        'ZWVzIjogMC4wMDAxODk2NTA2NTYsDQogICAgICAicnN1X2lkIjogMSwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTUuMzk0ODc4OTUxMzkxLA0KICAgICAg'
        'InRoZXRhX2RlZ3JlZXMiOiAzMi4yMjAyNDMxMzEyMzQNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAwLjAzNDk2MzgzODIsDQog'
        'ICAgICAiY2xpZW50X2lkIjogNjAsDQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAwMDY3MzI5NSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA0MTkyNDkw'
        'NDcyLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxOTI2MDgxODksDQogICAgICAicnN1X2lkIjogMiwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjog'
        'MTkuMjI5NTA1ODc1OTc5LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAzOC40MzI5MDEyMDE1MzMNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3Jh'
        'ZGlhbnMiOiAzLjYyMDkwMzIwNDUzOSwNCiAgICAgICJjbGllbnRfaWQiOiA2MSwNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTk2MzE5NTYwOSwNCiAgICAg'
        'ICJsb25naXR1ZGUiOiAxMzkuMDA3OTI5MTg2MjE1LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogNy45ODA2OTg4ZS0wNSwNCiAgICAgICJyc3VfaWQiOiA0'
        'LA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxNi4xMDAyNjE3MjkzOTIsDQogICAgICAidGhldGFfZGVncmVlcyI6IDg3LjE2NjcxODYwMTgxMg0KICAgIH0s'
        'DQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDIuNTAxODIwNzc2MTcxLA0KICAgICAgImNsaWVudF9pZCI6IDYyLA0KICAgICAgImxhdGl0dWRl'
        'IjogMzUuMDAwMTUxNTQwMjQ3LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDE3OTYzNjg2ODMsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDI1'
        'MzgzMDk2NywNCiAgICAgICJyc3VfaWQiOiAxLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiA4LjUwNDUzNzcyMjQ4OCwNCiAgICAgICJ0aGV0YV9kZWdyZWVz'
        'IjogNC44Mjg1MjYzMTY4OTcNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjU3NTU4MTAxNjM2OCwNCiAgICAgICJjbGllbnRf'
        'aWQiOiA2MywNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTkyNDYyMjg2NCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzguOTk5ODM3MzU4OTk1LA0KICAgICAg'
        'InJhZGl1c19kZWdyZWVzIjogMC4wMDAxNzkyNTkwNTYsDQogICAgICAicnN1X2lkIjogMCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTYuMzU1MjMxNjQ1'
        'MzQ2LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAyOC41NzU1NTI5MTMwMjMNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA0LjIw'
        'Nzk4ODM5NDU4MywNCiAgICAgICJjbGllbnRfaWQiOiA2NCwNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTkzOTY4NzQ5MiwNCiAgICAgICJsb25naXR1ZGUi'
        'OiAxMzkuMDA3OTY2NzA1NjczLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogNi44ODkyMDIzZS0wNSwNCiAgICAgICJyc3VfaWQiOiA0LA0KICAgICAgInNw'
        'ZWVkX21fcGVyX3MiOiAxOS44MDUwMDYxODUxNCwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNDIuMTAxNzA4MTQyNTA5DQogICAgfSwNCiAgICB7DQogICAg'
        'ICAiYmVhcmluZ19yYWRpYW5zIjogMy40NDc1NjQyNjI0MjgsDQogICAgICAiY2xpZW50X2lkIjogNjUsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5NDY3'
        'Njg1NDIsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMTgzMTQ4ODE0MSwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTc2NzE5NjUsDQogICAg'
        'ICAicnN1X2lkIjogMSwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTQuMTM3MTgwMDkwNjc0LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAxMC43NDY3MTA1'
        'NTI5NzINCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA0LjA1NTEyODQzOTQwNCwNCiAgICAgICJjbGllbnRfaWQiOiA2NiwNCiAg'
        'ICAgICJsYXRpdHVkZSI6IDM0Ljk5OTkyNTcxMDA2MSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAzOTQyNjY4NjIxLA0KICAgICAgInJhZGl1c19kZWdy'
        'ZWVzIjogOS4zODM5NjYxZS0wNSwNCiAgICAgICJyc3VfaWQiOiAyLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAyMS42ODQ2MDkyNzQ1ODUsDQogICAgICAi'
        'dGhldGFfZGVncmVlcyI6IDMyLjU3NjIyMzI1NDY0Mw0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDAuOTczMzE3NDE0Mjg2LA0K'
        'ICAgICAgImNsaWVudF9pZCI6IDY3LA0KICAgICAgImxhdGl0dWRlIjogMzUuMDAwMTU4MjExNTk2LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDQxMDc2'
        'NTM4MzIsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDE5MTM2NDE5OSwNCiAgICAgICJyc3VfaWQiOiAyLA0KICAgICAgInNwZWVkX21fcGVyX3Mi'
        'OiAyMS4yMzk2MjM3MDEwNTcsDQogICAgICAidGhldGFfZGVncmVlcyI6IDY2LjM1ODU2NDQ2OTQ5Ng0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdf'
        'cmFkaWFucyI6IDIuMjM4ODE0MTE3NTMxLA0KICAgICAgImNsaWVudF9pZCI6IDY4LA0KICAgICAgImxhdGl0dWRlIjogMzUuMDAwMTQ2NTAzNzQ4LA0KICAg'
        'ICAgImxvbmdpdHVkZSI6IDEzOC45OTk4ODQ0MDM3MywNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTg2NjE2ODQyLA0KICAgICAgInJzdV9pZCI6'
        'IDAsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDguMDE2OTcyMTY5MTY1LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2Mi45MTUwNDc3MjUwMTYNCiAgICB9'
        'LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAwLjgyOTc3MzA4MTk0MiwNCiAgICAgICJjbGllbnRfaWQiOiA2OSwNCiAgICAgICJsYXRpdHVk'
        'ZSI6IDM1LjAwMDIxNDcyMTc0MywNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAwMTk2NDYzNDQ4LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAy'
        'OTEwMzgzMzYsDQogICAgICAicnN1X2lkIjogMCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTcuMzI5NzE1Mzg1MDI0LA0KICAgICAgInRoZXRhX2RlZ3Jl'
        'ZXMiOiA0OS4xMzM5MzgyMjc1NDMNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjEwNTk0MTIyOTc4NCwNCiAgICAgICJjbGll'
        'bnRfaWQiOiA3MCwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDAwMjIwNjYxNywNCiAgICAgICJsb25naXR1ZGUiOiAxMzguOTk5OTM4MTMyMDA0LA0KICAg'
        'ICAgInJhZGl1c19kZWdyZWVzIjogNi4xOTA3MzM1ZS0wNSwNCiAgICAgICJyc3VfaWQiOiAwLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxOS44ODMzMDM3'
        'MDQ3NDEsDQogICAgICAidGhldGFfZGVncmVlcyI6IDEwLjEyNTAyMDk2NTk5OA0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDUu'
        'ODY2MTU3NTg4MDgyLA0KICAgICAgImNsaWVudF9pZCI6IDcxLA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5OTQ0MjY4ODY0LA0KICAgICAgImxvbmdpdHVk'
        'ZSI6IDEzOS4wMDYxMjU4MDA0NDYsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDEzNzU5MjU1NywNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAg'
        'InNwZWVkX21fcGVyX3MiOiAxOC4wOTQwNDc5MjMwNDEsDQogICAgICAidGhldGFfZGVncmVlcyI6IDI5LjEwNjU1NTAxNDA1OQ0KICAgIH0sDQogICAgew0K'
        'ICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDUuNzE0ODAxNDEyNDgyLA0KICAgICAgImNsaWVudF9pZCI6IDcyLA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5'
        'OTM2MTQyNjUxLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDAwOTk5ODE2MjYsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDExODYzNDI1NSwN'
        'CiAgICAgICJyc3VfaWQiOiAwLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxOS44MzIxMzQ5MTMzNywNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNC4zMTQy'
        'NjUwNDE1NjcNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA0LjUyNTY1MzAxMTAzMSwNCiAgICAgICJjbGllbnRfaWQiOiA3MywN'
        'CiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTczMDg2Nzc5NiwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAzOTQ5MTUwOTE3LA0KICAgICAgInJhZGl1c19k'
        'ZWdyZWVzIjogMC4wMDAyNzM4OTM3MjUsDQogICAgICAicnN1X2lkIjogMiwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogOC42NDQyNTE1NDkyODEsDQogICAg'
        'ICAidGhldGFfZGVncmVlcyI6IDU4LjcyNDIwMzU1NTM3NA0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDQuMTE4MzU5MDg3Njk5'
        'LA0KICAgICAgImNsaWVudF9pZCI6IDc0LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5NzY5NTUyNjYyLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDE4'
        'NDQzNTQwMjksDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDI3ODA4NTY3NywNCiAgICAgICJyc3VfaWQiOiAxLA0KICAgICAgInNwZWVkX21fcGVy'
        'X3MiOiAxOS4zNzI4MjUxMzg5ODIsDQogICAgICAidGhldGFfZGVncmVlcyI6IDY2Ljk3ODc3ODQyMDI2Nw0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJp'
        'bmdfcmFkaWFucyI6IDQuODg0OTE0NDEwMzYsDQogICAgICAiY2xpZW50X2lkIjogNzUsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk4ODA5MDk0NiwNCiAg'
        'ICAgICJsb25naXR1ZGUiOiAxMzkuMDA4MDIwNzUyNDU2LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxMjA4ODUxNTcsDQogICAgICAicnN1X2lk'
        'IjogNCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMjQuNzQwMTMxNDg2MTA2LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA2MC4yNTA2MjIzNTc5Ng0KICAg'
        'IH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDIuNjQzOTQyNDM3NjkxLA0KICAgICAgImNsaWVudF9pZCI6IDc2LA0KICAgICAgImxhdGl0'
        'dWRlIjogMzUuMDAwMDkyNzQyOTU1LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDU4MjkyODI5MzUsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAw'
        'MDE5NDI4MjE5NywNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiA5LjIzMjk2NDQ5ODY1NywNCiAgICAgICJ0aGV0YV9kZWdy'
        'ZWVzIjogMjkuMzgxMzEwOTYxNjE3DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNS44NjU1NTEwMTY5NDksDQogICAgICAiY2xp'
        'ZW50X2lkIjogNzcsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5NTA4NTA0NTksDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNjExMDc2MjUxNSwNCiAg'
        'ICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTIxMTc3NjA2LA0KICAgICAgInJzdV9pZCI6IDMsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDIzLjA5NTky'
        'NTQ4NTk3LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA0OC4zODg4ODA3MDcxMTYNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAy'
        'LjA5MzQ5MDA2MTE2NCwNCiAgICAgICJjbGllbnRfaWQiOiA3OCwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDA2NzIxOTQ1LA0KICAgICAgImxvbmdpdHVk'
        'ZSI6IDEzOS4wMDE5NjEyNzE5MDUsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiA3Ljc1Nzc4MzFlLTA1LA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAi'
        'c3BlZWRfbV9wZXJfcyI6IDI0LjQzMjM4NDc1NzgyMywNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNDguNzYwMjQ2NDkzNzM4DQogICAgfSwNCiAgICB7DQog'
        'ICAgICAiYmVhcmluZ19yYWRpYW5zIjogNi4xMjc3OTk1NzE0MzMsDQogICAgICAiY2xpZW50X2lkIjogNzksDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5'
        'NjEyMDkyNDEsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwODI0NzYyOTI3NywNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjUwNjQ5MTIxLA0K'
        'ICAgICAgInJzdV9pZCI6IDQsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDIxLjYzOTg0MjM2NjEwNCwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNjguNzc2'
        'MTU1Nzk2NTA3DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNi4wMDE1NDg0ODQ2NjYsDQogICAgICAiY2xpZW50X2lkIjogODAs'
        'DQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5NTE3NDYyMzEsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMjE2Njc3OTE1OSwNCiAgICAgICJyYWRpdXNf'
        'ZGVncmVlcyI6IDAuMDAwMTczNjE5NDUyLA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDE0LjAyNDg4MzQzOTA5NywNCiAg'
        'ICAgICJ0aGV0YV9kZWdyZWVzIjogMzYuNDEyNTQ2ODAzNDk1DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMC44OTM1ODE1MzIw'
        'NSwNCiAgICAgICJjbGllbnRfaWQiOiA4MSwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDE2OTUwNzMxOCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA4'
        'MTM2Mjk0OTMxLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyMTc1MDY0MTEsDQogICAgICAicnN1X2lkIjogNCwNCiAgICAgICJzcGVlZF9tX3Bl'
        'cl9zIjogOC40NjA1MzY3MzY5MjcsDQogICAgICAidGhldGFfZGVncmVlcyI6IDIuNDg5NjU2ODI3NzkyDQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmlu'
        'Z19yYWRpYW5zIjogMy42NTM1MjA2NDg4OTIsDQogICAgICAiY2xpZW50X2lkIjogODIsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5NzA0MTgxNDEsDQog'
        'ICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMzk0NzM1MzE4NywNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDYuMDM4ODUxOWUtMDUsDQogICAgICAicnN1X2lk'
        'IjogMiwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTYuMzY5MjYwNTE4MTMyLA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA3Mi4xMDkwMTMwNDAzOTUNCiAg'
        'ICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA1LjIxMzAwMzg3NDUxMiwNCiAgICAgICJjbGllbnRfaWQiOiA4MywNCiAgICAgICJsYXRp'
        'dHVkZSI6IDM0Ljk5OTg1MDMwNjE0NiwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA4MDgxODk3NjgyLA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4w'
        'MDAxNzA2MzI1ODksDQogICAgICAicnN1X2lkIjogNCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTIuNjg0MzExOTUxNjA0LA0KICAgICAgInRoZXRhX2Rl'
        'Z3JlZXMiOiA0Ni4zMjQ0NjgwMzExMTQNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAxLjkxODc3MTM1MjQzNiwNCiAgICAgICJj'
        'bGllbnRfaWQiOiA4NCwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDEyMzgwNTU4NywNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAzOTU1MDkxMzMyLA0K'
        'ICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxMzE2OTg5NDQsDQogICAgICAicnN1X2lkIjogMiwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTEuMjIx'
        'NDg4NDY5NDk4LA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiAyOS41NTAxODAzMTg4MzMNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMi'
        'OiAxLjg2NzYxNTQwNjU3OCwNCiAgICAgICJjbGllbnRfaWQiOiA4NSwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDA4Nzc0ODExNCwNCiAgICAgICJsb25n'
        'aXR1ZGUiOiAxMzkuMDAxOTczMTYxODU2LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogOS4xNzYwNjUzZS0wNSwNCiAgICAgICJyc3VfaWQiOiAxLA0KICAg'
        'ICAgInNwZWVkX21fcGVyX3MiOiA1LjYzNjk0NjQzMzk1OSwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogMjEuNzAxOTU3NDQ0MDQ3DQogICAgfSwNCiAgICB7'
        'DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNC41MTQwODQyMzU1MTUsDQogICAgICAiY2xpZW50X2lkIjogODYsDQogICAgICAibGF0aXR1ZGUiOiAzNC45'
        'OTk3NjExMjEzMzYsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMzk1MTk5ODM1NCwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjQzNjUzOCwN'
        'CiAgICAgICJyc3VfaWQiOiAyLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxNy45MzU0MjQzMjk3OTgsDQogICAgICAidGhldGFfZGVncmVlcyI6IDQ5LjIw'
        'NjkzMjA1NDI2DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogMS45ODc4Mzk1ODkzMjgsDQogICAgICAiY2xpZW50X2lkIjogODcs'
        'DQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAxODkxMzcxMTYsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMzkxNjIwNjQyOCwNCiAgICAgICJyYWRpdXNf'
        'ZGVncmVlcyI6IDAuMDAwMjA2ODY3NjE4LA0KICAgICAgInJzdV9pZCI6IDIsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDIyLjIyNjI0NzAxNzIzLA0KICAg'
        'ICAgInRoZXRhX2RlZ3JlZXMiOiAyMS45MTIzNTQyNDI5NjINCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiAzLjE2Mzc5NjQxNjQw'
        'MiwNCiAgICAgICJjbGllbnRfaWQiOiA4OCwNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTk5NTA1MjQ5NSwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA3'
        'Nzc3MjEzODIsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDIyMjg0MTEwOSwNCiAgICAgICJyc3VfaWQiOiA0LA0KICAgICAgInNwZWVkX21fcGVy'
        'X3MiOiAxMS4yNjEzMjY0MzU0NSwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNi43Mzk5MTMwNzYwMjUNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5n'
        'X3JhZGlhbnMiOiAyLjA4MzUzMjkzMzIzOCwNCiAgICAgICJjbGllbnRfaWQiOiA4OSwNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAwMDI0Mjc4OTk1MiwNCiAg'
        'ICAgICJsb25naXR1ZGUiOiAxMzguOTk5ODYzMzE5Njc5LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyNzg2MTg4NjMsDQogICAgICAicnN1X2lk'
        'IjogMCwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogMTkuODk5NzQwODUwOTMyLA0KICAgICAgInRoZXRhX2RlZ3JlZXMiOiA1LjI5NzQzMDI1MjQ0Ng0KICAg'
        'IH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDIuMDIxMTU3ODYwNjIsDQogICAgICAiY2xpZW50X2lkIjogOTAsDQogICAgICAibGF0aXR1'
        'ZGUiOiAzNS4wMDAxMTI3NjQwNjUsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwMTk0NTQ3ODQ1NywNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAw'
        'MTI1MjUzMDc2LA0KICAgICAgInJzdV9pZCI6IDEsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDcuNDkwMzMzODg2NjM1LA0KICAgICAgInRoZXRhX2RlZ3Jl'
        'ZXMiOiAyNy43NzE3MzYwMjI0MTcNCiAgICB9LA0KICAgIHsNCiAgICAgICJiZWFyaW5nX3JhZGlhbnMiOiA0LjM1NzgwMzYwNDU4NiwNCiAgICAgICJjbGll'
        'bnRfaWQiOiA5MSwNCiAgICAgICJsYXRpdHVkZSI6IDM0Ljk5OTczMzk0OTM5NywNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAzOTAxNDk5MTI3LA0KICAg'
        'ICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAyODM2OTkzOTMsDQogICAgICAicnN1X2lkIjogMiwNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogOS4zMDQzMjc1'
        'NTk0NTUsDQogICAgICAidGhldGFfZGVncmVlcyI6IDcwLjM5MjcwMDM5NDYzOQ0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDAu'
        'OTUxOTYzMDgxMDI4LA0KICAgICAgImNsaWVudF9pZCI6IDkyLA0KICAgICAgImxhdGl0dWRlIjogMzUuMDAwMTEzNjgwNTg4LA0KICAgICAgImxvbmdpdHVk'
        'ZSI6IDEzOS4wMDgwODA5NTc1MjQsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAwMDEzOTU2MTQ0NCwNCiAgICAgICJyc3VfaWQiOiA0LA0KICAgICAg'
        'InNwZWVkX21fcGVyX3MiOiAxNS45NDE1NTMyNTk3NzYsDQogICAgICAidGhldGFfZGVncmVlcyI6IDguNDIxMjU0NTE1MjE4DQogICAgfSwNCiAgICB7DQog'
        'ICAgICAiYmVhcmluZ19yYWRpYW5zIjogMS43MDk0MTU2MDA0MzcsDQogICAgICAiY2xpZW50X2lkIjogOTMsDQogICAgICAibGF0aXR1ZGUiOiAzNS4wMDAx'
        'OTA0ODI2ODUsDQogICAgICAibG9uZ2l0dWRlIjogMTM4Ljk5OTk3MzQyNDk5NSwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMTkyMzI3NTQ0LA0K'
        'ICAgICAgInJzdV9pZCI6IDAsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDEwLjUyNjU2MjYyNTI4NiwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNjYuNjEz'
        'NzQ2NDc0ODY2DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNC44OTE1NjI0NDE5MjQsDQogICAgICAiY2xpZW50X2lkIjogOTQs'
        'DQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk3Mjk5Njk0NzQsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwNjA0ODkwNjc4MSwNCiAgICAgICJyYWRpdXNf'
        'ZGVncmVlcyI6IDAuMDAwMjc0NDIzNjg0LA0KICAgICAgInJzdV9pZCI6IDMsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDI0LjAxMjkyNzczODk3MywNCiAg'
        'ICAgICJ0aGV0YV9kZWdyZWVzIjogNzcuMDIyNzQzNjQzNDc5DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjogNi4wMDEwNDQ0Nzc5'
        'MTcsDQogICAgICAiY2xpZW50X2lkIjogOTUsDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5NTk1NDgxOCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDAw'
        'MTM5NTQ5ODU1LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxNDUyOTQ1NjksDQogICAgICAicnN1X2lkIjogMCwNCiAgICAgICJzcGVlZF9tX3Bl'
        'cl9zIjogOC42OTA0NjYyNjQxNDksDQogICAgICAidGhldGFfZGVncmVlcyI6IDMzLjEyNjQyNjc4MjQ0MQ0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJp'
        'bmdfcmFkaWFucyI6IDUuMzM2NDQ5ODcyMzMxLA0KICAgICAgImNsaWVudF9pZCI6IDk2LA0KICAgICAgImxhdGl0dWRlIjogMzQuOTk5ODc0MDQzNiwNCiAg'
        'ICAgICJsb25naXR1ZGUiOiAxMzkuMDA2MDkwNjk1ODQ1LA0KICAgICAgInJhZGl1c19kZWdyZWVzIjogMC4wMDAxNTUyMTE5NTUsDQogICAgICAicnN1X2lk'
        'IjogMywNCiAgICAgICJzcGVlZF9tX3Blcl9zIjogOC44NDQ4MjI0ODA0MzQsDQogICAgICAidGhldGFfZGVncmVlcyI6IDcwLjIyMjc1NzE3ODY4Mw0KICAg'
        'IH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDAuMTE0MDY2MTU1MjI0LA0KICAgICAgImNsaWVudF9pZCI6IDk3LA0KICAgICAgImxhdGl0'
        'dWRlIjogMzUuMDAwMDE2NDUyNjE5LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDYxNDM2MTE0MTQsDQogICAgICAicmFkaXVzX2RlZ3JlZXMiOiAwLjAw'
        'MDE0NDU1MDc3NiwNCiAgICAgICJyc3VfaWQiOiAzLA0KICAgICAgInNwZWVkX21fcGVyX3MiOiAxNy41MjE4NDAyNTkwNzEsDQogICAgICAidGhldGFfZGVn'
        'cmVlcyI6IDY2LjY5NDY3NzA2ODIyOA0KICAgIH0sDQogICAgew0KICAgICAgImJlYXJpbmdfcmFkaWFucyI6IDAuNDk0NjgyMzc5NDkzLA0KICAgICAgImNs'
        'aWVudF9pZCI6IDk4LA0KICAgICAgImxhdGl0dWRlIjogMzUuMDAwMDMwODcyMjE3LA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDYwNTcyMzI0NzksDQog'
        'ICAgICAicmFkaXVzX2RlZ3JlZXMiOiA2LjUwMjgwNzRlLTA1LA0KICAgICAgInJzdV9pZCI6IDMsDQogICAgICAic3BlZWRfbV9wZXJfcyI6IDE5LjUzNzQz'
        'NTg5NTI2NiwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogNTYuNjQ4NzIyNTY5OTY3DQogICAgfSwNCiAgICB7DQogICAgICAiYmVhcmluZ19yYWRpYW5zIjog'
        'Ni4xODkwMTcyODg2ODYsDQogICAgICAiY2xpZW50X2lkIjogOTksDQogICAgICAibGF0aXR1ZGUiOiAzNC45OTk5NzI4ODQ3MzYsDQogICAgICAibG9uZ2l0'
        'dWRlIjogMTM5LjAwMjI4NzA5Mzk0MiwNCiAgICAgICJyYWRpdXNfZGVncmVlcyI6IDAuMDAwMjg4MzcxNTgyLA0KICAgICAgInJzdV9pZCI6IDEsDQogICAg'
        'ICAic3BlZWRfbV9wZXJfcyI6IDIzLjU1MDAwMDIwMDgzMiwNCiAgICAgICJ0aGV0YV9kZWdyZWVzIjogMzQuMzA5MzQ5ODg3NTQ0DQogICAgfQ0KICBdLA0K'
        'ICAiY2xvdWRfcG93ZXIiOiAxLjAsDQogICJjb25maWd1cmVkX3JzdXMiOiA1LA0KICAibmV0d29ya19jYXBhY2l0eSI6IDEwMCwNCiAgInByb3ZlbmFuY2Ui'
        'OiAiU3ludGhldGljIGFjcXVpc2l0aW9uIHNuYXBzaG90cywgaW5kZXBlbmRlbnQgb2YgSURTIGZlYXR1cmVzL2xhYmVscy9yZXN1bHRzLiIsDQogICJyb3Vu'
        'ZF9wb2xpY3kiOiAiU3RhdGljIGFjcm9zcyByb3VuZHM7IHNhbWUgbWFuaWZlc3QgYWNyb3NzIGRhdGFzZXRzL2JhY2tib25lcy9zcGxpdHMgZm9yIHRoaXMg'
        'Sy4iLA0KICAicm91bmRpbmciOiAiMTIgZGVjaW1hbCBwbGFjZXMgZm9yIHJlYWxpemVkIGNvb3JkaW5hdGVzLCBzcGVlZCwgdGhldGEsIHJhZGl1cywgYmVh'
        'cmluZy4iLA0KICAicnN1cyI6IFsNCiAgICB7DQogICAgICAibGF0aXR1ZGUiOiAzNS4wLA0KICAgICAgImxvbmdpdHVkZSI6IDEzOS4wLA0KICAgICAgInBv'
        'd2VyIjogMC4xLA0KICAgICAgInJzdV9pZCI6IDANCiAgICB9LA0KICAgIHsNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAsDQogICAgICAibG9uZ2l0dWRlIjog'
        'MTM5LjAwMiwNCiAgICAgICJwb3dlciI6IDAuMiwNCiAgICAgICJyc3VfaWQiOiAxDQogICAgfSwNCiAgICB7DQogICAgICAibGF0aXR1ZGUiOiAzNS4wLA0K'
        'ICAgICAgImxvbmdpdHVkZSI6IDEzOS4wMDQsDQogICAgICAicG93ZXIiOiAwLjMsDQogICAgICAicnN1X2lkIjogMg0KICAgIH0sDQogICAgew0KICAgICAg'
        'ImxhdGl0dWRlIjogMzUuMCwNCiAgICAgICJsb25naXR1ZGUiOiAxMzkuMDA2LA0KICAgICAgInBvd2VyIjogMC40LA0KICAgICAgInJzdV9pZCI6IDMNCiAg'
        'ICB9LA0KICAgIHsNCiAgICAgICJsYXRpdHVkZSI6IDM1LjAsDQogICAgICAibG9uZ2l0dWRlIjogMTM5LjAwOCwNCiAgICAgICJwb3dlciI6IDAuNSwNCiAg'
        'ICAgICJyc3VfaWQiOiA0DQogICAgfQ0KICBdLA0KICAic2NoZW1hIjogInRmbF9jbm5fY29udGV4dF92MSIsDQogICJzZWVkIjogNDI0Mg0KfQ0K'
    )},
}

METHOD_SPEC = json.loads('{"method": "TFL", "claim": "Paper-based reconstruction with documented cloud, context, optimizer and buffer rules", "plan_revision": 1, "paper": {"doi": "10.1109/TVT.2021.3077893", "local_file": "Paper/Cac_Pp_lienquan/Two-Layer_Federated_Learning_With_Heterogeneous_Model_Aggregation_for_6G_Supported_Internet_of_Vehicles.pdf"}, "decisions": {"D01_cloud": {"Eq9_update": "aggregate - current_global_parameters", "category": "missing_rule_completion", "extra_server_lr": null, "implementation": "Load aggregate directly; difference is an update diagnostic, not an extra float32 subtract/add", "rule": "global_next = sum(xi_j * rsu_parameters_j) / number_of_nonempty_uploading_rsus"}, "D02_Eq7": {"category": "notation_interpretation", "rule": "delta_ij = distance(v_i, r_j) / sum_u_in_uploading_group_j(distance(v_u, r_j)) + (theta_i/90)*ln(speed_i)"}, "D03_context": {"angle_range": [0, 90], "angle_reference": "Direct synthetic acquisition-direction attribute; not derived from bearing", "angle_unit": "degrees", "base": "natural logarithm", "category": "simulation_input", "manifests": {"10": {"file": "TFL_CNN_context_k10.json", "sha256": "291ba08c2ffcdfb091815a673003ed4e8c67ba8560d66b905d2b051ee018b2bf"}, "100": {"file": "TFL_CNN_context_k100.json", "sha256": "1f62bfc7e8b7fc6fb1b570cd4e5714928c28241b6957ed1a11c8c15c1a5c840c"}}, "radius_degrees": [5e-05, 0.0003], "seed": 4242, "speed_range": [5, 25], "speed_unit": "m/s", "static_acquisition_snapshots": true}, "D04_topology": {"assignment": "Sort canonical integer IDs by full SHA256 of tfl_cnn/context_v1|seed=4242|assignment|K=<K>|client=<id>; split into 5 equal consecutive groups", "category": "simulation_input", "clients_per_rsu": {"10": 2, "100": 20}, "configured_rsus": 5}, "D05_local_optimizer": {"batch_size": 512, "category": "unspecified_local_update", "gradient_clipping": null, "local_epochs": 1, "lr": 0.005, "lr_location": "Published rate assigned to local SGD; location not explicit in paper", "momentum": 0.0, "name": "SGD", "optimizer_state": "Fresh each client/round; no transfer or persistence", "scheduler": null, "weight_decay": 0.0}, "D06_buffers": {"category": "canonical_backbone_state_extension", "integer_buffers": "Canonical float32 accumulation then cast back to reference integer dtype at EACH tier, matching load_state_dict behavior", "nonparameter_buffers": "Canonical positive training-window-count weighting at both tiers", "paper_omega": "Every trainable parameter including BN gamma/beta", "parameter_sign_changes": "Retain printed signs; no abs/clamp/normalization"}, "D07_stopping": {"category": "benchmark_adaptation", "early_stopping": false, "rounds": {"ciciov": 10, "trustiov": 30}, "source_experiment_max_iterations": 1000}, "D08_security": {"category": "scope_limit", "cryptographic_protocol": null, "execution": "Single-process numerical FL simulator", "real_6G_network": false}, "D09_participation": {"J_j": "Number of eligible uploading clients supervised by RSU j", "M_active": "Number of RSUs with at least one eligible update", "category": "missing_edge_case_rule", "eligibility": "Client can provide at least one valid batch under unchanged canonical batch-tail/singleton policy; default all backbones require at least 2 training windows", "n": "Configured network capacity K, including ineligible clients", "nonfinite_update": "Fail configuration; never relabel as inactive", "zero_participation": "Fail configuration"}, "D10_loss": {"category": "notation_interpretation", "rule": "Ordinary unweighted multiclass softmax cross-entropy from logits; no auxiliary or regularization loss"}, "D11_backbones_and_pipeline": {"backbones": ["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT"], "batch_tail": "Preserve inspected canonical drop_last=(num_windows>batch_size), skip batches of size<=1; report participation explicitly", "category": "user_benchmark_adaptation", "intra_run_architecture": "Same model structure and shared initialization for all clients", "latent_dim": 128}, "D12_evaluation": {"category": "native_method_evaluation", "export_round": "Final T only", "rule": "Evaluate one shared global model on canonical test set once after each cloud update; no averaging across personalized clients"}}, "printed_rules": {"Eq4": "rsu_parameters = sum(delta_i * client_parameters_i) / J", "Eq5": "Euclidean latitude/longitude distance", "Eq6": "(theta/90)*log(speed)", "Eq8": "xi_j=(J/n)*log(P_j/P_cloud)"}, "selected_power_inputs": {"P_cloud": 1.0, "P_rsu": [0.1, 0.2, 0.3, 0.4, 0.5]}, "context_hash_policy": "SHA256 over exact archived bytes including line endings and final newline; not a semantic JSON hash", "context_input_policy": "Embed the exact archived JSON bytes as base64 payloads inside the future standalone script; decode, verify SHA256, parse and copy with write_bytes; no reserialization or extra Kaggle input mount required"}')
SELECTED_CONFIGURATION_SHA256 = 'c598f4e62c438a0e1dfebf24490be46105aa4d37dc515b40a9b1277e076b1528'


# =============================================================================
# TFL METHOD: PRINTED RULES AND SELECTED RECONSTRUCTION COMPLETIONS
# =============================================================================
# Paper: Zhou et al., IEEE TVT 2021, Sections III-IV, Eqs. (4)-(9).
# D01-D12 are selected in TFL_CNN_implementation_plan.md. The paper omits the
# cloud combination rule. Its /M completion and positive buffer policy below
# are documented reconstruction choices, not recovered author specifications.


def load_context(num_clients: int) -> tuple[dict, bytes, str]:
    """Decode authoritative archived bytes; never resample from test outcomes."""
    entry = EMBEDDED_CONTEXTS.get(num_clients)
    if entry is None:
        raise ValueError("Context is defined only for K=10 and K=100")
    raw = base64.b64decode(entry["base64"], validate=True)
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != entry["sha256"]:
        raise ValueError("Embedded context checksum mismatch")
    context = json.loads(raw)
    validate_context(context, num_clients)
    return context, raw, checksum


def validate_context(context: dict, num_clients: int) -> None:
    """Validate equation domains without changing any valid signed weights."""
    if context.get("network_capacity") != num_clients:
        raise ValueError("Context network capacity must match the configured fleet")
    if context.get("configured_rsus") != 5 or len(context.get("rsus", [])) != 5:
        raise ValueError("The selected reconstruction requires five RSUs")
    rsus = {r["rsu_id"]: r for r in context["rsus"]}
    if set(rsus) != set(range(5)):
        raise ValueError("RSU IDs must be exactly 0..4")
    cloud_power = float(context["cloud_power"])
    if not math.isfinite(cloud_power) or cloud_power <= 0:
        raise ValueError("Cloud power must be finite and positive")
    clients = context.get("clients", [])
    ids = [c["client_id"] for c in clients]
    if len(ids) != num_clients or set(ids) != set(range(num_clients)):
        raise ValueError("Context must contain each canonical client ID exactly once")
    counts = {j: 0 for j in rsus}
    for r in rsus.values():
        for field in ("latitude", "longitude", "power"):
            if not math.isfinite(float(r[field])):
                raise ValueError(f"Nonfinite RSU context: {field}")
        if float(r["power"]) <= 0:
            raise ValueError("RSU power must be positive")
        if not (-90 <= float(r["latitude"]) <= 90 and -180 <= float(r["longitude"]) <= 180):
            raise ValueError("RSU coordinates are outside latitude/longitude bounds")
    for c in clients:
        if c["rsu_id"] not in rsus:
            raise ValueError("Client assigned to an unknown RSU")
        counts[c["rsu_id"]] += 1
        for field in ("latitude", "longitude", "speed_m_per_s", "theta_degrees"):
            if not math.isfinite(float(c[field])):
                raise ValueError(f"Nonfinite vehicle context: {field}")
        if float(c["speed_m_per_s"]) <= 0:
            raise ValueError("Velocity must be positive for the printed logarithm")
        if not 0 <= float(c["theta_degrees"]) <= 90:
            raise ValueError("Direction angle must lie in [0,90] degrees")
        if not (-90 <= float(c["latitude"]) <= 90 and -180 <= float(c["longitude"]) <= 180):
            raise ValueError("Vehicle coordinates are outside latitude/longitude bounds")
    if any(n != num_clients // 5 for n in counts.values()):
        raise ValueError("Frozen configured RSU groups must remain balanced")


def compute_coefficients(context: dict, client_sample_counts: dict[int, int]) -> dict:
    """Eqs. (5)-(8), with D02 fixed-RSU indexing and D09 participation."""
    capacity = int(context["network_capacity"])
    validate_context(context, capacity)
    if set(client_sample_counts) != set(range(capacity)):
        raise ValueError("Window counts must cover exactly the configured client IDs")
    if any(not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 0
           for n in client_sample_counts.values()):
        raise ValueError("Client window counts must be nonnegative integers")
    # Retain canonical singleton eligibility for every selected backbone.
    eligible = {cid for cid, n in client_sample_counts.items() if n >= 2}
    clients = {c["client_id"]: c for c in context["clients"]}
    cloud_power = float(context["cloud_power"])
    result = {"network_capacity": capacity, "configured_rsus": 5,
              "eligible_client_ids": sorted(eligible), "active_rsu_ids": [],
              "ineligible_client_ids": sorted(set(clients) - eligible),
              "clients": {}, "rsus": {}}
    for rsu in sorted(context["rsus"], key=lambda r: r["rsu_id"]):
        rid = rsu["rsu_id"]
        group = sorted(cid for cid in eligible if clients[cid]["rsu_id"] == rid)
        if not group:
            continue
        distances = {
            cid: math.sqrt((float(clients[cid]["latitude"]) - float(rsu["latitude"])) ** 2
                           + (float(clients[cid]["longitude"]) - float(rsu["longitude"])) ** 2)
            for cid in group
        }
        distance_sum = sum(distances.values())
        if not math.isfinite(distance_sum) or distance_sum <= 0:
            raise ValueError(f"Undefined Eq. (7) distance denominator: RSU={rid}")
        num_uploads = len(group)
        xi = (num_uploads / capacity) * math.log(float(rsu["power"]) / cloud_power)
        if not math.isfinite(xi):
            raise ValueError(f"Nonfinite Eq. (8) coefficient: RSU={rid}")
        result["active_rsu_ids"].append(rid)
        result["rsus"][rid] = {
            "client_ids": group, "J": num_uploads, "xi": xi,
            "distance_sum": distance_sum,
            "training_windows": sum(int(client_sample_counts[cid]) for cid in group),
        }
        for cid in group:
            c = clients[cid]
            drive = float(c["theta_degrees"]) / 90 * math.log(float(c["speed_m_per_s"]))
            delta = distances[cid] / distance_sum + drive
            if not math.isfinite(delta):
                raise ValueError(f"Nonfinite Eq. (7) coefficient: client={cid}")
            result["clients"][cid] = {
                "rsu_id": rid, "distance": distances[cid], "drive": drive,
                "delta": delta, "edge_weight": delta / num_uploads,
                "num_samples": int(client_sample_counts[cid]),
            }
    if not result["active_rsu_ids"]:
        raise ValueError("No client can provide a valid training batch; no RSU can upload")
    result["M_active"] = len(result["active_rsu_ids"])
    result["parameter_coefficient_sum"] = sum(
        result["rsus"][c["rsu_id"]]["xi"] / result["M_active"] * c["edge_weight"]
        for c in result["clients"].values())
    return result


def state_key_groups(model: nn.Module) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """D06: paper omega is every trainable parameter; buffers are separate."""
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    if any(not p.requires_grad for p in parameters.values()):
        raise ValueError("The canonical reconstruction expects all model parameters trainable")
    if parameters.keys() & buffers.keys() or parameters.keys() | buffers.keys() != model.state_dict().keys():
        raise ValueError("Parameter/buffer keys must disjointly exhaust the model state")
    return tuple(parameters), tuple(buffers)


def validate_state(state: dict, reference: dict, where: str) -> None:
    """Reject nonfinite state; never convert numerical failure into dropout."""
    if state.keys() != reference.keys():
        raise ValueError(f"State keys differ: {where}")
    for key, ref in reference.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != ref.shape or value.dtype != ref.dtype:
            raise ValueError(f"State shape/dtype differs: {where}, key={key}")
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"Nonfinite state: {where}, key={key}")
        if key.endswith("running_var") and bool((value < 0).any()):
            raise FloatingPointError(f"Negative BatchNorm variance: {where}, key={key}")


class TFLClient:
    def __init__(self, client_id: int, dataset: Dataset, batch_size: int, device: str, lr: float = 0.005):
        self.client_id = client_id
        self.num_samples = len(dataset)
        self.device = device
        use_drop_last = (self.num_samples > batch_size)
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=use_drop_last,
            pin_memory=(device == "cuda")
        ) if self.num_samples > 1 else None
        self.lr = lr

    def train(self, model: nn.Module, criterion: nn.Module, local_epochs: int = 1) -> tuple[dict, float]:
        if self.loader is None or self.num_samples <= 1:
            raise ValueError(f"Ineligible client cannot upload: client={self.client_id}")
        model.train()
        # D05: fresh unregularized local SGD; no inherited optimizer state.
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr, momentum=0.0, weight_decay=0.0)
        total_loss, total_steps = 0.0, 0
        for _ in range(local_epochs):
            for x, y in self.loader:
                if x.size(0) <= 1:
                    continue
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(x)
                loss = criterion(logits, y)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Nonfinite local loss: client={self.client_id}")
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                total_steps += 1
        if total_steps == 0:
            raise ValueError(f"No valid local batches: client={self.client_id}")
        optimizer.zero_grad(set_to_none=True)
        updated_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return updated_state, total_loss / total_steps


class TFLAggregator:
    """Streaming CPU RSU/cloud aggregation; literal parameter rules, D06 buffers."""
    def __init__(self, reference_state: dict, parameter_keys: tuple, buffer_keys: tuple, coefficients: dict):
        self.reference = {k: v.detach().cpu().clone() for k, v in reference_state.items()}
        self.parameter_keys = tuple(parameter_keys)
        self.buffer_keys = tuple(buffer_keys)
        if set(parameter_keys) & set(buffer_keys) or set(parameter_keys) | set(buffer_keys) != set(self.reference):
            raise ValueError("Invalid parameter/buffer partition")
        validate_state(self.reference, self.reference, "broadcast")
        self.coefficients = coefficients
        self.expected = set(coefficients["eligible_client_ids"])
        self.active = tuple(coefficients["active_rsu_ids"])
        if not self.expected or not self.active or coefficients["M_active"] != len(self.active):
            raise ValueError("Invalid or empty participating set")
        self.seen = set()
        self.accumulators = {
            rid: {k: torch.zeros_like(v, dtype=torch.float32, device="cpu") for k, v in self.reference.items()}
            for rid in self.active
        }

    def add_client(self, client_id: int, state: dict, num_samples: int) -> None:
        if client_id not in self.expected or client_id in self.seen:
            raise ValueError(f"Unexpected or duplicate upload: client={client_id}")
        client = self.coefficients["clients"][client_id]
        if num_samples != client["num_samples"] or num_samples <= 1:
            raise ValueError(f"Window count differs from planned eligibility: client={client_id}")
        validate_state(state, self.reference, f"client={client_id}")
        rid = client["rsu_id"]
        rsu = self.coefficients["rsus"][rid]
        accumulator = self.accumulators[rid]
        for key in self.parameter_keys:
            accumulator[key] += state[key].detach().cpu().float() * client["edge_weight"]
        # Canonical positive n_i/sum(n) buffer aggregation. No delta/xi here.
        weight = float(num_samples) / float(rsu["training_windows"])
        for key in self.buffer_keys:
            accumulator[key] += state[key].detach().cpu().float() * weight
        self.seen.add(client_id)

    def finalize(self) -> tuple[dict, dict]:
        if self.seen != self.expected:
            raise ValueError("Cannot aggregate an incomplete participating set")
        cloud = {k: torch.zeros_like(v, dtype=torch.float32, device="cpu") for k, v in self.reference.items()}
        total_samples = sum(self.coefficients["rsus"][rid]["training_windows"] for rid in self.active)
        if total_samples <= 0:
            raise ValueError("No training windows at the cloud")
        for rid in self.active:
            rsu = self.coefficients["rsus"][rid]
            # Cast EACH RSU state first, including integer BN counters, as the
            # canonical load_state_dict does. Deferring casts changes counters.
            edge_state = {k: v.to(dtype=self.reference[k].dtype) for k, v in self.accumulators[rid].items()}
            validate_state(edge_state, self.reference, f"RSU={rid}")
            parameter_weight = rsu["xi"] / len(self.active)
            for key in self.parameter_keys:
                cloud[key] += edge_state[key].float() * parameter_weight
            buffer_weight = float(rsu["training_windows"]) / float(total_samples)
            for key in self.buffer_keys:
                cloud[key] += edge_state[key].float() * buffer_weight
        result = {k: v.to(dtype=self.reference[k].dtype).clone() for k, v in cloud.items()}
        validate_state(result, self.reference, "cloud")
        squared_update = sum(float(torch.sum((result[k].double() - self.reference[k].double()) ** 2))
                             for k in self.parameter_keys)
        if not math.isfinite(squared_update):
            raise FloatingPointError("Nonfinite cloud update diagnostic")
        diagnostics = {
            "active_clients": len(self.expected), "active_rsus": len(self.active),
            "parameter_coefficient_sum": self.coefficients["parameter_coefficient_sum"],
            "parameter_update_l2": math.sqrt(squared_update),
            "training_windows_for_buffers": total_samples,
        }
        # D01: load this aggregate directly; subtract/add is diagnostic only.
        return result, diagnostics


class TFLServer:
    def __init__(self, global_model: nn.Module, test_dataset: Dataset, class_names: list[str], batch_size: int, device: str):
        self.global_model = global_model
        self.class_names = class_names
        self.device = device
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size * 2,
            shuffle=False,
            drop_last=False,
            pin_memory=(device == "cuda")
        )

    @torch.no_grad()
    def evaluate(self, criterion: nn.Module) -> dict:
        self.global_model.eval()
        self.global_model.to(self.device)
        total_loss, total_steps = 0.0, 0
        all_preds, all_targets = [], []
        for x, y in self.test_loader:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            logits, _ = self.global_model(x)
            loss = criterion(logits, y)
            if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite shared-global-model evaluation")
            total_loss += loss.item()
            total_steps += 1
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
        avg_loss = total_loss / max(1, total_steps)
        targets = torch.tensor(np.array(all_targets), dtype=torch.long)
        predictions = torch.tensor(np.array(all_preds), dtype=torch.long)
        num_classes = len(self.class_names)
        cm = torch.bincount(targets * num_classes + predictions, minlength=num_classes ** 2).reshape(num_classes, num_classes)
        metrics = metrics_from_confusion_matrix(cm, self.class_names)
        metrics["loss"] = float(avg_loss)
        self.global_model.cpu()
        return metrics


def build_model(model_name: str, window_size: int, n_features: int, n_classes: int) -> nn.Module:
    if model_name == "StandardMLP":
        return StandardMLP(in_features=window_size * n_features, n_classes=n_classes)
    if model_name == "Standard1DCNN":
        return Standard1DCNN(window_size=window_size, n_features=n_features, n_classes=n_classes)
    if model_name == "StandardGRU":
        return StandardGRU(n_features=n_features, n_classes=n_classes)
    if model_name == "LightweightBERT":
        return LightweightBERT(window_size=window_size, n_features=n_features, n_classes=n_classes)
    if model_name == "EXLSTM":
        return EXLSTM(window_size=window_size, n_features=n_features, n_classes=n_classes)
    if model_name == "DAGSNet":
        return DAGSNet(window_size=window_size, n_features=n_features, n_classes=n_classes)
    raise ValueError(f"Unknown canonical backbone: {model_name}")


def run_tfl_cnn_simulation(mode, model_name, train_df, test_dataset, partition_dir,
                           feature_cols, class_col, class_names, le, window_size,
                           train_stride, rounds, local_epochs, batch_size, lr, device,
                           seed, num_clients, dataset_name="ciciov", out_dir=None, test_stride=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if batch_size < 2 or local_epochs < 1 or rounds < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Require batch_size>=2, positive local_epochs/rounds/lr")
    if len(test_dataset) == 0:
        raise ValueError("The canonical test window set is empty")

    print("\n" + "=" * 80, flush=True)
    print(f"  RUNNING TFL: {model_name.upper()} | {dataset_name.upper()} | {mode.upper()}", flush=True)
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}", flush=True)
    print("  TFL Hyperparams: rsus=5 | context-seed=4242 | cloud=mean(xi*RSU)", flush=True)
    print(f"  Device: {device}", flush=True)
    print("=" * 80, flush=True)

    json_path = partition_dir / f"client_indices_{mode}.json"
    if not json_path.exists():
        matches = list(partition_dir.glob(f"*client_indices_{mode}*.json"))
        if matches:
            json_path = matches[0]
        else:
            raise FileNotFoundError(f"Partition file not found: {json_path}")
    with open(json_path, "r") as f:
        client_indices_raw = json.load(f)
    client_indices = {int(k): v for k, v in client_indices_raw.items()}
    if set(client_indices) != set(range(num_clients)):
        raise ValueError("Partition IDs must match nominal network capacity K")
    ckpt_dir = out_dir / "checkpoints" / model_name / f"{mode}_k{num_clients}" if out_dir else Path(f"checkpoints/{model_name}/{mode}_k{num_clients}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    clients = []
    total_tr_windows = 0
    for client_id in range(num_clients):
        c_idxs = sorted(client_indices[client_id])
        df_client = train_df.iloc[c_idxs].reset_index(drop=True)
        c_ds = SlidingWindowDataset(df_client, feature_cols, class_col, window_size, train_stride, le)
        total_tr_windows += len(c_ds)
        clients.append(TFLClient(client_id, c_ds, batch_size, device, lr))
    context, context_bytes, context_hash = load_context(num_clients)
    coefficients = compute_coefficients(context, {c.client_id: c.num_samples for c in clients})
    eligible_clients = [c for c in clients if c.client_id in coefficients["eligible_client_ids"]]
    global_model = build_model(model_name, window_size, len(feature_cols), len(class_names))
    parameter_keys, buffer_keys = state_key_groups(global_model)
    latent_dim = global_model.latent_dim
    print(f"  Active Clients: {len(eligible_clients)} | Model: {model_name} (Latent Dim d={latent_dim})", flush=True)
    print(f"  Train Windows: {total_tr_windows:,} | Test Windows: {len(test_dataset):,}", flush=True)

    method_config = copy.deepcopy(METHOD_SPEC)
    method_config["context_sha256"] = context_hash
    method_config["selected_configuration_sha256"] = SELECTED_CONFIGURATION_SHA256
    method_config["effective_run"] = {
        "dataset": dataset_name, "model": model_name, "mode": mode, "num_clients": num_clients,
        "rounds": rounds, "local_epochs": local_epochs, "batch_size": batch_size, "lr": lr,
        "window_size": window_size, "train_stride": train_stride, "test_stride": test_stride,
        "seed": seed, "active_client_ids": coefficients["eligible_client_ids"],
        "inactive_client_ids": coefficients["ineligible_client_ids"],
        "active_rsu_ids": coefficients["active_rsu_ids"],
    }
    if model_name == "EXLSTM":
        # Keep the frozen D01-D12 target intact; record this authorized extension.
        method_config["classifier_extension"] = {
            "model": "EXLSTM", "source_target": "frozen_shared_recurrent_attention_backbone",
            "scope": "backbone_only_no_VAE", "all_parameters_trainable": True,
            "latent_dim": latent_dim, "parameter_tensor_count": len(parameter_keys),
            "buffer_tensor_count": len(buffer_keys),
        }
    if model_name == "DAGSNet":
        # Preserve the frozen D01-D12 specification; describe this extension separately.
        method_config["classifier_extension"] = {
            "model": "DAGSNet", "configuration": copy.deepcopy(DAGSNET_CONFIG),
            "scope": "shared_compact_classifier_with_trainable_head",
            "all_parameters_trainable": True, "latent_dim": latent_dim,
            "parameter_tensor_count": len(parameter_keys),
            "buffer_tensor_count": len(buffer_keys),
            "artifact_version": "dagsnet_compact_v2",
        }
    (ckpt_dir / "context_manifest.json").write_bytes(context_bytes)
    (ckpt_dir / "method_config.json").write_text(json.dumps(method_config, indent=2, allow_nan=False), encoding="ascii")
    aggregation_history = []
    server = TFLServer(global_model, test_dataset, class_names, batch_size, device)
    working_model = copy.deepcopy(global_model).to(device)
    criterion = nn.CrossEntropyLoss()
    round_history = []
    for r in range(1, rounds + 1):
        t0 = time.time()
        broadcast = {k: v.detach().cpu().clone() for k, v in server.global_model.state_dict().items()}
        aggregator = TFLAggregator(broadcast, parameter_keys, buffer_keys, coefficients)
        client_losses = []
        for client in eligible_clients:
            working_model.load_state_dict(broadcast)
            updated_state, client_loss = client.train(working_model, criterion, local_epochs)
            aggregator.add_client(client.client_id, updated_state, client.num_samples)
            client_losses.append(client_loss)
        aggregated_state, diagnostics = aggregator.finalize()
        server.global_model.load_state_dict(aggregated_state)
        eval_metrics = server.evaluate(criterion)
        elapsed = time.time() - t0

        # Canonical evaluation tracking; retain the complete metric dictionary.
        avg_loss = float(np.mean(client_losses)) if client_losses else 0.0
        eval_metrics["round"] = r
        eval_metrics["train_loss"] = avg_loss
        eval_metrics["elapsed_s"] = elapsed
        round_history.append(eval_metrics)

        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "seed": seed,
            "method": "TFL",
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in server.global_model.state_dict().items()},
            "eval_metrics": eval_metrics,
            "class_names": class_names,
            "method_config": method_config,
            "context_sha256": context_hash,
        }, round_ckpt_path)
        diagnostics["round"] = r
        aggregation_history.append(diagnostics)
        (ckpt_dir / "aggregation_diagnostics.json").write_text(json.dumps({
            "context_sha256": context_hash, "coefficients": coefficients,
            "rounds": aggregation_history,
        }, indent=2, allow_nan=False), encoding="ascii")

        print(
            f"  Round {r:>2}/{rounds} ({elapsed:.1f}s) | "
            f"Loss: {eval_metrics['loss']:.4f} | "
            f"Acc: {eval_metrics['accuracy']*100:.2f}% | "
            f"Macro-F1: {eval_metrics['macro_f1']:.4f} | "
            f"MCC: {eval_metrics['mcc']:.4f}",
            flush=True
        )
    if model_name == "DAGSNet":
        torch.save({
            "round": rounds, "seed": seed, "method": "TFL", "model_name": model_name,
            "dataset": dataset_name, "mode": mode, "num_clients": num_clients,
            "class_names": class_names, "eval_metrics": round_history[-1],
            "method_config": method_config, "context_sha256": context_hash,
            "packed_model_state": server.global_model.compressed_state_dict(),
        }, ckpt_dir / "final_dagsnet_int8.pt")
    return {
        "dataset": dataset_name, "method": "TFL", "model": model_name,
        "mode": mode, "num_clients": num_clients, "rounds": rounds,
        "round_history": round_history,
        "final_metrics": round_history[-1] if round_history else {},
    }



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
    parser = argparse.ArgumentParser(description="TFL Paper-Based Benchmark Simulator (IEEE TVT 2021)")
    parser.add_argument("--dataset", type=str, choices=["ciciov", "trustiov"], required=True)
    parser.add_argument("--model", type=str, choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"], required=True)
    parser.add_argument("--clients", type=int, choices=[10, 100], required=True)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.005)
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
    if args.batch_size < 2 or args.local_epochs < 1 or args.window_size < 1 or args.test_stride < 1:
        parser.error("Require batch_size>=2 and positive epochs/window/stride")
    if args.rounds is not None and args.rounds < 1:
        parser.error("rounds must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    canonical_modes = {"dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"}
    if not args.modes or any(mode not in canonical_modes for mode in args.modes) or len(args.modes) != len(set(args.modes)):
        parser.error("Use distinct canonical Dirichlet modes")
    rounds = args.rounds if args.rounds is not None else (10 if args.dataset == "ciciov" else 30)
    print("=" * 80, flush=True)
    print("  TFL BENCHMARK EXPERIMENT INITIALIZATION", flush=True)
    print(f"  Dataset: {args.dataset.upper()} | Model: {args.model} | Fleet: K={args.clients}", flush=True)
    print(f"  Rounds: {rounds} | Hyperparams: rsus=5, lr={args.lr}, context-seed=4242", flush=True)
    print("=" * 80, flush=True)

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

    results = {}
    for mode in args.modes:
        res = run_tfl_cnn_simulation(
            mode=mode, model_name=args.model, train_df=train_df, test_dataset=test_dataset,
            partition_dir=part_dir, feature_cols=feature_cols, class_col=target_col,
            class_names=class_names, le=le, window_size=args.window_size,
            train_stride=train_stride, rounds=rounds, local_epochs=args.local_epochs,
            batch_size=args.batch_size, lr=args.lr, device=args.device, seed=args.seed,
            num_clients=args.clients, dataset_name=args.dataset, out_dir=out_dir,
            test_stride=args.test_stride,
        )
        results[mode] = res
    tag = args.model.lower()
    summary_json_path = out_dir / f"tfl_cnn_benchmark_results_{tag}_k{args.clients}.json"
    with open(summary_json_path, "w") as f:
        summary_to_save = {
            m: {
                "dataset": args.dataset,
                "method": "TFL",
                "model": args.model,
                "num_clients": args.clients,
                "seed": args.seed,
                "final_macro_f1": results[m]["final_metrics"]["macro_f1"],
                "final_metrics": results[m]["final_metrics"],
                "round_history": results[m]["round_history"],
            }
            for m in args.modes
        }
        if args.model == "DAGSNet":
            for record in summary_to_save.values():
                record.update({
                    "classifier_configuration": copy.deepcopy(DAGSNET_CONFIG),
                    "artifact_version": "dagsnet_compact_v2",
                })
        json.dump(summary_to_save, f, indent=2)
    print(f"\n  [SUCCESS] Saved Summary JSON -> {summary_json_path}", flush=True)


if __name__ == "__main__":
    main()
