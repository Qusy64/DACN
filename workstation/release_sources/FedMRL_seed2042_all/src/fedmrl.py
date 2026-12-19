"""
FedMRL - standalone Kaggle IoV benchmark.
Paper: Yi et al., NeurIPS 2024, Sections3.1-3.2, Eqs.(2)-(10), Algorithm1,
       AppendixC.3 (default mix-large inference).
Author repo: github.com/LipingYi/FedMRL, 8b90f41e973ef0977f185510c8f0b7a2c778647a.

Core target:
- Global homogeneous small model G; private canonical backbone F and projector P.
- P(concat(G_features,F_features)) ->128 dimensions; first d1 dimensions ->G head,
  full128 ->F head; CE-small +CE-private with both weights1 and joint gradients.
- Independent heads follow the paper and released heterogeneous implementation.
  The homogeneous script's aliased prefix-head assignment is not used.
- Only G is sample-weight averaged/broadcast. F and P remain private.
- Default mix-large prediction: both extractors, P, private head; omit G head.
- Current-round inference keeps each client's locally trained G, matching the
  author evaluation; the next global G is broadcast at the next local update.

Documented IoV adaptations:
- Four unchanged canonical private backbones, latent_dim=128; numeric W=16.
- Shared EXLSTM reconstruction is an additional private backbone; no VAE stage.
- Auxiliary G uses the canonical MLP pattern with its final feature width d1=100
  (paper-tested small dimension), rather than an image CNN; P is Linear(228,128).
- Full participation, fixed T=10/30, K10/100, three canonical Dirichlet maps.
- Shared-global-test fleet metric averaging is canonical project infrastructure.
- SGD lr=.01,momentum=.9,weight_decay=.001,clip50 as released settings; optimizer
  state is reset per client/round to avoid cross-client momentum leakage.
- Singleton training batches use BN running statistics; backbone definitions stay
  unchanged. All test components use eval mode. No extra backbone feature passes.

Checkpoints:
- Every round stores the actual global auxiliary G state under model_state_dict,
  with state_representation='shared_auxiliary_model', final-only metric history.
- client_models_latest.pt stores F, locally trained G and P for the latest round.
  Historical server-only files cannot reconstruct historical private models.
- No automatic resume. Fifth cell is only canonical checkpoint inspection;
  equation/gradient/model-consistency checks belong in separate validation code.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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
    """Shared EX-LSTM reconstruction with raw128 features and a trainable head."""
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
        # Retain the shared early tap; FedMRL consumes the raw latent features.
        early = first.mean(dim=1)
        latent = self.encoder(self.dropout(context))
        return early, latent

    def extract_features(self, x):
        return self.forward_features(x)[1]

    def forward(self, x):
        _, latent = self.forward_features(x)
        # FedMRL applies its independent heads to nested fused features.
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


# FedMRL: NeurIPS 2024, Sections 3.1-3.2, Eqs. (2)-(10), Algorithm 1.
# Independent heads follow the paper and released FedMRL_hetero.py.
# The original image architectures are replaced by the specified IoV backbones.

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
    def __init__(self, small_model, test_dataset, class_names, batch_size, device):
        self.global_model = small_model.cpu()
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.device = device
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size * 4,
                                      shuffle=False, drop_last=False,
                                      pin_memory=(device == "cuda"))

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

    @torch.no_grad()
    def evaluate_fleet(self, clients: list[FedMRLClient], criterion: nn.Module) -> dict:
        """
        Canonical shared-global-test fleet evaluation, averaging client metrics.
        FedMRL default mix-large inference uses each locally trained small branch,
        private extractor, private projector and private head (Appendix C.3).
        The global small head is excluded from prediction, not from training.
        """
        active_clients = [c for c in clients if c.num_samples > 0]
        if not active_clients:
            return {}

        num_active = len(active_clients)
        client_cms = torch.zeros((num_active, self.num_classes, self.num_classes), device=self.device)
        client_losses = torch.zeros(num_active, device=self.device)
        total_batches = 0

        for c in active_clients:
            c.prepare_evaluation()

        for x, y in self.test_loader:
            x = x.to(self.device, non_blocking=True)
            y_dev = y.to(self.device, non_blocking=True)
            total_batches += 1

            for i, c in enumerate(active_clients):
                logits = c.inference_logits(x)
                y_hat = torch.argmax(logits, dim=-1)
                loss = criterion(logits, y_dev)
                client_losses[i] += loss.item()

                # GPU-accelerated confusion matrix accumulation
                flat_idx = y_dev * self.num_classes + y_hat
                cm_b = torch.bincount(flat_idx, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes).float()
                client_cms[i] += cm_b

        client_cms_cpu = client_cms.cpu()
        client_losses_cpu = client_losses.cpu() / max(1, total_batches)

        client_metrics_list = []
        for i in range(num_active):
            m = metrics_from_confusion_matrix(client_cms_cpu[i], self.class_names)
            m["loss"] = float(client_losses_cpu[i].item())
            client_metrics_list.append(m)

        # Average client metrics (FedMRL Section 5.1; canonical fleet schema)
        fleet_metrics = {}
        scalar_keys = [
            "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "weighted_precision", "weighted_recall", "weighted_f1",
            "micro_precision", "micro_recall", "micro_f1", "mcc",
            "macro_fpr", "macro_fnr", "loss"
        ]
        for k in scalar_keys:
            fleet_metrics[k] = float(np.mean([m[k] for m in client_metrics_list]))

        fleet_metrics["per_class"] = {}
        for cls in self.class_names:
            fleet_metrics["per_class"][cls] = {
                "precision": float(np.mean([m["per_class"][cls]["precision"] for m in client_metrics_list])),
                "recall":    float(np.mean([m["per_class"][cls]["recall"] for m in client_metrics_list])),
                "f1-score":  float(np.mean([m["per_class"][cls]["f1-score"] for m in client_metrics_list])),
                "FPR":       float(np.mean([m["per_class"][cls]["FPR"] for m in client_metrics_list])),
                "FNR":       float(np.mean([m["per_class"][cls]["FNR"] for m in client_metrics_list])),
                "support":   int(client_metrics_list[0]["per_class"][cls]["support"]),
            }

        avg_cm = np.mean([np.array(m["confusion_matrix"]) for m in client_metrics_list], axis=0)
        fleet_metrics["confusion_matrix"] = avg_cm.tolist()
        return fleet_metrics


def build_model(model_name: str, window_size: int, n_features: int, n_classes: int):
    if model_name == "StandardMLP":
        model = StandardMLP(in_features=window_size * n_features, n_classes=n_classes)
    elif model_name == "Standard1DCNN":
        model = Standard1DCNN(window_size=window_size, n_features=n_features, n_classes=n_classes)
    elif model_name == "StandardGRU":
        model = StandardGRU(n_features=n_features, n_classes=n_classes)
    elif model_name == "LightweightBERT":
        model = LightweightBERT(window_size=window_size, n_features=n_features, n_classes=n_classes)
    elif model_name == "EXLSTM":
        model = EXLSTM(window_size=window_size, n_features=n_features, n_classes=n_classes)
    elif model_name == "DAGSNet":
        model = DAGSNet(window_size=window_size, n_features=n_features, n_classes=n_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return model, model.latent_dim


def run_fedmrl_simulation(mode, model_name, train_df, test_dataset, partition_dir,
                         feature_cols, class_col, class_names, le, criterion,
                         window_size=16, train_stride=4, rounds=10, local_epochs=1,
                         batch_size=512, lr=0.01, small_dim=100, momentum=0.9,
                         weight_decay=1e-3, grad_clip=50.0, device="cpu", seed=42,
                         dataset_name="ciciov", out_dir=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"\n{'=' * 80}", flush=True)
    print(f"  RUNNING FEDMRL: {model_name.upper()} | {dataset_name.upper()} | {mode.upper()}", flush=True)
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}", flush=True)
    print(f"  FedMRL Hyperparams: small-dim={small_dim} | private-dim=128 | momentum={momentum} | weight-decay={weight_decay}", flush=True)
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
    ckpt_dir = out_dir / "checkpoints" / model_name / f"{mode}_k{num_clients}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    global_small = FedMRLAuxiliaryMLP(window_size * len(feature_cols), len(class_names), small_dim)
    server = FedMRLServer(global_small, test_dataset, class_names, batch_size, device)
    clients, total_tr_windows = [], 0
    for client_id in range(num_clients):
        c_idxs = sorted(client_indices[client_id])
        df_client = train_df.iloc[c_idxs].reset_index(drop=True)
        c_ds = SlidingWindowDataset(df_client, feature_cols, class_col, window_size, train_stride, le)
        total_tr_windows += len(c_ds)
        local_model, latent_dim = build_model(model_name, window_size, len(feature_cols), len(class_names))
        clients.append(FedMRLClient(client_id, c_ds, local_model, global_small, batch_size,
                                    device, lr, momentum, weight_decay, grad_clip))
    if not total_tr_windows or not len(test_dataset):
        raise ValueError("Training/test windows are empty")
    print(f"  Active Clients: {len(clients)} | Model: {model_name} (Latent Dim d={latent_dim})", flush=True)
    print(f"  Train Windows: {total_tr_windows:,} | Test Windows: {len(test_dataset):,}", flush=True)
    round_history = []
    if model_name == "DAGSNet":
        dagsnet_metadata = {
            "classifier_configuration": copy.deepcopy(DAGSNET_CONFIG),
            "artifact_version": "dagsnet_compact_v2",
            "classifier_role": "private_raw128_trainable_head_in_unchanged_FedMRL",
            "batch_size": batch_size, "rounds": rounds,
        }
    client_state_path = ckpt_dir / "client_models_latest.pt"
    for r in range(1, rounds + 1):
        t0 = time.time()
        client_updates, client_losses = [], []
        for client in clients:
            c_loss, c_state, c_count = client.train_epoch(
                server.global_model.state_dict(), criterion, local_epochs=local_epochs)
            client_updates.append((c_state, c_count))
            client_losses.append(c_loss)
        # Aggregate only small states; keep every client's locally trained small
        # copy for current-round mix-large inference, as in released evaluation.
        # The next global broadcast occurs at the next train_epoch call.
        server.aggregate(client_updates)
        eval_metrics = server.evaluate_fleet(clients, criterion)
        for client in clients:
            client.offload()
        elapsed = time.time() - t0
        avg_loss = float(np.mean(client_losses)) if client_losses else 0.0
        eval_metrics["round"] = r
        eval_metrics["train_loss"] = avg_loss
        eval_metrics["elapsed_s"] = elapsed
        round_history.append(eval_metrics)
        # Per-round global trajectory; complete personalized states once per run.
        # Older server checkpoints do not reconstruct older private client states.
        torch.save({
            "round": r, "seed": seed, "method": "FedMRL", "model_name": model_name,
            "dataset": dataset_name, "mode": mode, "num_clients": num_clients,
            "class_names": class_names,
            "private_model_state_dicts": {
                c.client_id: {k: v.cpu().clone() for k, v in c.model.state_dict().items()} for c in clients},
            "local_small_state_dicts": {
                c.client_id: {k: v.cpu().clone() for k, v in c.small_model.state_dict().items()} for c in clients},
            "projector_state_dicts": {
                c.client_id: {k: v.cpu().clone() for k, v in c.projector.state_dict().items()} for c in clients},
            **({"classifier_metadata": dagsnet_metadata} if model_name == "DAGSNet" else {}),
        }, client_state_path)
        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "seed": seed,
            "method": "FedMRL",
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "eval_metrics": eval_metrics,
            "class_names": class_names,
            "state_representation": "shared_auxiliary_model",
            "client_state_file": client_state_path.name,
            "client_state_policy": "latest_only; pair with equal-round server checkpoint",
            "inference": "mix_large_with_locally_trained_small_branch",
            "method_config": {"small_dim": small_dim, "private_dim": 128,
                              "lr": lr, "momentum": momentum, "weight_decay": weight_decay,
                              "grad_clip": grad_clip, "local_epochs": local_epochs,
                              "small_loss_weight": 1.0, "private_loss_weight": 1.0,
                              "participation": 1.0, "window_size": window_size,
                              "train_stride": train_stride, "seed": seed,
                              **(dagsnet_metadata if model_name == "DAGSNet" else {})},
        }, round_ckpt_path)
        print(
            f"  Round {r:>2}/{rounds} ({elapsed:.1f}s) | "
            f"Loss: {eval_metrics['loss']:.4f} | "
            f"Acc: {eval_metrics['accuracy']*100:.2f}% | "
            f"Macro-F1: {eval_metrics['macro_f1']:.4f} | "
            f"MCC: {eval_metrics['mcc']:.4f}",
            flush=True
        )
    if model_name == "DAGSNet":
        # Final inference needs each locally trained auxiliary and projector,
        # not the next-round aggregated auxiliary broadcast.
        torch.save({
            "round": rounds, "seed": seed, "method": "FedMRL", "model_name": model_name,
            "dataset": dataset_name, "mode": mode, "num_clients": num_clients,
            "class_names": class_names, "eval_metrics": round_history[-1],
            "classifier_metadata": dagsnet_metadata,
            "global_auxiliary_state_dict": {
                k: v.detach().cpu().clone() for k, v in server.global_model.state_dict().items()},
            "private_model_state_dicts": {
                c.client_id: c.model.compressed_state_dict() for c in clients},
            "local_small_state_dicts": {
                c.client_id: {k: v.detach().cpu().clone() for k, v in c.small_model.state_dict().items()}
                for c in clients},
            "projector_state_dicts": {
                c.client_id: {k: v.detach().cpu().clone() for k, v in c.projector.state_dict().items()}
                for c in clients},
            "client_num_samples": {c.client_id: c.num_samples for c in clients},
            "inference": "mix_large_with_locally_trained_small_branch",
        }, ckpt_dir / "final_dagsnet_int8.pt")
    return {"mode": mode, "model": model_name, "num_clients": num_clients,
            "round_history": round_history, "final_metrics": round_history[-1]}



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
    parser = argparse.ArgumentParser(description="Federated Learning Simulator (FedMRL)")
    parser.add_argument("--dataset", type=str, default="ciciov", choices=["ciciov", "trustiov"])
    parser.add_argument("--model", type=str, default="Standard1DCNN", choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"])
    parser.add_argument("--clients", type=int, default=10, choices=[10, 100])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--test_stride", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modes", nargs="+", default=["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"])
    parser.add_argument("--small_dim", type=int, default=100)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--grad_clip", type=float, default=50.0)
    parser.add_argument("--train_csv", type=str)
    parser.add_argument("--test_csv", type=str)
    parser.add_argument("--partition_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    args = parser.parse_args()
    if not 1 <= args.small_dim <= 128:
        parser.error("FedMRL requires 1 <= small_dim <= private_dim=128")
    if args.local_epochs < 1 or args.batch_size < 1 or (args.rounds is not None and args.rounds < 1):
        parser.error("Epochs, batch size and rounds must be positive")
    if args.lr <= 0 or not 0 <= args.momentum < 1 or args.weight_decay < 0 or args.grad_clip <= 0:
        parser.error("Invalid SGD settings")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    print("=" * 80, flush=True)
    print("  FEDMRL BENCHMARK EXPERIMENT INITIALIZATION", flush=True)
    print(f"  Dataset: {args.dataset.upper()} | Model: {args.model} | Fleet: K={args.clients}", flush=True)
    print(f"  Rounds: {args.rounds if args.rounds is not None else (10 if args.dataset == 'ciciov' else 30)} | Hyperparams: small-dim={args.small_dim}, private-dim=128, lr={args.lr}", flush=True)
    print("=" * 80, flush=True)

    tr_file, te_file, part_dir, out_dir = _portable_paths(args)
    if args.model == "DAGSNet":
        out_dir = out_dir / "dagsnet_compact_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    rounds = 10 if args.dataset == "ciciov" else 30
    if args.rounds is not None:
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
    print(f"\n  [Loaded Dataset] {args.dataset.upper()} | Train Rows: {len(train_df):,} | Test Windows: {len(test_dataset):,}", flush=True)
    print(f"  [Taxonomy Classes ({len(class_names)})]: {class_names}", flush=True)

    criterion = nn.CrossEntropyLoss()

    results = {}
    for mode in args.modes:
        res = run_fedmrl_simulation(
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
            small_dim=args.small_dim,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            device=args.device,
            seed=args.seed,
            dataset_name=args.dataset,
            out_dir=out_dir,
        )
        results[mode] = res

        tag = args.model.lower()
        summary_json_path = out_dir / f"fedmrl_benchmark_results_{tag}_k{args.clients}.json"
        with open(summary_json_path, "w") as f:
            summary_to_save = {
                m: {
                    "dataset": args.dataset,
                    "method": "FedMRL",
                    "model": args.model,
                    "num_clients": args.clients,
                    "seed": args.seed,
                    "final_macro_f1": results[m]["final_metrics"]["macro_f1"],
                    "final_metrics": results[m]["final_metrics"],
                    "round_history": results[m]["round_history"],
                }
                for m in results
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
