"""
=============================================================================
Federated Learning Simulator: FedSA (Zhou et al., AAAI-2025)
Title   : FedSA: A Unified Representation Learning via Semantic Anchors for
          Prototype-based Federated Learning
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN Bus) & Trust-IoV (Inter-Vehicle V2X)
Core Mechanics (existing benchmark implementation; qualifications in audit report):
  1. Decoupled Semantic Anchors: Pre-defined class anchors projected into
     semantic space via embedding layer to avoid initial representation bias.
  2. Anchor-based Regularization (Eq. 5):
     L_R = sum_{c in D_i} || P_i^c - A_bar^c ||_2
  3. Anchor-based Margin-enhanced Contrastive Learning (Eq. 6, 7):
     d_i^* = max(d_global, d_i)
     L_MCL enforces adaptive margin separation between local prototypes and anchors.
  4. Anchor-based Classifier Calibration (Eq. 8):
     L_CC aligns linear classifier decision boundaries directly with semantic anchors.
  5. Prototype Aggregation & EMA Anchor Update (Eq. 10):
     A_bar^{t+1} = alpha * A_bar^t + (1 - alpha) * P_bar^t
  6. Zero Weight Transmission: Only class prototypes and semantic anchors are exchanged.
=============================================================================
"""


import argparse


import copy


import json


import math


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


class FedSALoss(nn.Module):
    """
    Implements complete local loss for FedSA:
      L = L_S + lambda_1 * L_R + lambda_2 * L_MCL + lambda_3 * L_CC
    """
    def __init__(
        self,
        num_classes: int,
        latent_dim: int,
        lambda_1: float = 0.1,
        lambda_2: float = 0.01,
        lambda_3: float = 1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.lambda_3 = lambda_3

    def forward(
        self,
        model: nn.Module,
        criterion: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        anchors: torch.Tensor,  # (C, D)
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits, z = model(x)
        loss_s = criterion(logits, y)

        device = x.device
        present_classes = torch.unique(y)
        N_i = len(present_classes)

        # 1. Compute local class prototypes for this batch
        proto_tensor = []
        c_list = []
        for c in present_classes:
            mask = (y == c)
            p_c = z[mask].mean(dim=0)
            proto_tensor.append(p_c)
            c_list.append(c.item())

        proto_tensor = torch.stack(proto_tensor, dim=0)  # (N_i, D)
        present_anchors = anchors[c_list]                # (N_i, D)

        # 2. Anchor-based Regularization L_R (Eq. 5)
        # L_R = sum_{c in D_i} || P_i^c - A_bar^c ||_2
        dists_anchor = torch.norm(proto_tensor - present_anchors, p=2, dim=-1)
        loss_r = dists_anchor.mean()

        # 3. Anchor-based Margin-enhanced Contrastive Learning L_MCL (Eq. 6, 7)
        # Local margin d_i (Eq. 6)
        if N_i > 1:
            pw_local = torch.cdist(proto_tensor, proto_tensor, p=2)
            diag_mask_local = ~torch.eye(N_i, dtype=torch.bool, device=device)
            d_i = pw_local[diag_mask_local].sum() / max(1, (N_i - 1) ** 2)
        else:
            d_i = torch.tensor(0.0, device=device)

        # Global margin d_global
        pw_global = torch.cdist(anchors, anchors, p=2)
        diag_mask_global = ~torch.eye(self.num_classes, dtype=torch.bool, device=device)
        d_global = pw_global[diag_mask_global].sum() / max(1, (self.num_classes - 1) ** 2)

        # Client-specific margin d_i^* = max(d_global, d_i)
        d_i_star = torch.maximum(d_global, d_i)

        # L_MCL computation (Eq. 7):
        # Negative distance logits with additive margin for the positive anchor
        all_anchor_dists = torch.cdist(proto_tensor, anchors, p=2)  # (N_i, C)
        mcl_logits = -all_anchor_dists.clone()
        for idx, c in enumerate(c_list):
            mcl_logits[idx, c] = mcl_logits[idx, c] - d_i_star

        target_c = torch.tensor(c_list, dtype=torch.long, device=device)
        loss_mcl = F.cross_entropy(mcl_logits, target_c)

        # 4. Anchor-based Classifier Calibration L_CC (Eq. 8)
        # Pass semantic anchors directly through linear classifier head:
        anchor_logits = model.head(anchors)  # (C, C)
        target_all = torch.arange(self.num_classes, dtype=torch.long, device=device)
        loss_cc = F.cross_entropy(anchor_logits, target_all)

        # 5. Composite Objective (Eq. 9)
        total_loss = loss_s + self.lambda_1 * loss_r + self.lambda_2 * loss_mcl + self.lambda_3 * loss_cc

        loss_dict = {
            "loss_total": total_loss.item(),
            "loss_s": loss_s.item(),
            "loss_r": loss_r.item(),
            "loss_mcl": loss_mcl.item(),
            "loss_cc": loss_cc.item(),
        }
        return total_loss, loss_dict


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
            "f1_score": float(f1_arr[i]),
            "fpr": float(fpr_arr[i]),
            "fnr": float(fnr_arr[i]),
            "support": int(round(support[i])),
        }

    return {
        "accuracy": accuracy,
        "micro_precision": accuracy,
        "micro_recall": accuracy,
        "micro_f1": accuracy,
        "confusion_matrix": cm.tolist(),
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_prec,
        "weighted_recall": weighted_rec,
        "weighted_f1": weighted_f1,
        "mcc": mcc,
        "per_class": per_class,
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


class FedSAClient:
    def __init__(
        self,
        client_id: int,
        dataset: Dataset,
        model: nn.Module,
        batch_size: int,
        device: str,
        lr: float = 1e-3,
        lambda_1: float = 0.1,
        lambda_2: float = 0.01,
        lambda_3: float = 1.0,
    ):
        self.client_id = client_id
        self.num_samples = len(dataset)
        self.model = model
        self.device = device
        self.lr = lr
        self.loss_fn = FedSALoss(
            num_classes=model.head.out_features,
            latent_dim=model.latent_dim,
            lambda_1=lambda_1,
            lambda_2=lambda_2,
            lambda_3=lambda_3,
        )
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
        anchors: torch.Tensor,
        criterion: nn.Module,
        local_epochs: int = 1,
    ) -> tuple[float, dict[int, torch.Tensor], dict[int, int]]:
        if self.loader is None or self.num_samples <= 0:
            return 0.0, {}, {}

        self.model.train()
        self.model.to(self.device)
        total_loss, total_steps = 0.0, 0

        num_classes = self.model.head.out_features
        proto_sums = torch.zeros((num_classes, self.model.latent_dim), device=self.device)
        proto_counts = torch.zeros(num_classes, device=self.device)

        for ep in range(local_epochs):
            is_last_epoch = (ep == local_epochs - 1)
            for x, y in self.loader:
                if x.size(0) <= 1:
                    continue

                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)

                loss, _ = self.loss_fn(
                    model=self.model,
                    criterion=criterion,
                    x=x,
                    y=y,
                    anchors=anchors.to(self.device),
                )
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                total_loss += loss.item()
                total_steps += 1

                if is_last_epoch:
                    with torch.no_grad():
                        z = self.model.extract_features(x)
                        proto_sums.index_add_(0, y, z.detach())
                        proto_counts.index_add_(0, y, torch.ones_like(y, dtype=torch.float32))

        local_protos = {}
        local_counts = {}
        present_classes = (proto_counts > 0).nonzero(as_tuple=True)[0]
        for c in present_classes:
            c_idx = int(c.item())
            local_protos[c_idx] = (proto_sums[c] / proto_counts[c]).cpu()
            local_counts[c_idx] = int(proto_counts[c].item())

        avg_loss = float(total_loss / max(1, total_steps))
        return avg_loss, local_protos, local_counts


class FedSAServer:
    """
    Central Server in FedSA (Zhou et al., AAAI-2025):
      1. Initializes and maintains semantic anchors A_bar in R^{C x D}.
      2. Aggregates local prototypes into global prototypes P_bar.
      3. Updates semantic anchors via Exponential Moving Average (EMA, Eq. 10):
           A_bar^{t+1} = alpha * A_bar^t + (1 - alpha) * P_bar^t
      4. Evaluates fleet performance on unseen test dataset.
    """
    def __init__(
        self,
        test_dataset: Dataset,
        class_names: list[str],
        latent_dim: int,
        batch_size: int,
        device: str,
        alpha_ema: float = 0.9,
    ):
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.latent_dim = latent_dim
        self.batch_size = batch_size
        self.device = device
        self.alpha_ema = alpha_ema

        # Initialize pre-defined class anchors A and project through embedding layer
        embed_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        base_anchors = torch.randn(self.num_classes, latent_dim)
        with torch.no_grad():
            self.anchors = embed_proj(base_anchors)
            self.anchors = F.normalize(self.anchors, p=2, dim=-1) * np.sqrt(latent_dim)
            self.anchors = self.anchors.to(self.device)

        self.test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size * 2,
            shuffle=False,
            drop_last=False,
            pin_memory=(device == "cuda")
        )

    def aggregate_and_update_anchors(
        self,
        client_updates: list[tuple[dict[int, torch.Tensor], dict[int, int]]],
    ) -> None:
        """Aggregates prototypes and updates semantic anchors via EMA (Eq. 10)."""
        new_proto_sums = {}
        new_proto_counts = {}

        for client_protos, client_counts in client_updates:
            for c_idx, proto in client_protos.items():
                cnt = client_counts.get(c_idx, 0)
                if cnt <= 0:
                    continue
                if c_idx not in new_proto_sums:
                    new_proto_sums[c_idx] = proto.clone() * cnt
                    new_proto_counts[c_idx] = cnt
                else:
                    new_proto_sums[c_idx] += proto * cnt
                    new_proto_counts[c_idx] += cnt

        global_protos = {}
        for c_idx in new_proto_sums:
            global_protos[c_idx] = (new_proto_sums[c_idx] / max(1, new_proto_counts[c_idx])).to(self.device)

        with torch.no_grad():
            for c_idx, p_c in global_protos.items():
                self.anchors[c_idx] = self.alpha_ema * self.anchors[c_idx] + (1.0 - self.alpha_ema) * p_c

    @torch.no_grad()
    def evaluate_fleet(self, clients: list[FedSAClient], criterion: nn.Module) -> dict:
        """Evaluates fleet performance using each client's calibrated classifier."""
        active_clients = [c for c in clients if c.num_samples > 0]
        if not active_clients:
            return {}

        num_active = len(active_clients)
        client_cms = torch.zeros((num_active, self.num_classes, self.num_classes), device=self.device)
        client_losses = torch.zeros(num_active, device=self.device)
        total_batches = 0

        for c in active_clients:
            c.model.eval()
            c.model.to(self.device)

        for x, y in self.test_loader:
            x, y_dev = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            total_batches += 1

            for i, c in enumerate(active_clients):
                logits, _ = c.model(x)
                loss = criterion(logits, y_dev)
                client_losses[i] += loss.item()

                preds = torch.argmax(logits, dim=-1)
                flat_idx = y_dev * self.num_classes + preds
                cm_b = torch.bincount(flat_idx, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes).float()
                client_cms[i] += cm_b

        avg_cm = client_cms.sum(dim=0).cpu() / float(num_active)
        avg_loss = float(client_losses.sum().item() / (num_active * max(1, total_batches)))

        metrics = metrics_from_confusion_matrix(avg_cm, self.class_names)
        metrics["loss"] = avg_loss
        return metrics


def build_model(model_name: str, window_size: int, n_features: int, n_classes: int) -> tuple[nn.Module, int]:
    if model_name != "LightweightBERT":
        raise ValueError("This package contains only LightweightBERT")
    m = LightweightBERT(window_size=window_size, n_features=n_features, n_classes=n_classes)
    return m, m.latent_dim


def run_fedsa_simulation(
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
    lambda_1: float = 0.1,
    lambda_2: float = 0.01,
    lambda_3: float = 1.0,
    alpha_ema: float = 0.9,
    device: str = "cuda",
    seed: int = 42,
    dataset_name: str = "ciciov",
    out_dir: Path = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("\n" + "=" * 80)
    print(f"  RUNNING FEDSA: {model_name.upper()} | {dataset_name.upper()} | {mode.upper()}")
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}")
    print(f"  FedSA Hyperparams: lambda_1 (Regularization)={lambda_1} | lambda_2 (MCL)={lambda_2} | lambda_3 (CC)={lambda_3} | alpha_ema={alpha_ema}")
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

    clients = []
    total_tr_windows = 0
    for client_id in range(num_clients):
        c_idxs = sorted(client_indices[client_id])
        df_client = train_df.iloc[c_idxs].reset_index(drop=True)
        c_ds = SlidingWindowDataset(df_client, feature_cols, class_col, window_size, train_stride, le)
        total_tr_windows += len(c_ds)

        local_model, latent_dim = build_model(model_name, window_size, len(feature_cols), len(class_names))
        client = FedSAClient(
            client_id=client_id,
            dataset=c_ds,
            model=local_model,
            batch_size=batch_size,
            device=device,
            lr=lr,
            lambda_1=lambda_1,
            lambda_2=lambda_2,
            lambda_3=lambda_3,
        )
        clients.append(client)

    server = FedSAServer(
        test_dataset=test_dataset,
        class_names=class_names,
        latent_dim=latent_dim,
        batch_size=batch_size,
        device=device,
        alpha_ema=alpha_ema,
    )

    print(f"  Active Clients: {num_clients} | Model: {model_name} (Latent Dim d={latent_dim}) | Train Windows: {total_tr_windows:,} | Test Windows: {len(test_dataset):,}")


    round_history = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        client_updates = []
        client_losses = []

        # 1. Local client training guided by semantic anchors
        for client in clients:
            c_loss, c_protos, c_counts = client.train_epoch(
                anchors=server.anchors,
                criterion=criterion,
                local_epochs=local_epochs,
            )
            client_updates.append((c_protos, c_counts))
            client_losses.append(c_loss)

        # 2. Server prototype aggregation and EMA anchor update (Eq. 10)
        server.aggregate_and_update_anchors(client_updates)

        # 3. Fleet evaluation on unseen global test set
        eval_metrics = server.evaluate_fleet(clients, criterion)
        elapsed = time.time() - t0

        avg_loss = float(np.mean(client_losses)) if client_losses else 0.0
        eval_metrics["round"] = r
        eval_metrics["train_loss"] = avg_loss
        eval_metrics["elapsed_s"] = elapsed
        round_history.append(eval_metrics)

        # 4. Save anchors and a named client-0 model for the canonical audit.
        # Fleet evaluation uses every active client; this is not a full resume bundle.
        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "method": "FedSA",
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "anchors": server.anchors.cpu().clone(),
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in clients[0].model.state_dict().items()},
            "model_state_client_id": clients[0].client_id,
            "evaluation_scope": "mean_client_confusion_matrix",
            "eval_metrics": eval_metrics,
            "class_names": class_names,
        }, round_ckpt_path)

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
    parser = argparse.ArgumentParser(description="Federated Learning Simulator (FedSA)")
    parser.add_argument("--dataset", type=str, default="ciciov", choices=["ciciov", "trustiov"])
    parser.add_argument("--model", type=str, default="LightweightBERT", choices=["LightweightBERT"])
    parser.add_argument("--clients", type=int, default=10, choices=[10, 100])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_1", type=float, default=0.1, help="Anchor regularization weight (lambda_1 in Eq. 9)")
    parser.add_argument("--lambda_2", type=float, default=0.01, help="Margin-enhanced contrastive weight (lambda_2 in Eq. 9)")
    parser.add_argument("--lambda_3", type=float, default=1.0, help="Classifier calibration weight (lambda_3 in Eq. 9)")
    parser.add_argument("--alpha_ema", type=float, default=0.9, help="EMA decay factor for anchor update (alpha in Eq. 10)")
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
    out_dir.mkdir(parents=True, exist_ok=True)

    rounds = 10 if args.dataset == "ciciov" else 30
    if args.rounds:
        rounds = args.rounds

    tag = args.model.lower()
    summary_json_path = out_dir / f"fedsa_benchmark_results_{tag}_k{args.clients}.json"
    if summary_json_path.exists():
        try:
            with open(summary_json_path, "r") as f:
                existing = json.load(f)
            if all(m in existing for m in args.modes):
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
        res = run_fedsa_simulation(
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
            lambda_1=args.lambda_1,
            lambda_2=args.lambda_2,
            lambda_3=args.lambda_3,
            alpha_ema=args.alpha_ema,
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
                "method": "FedSA",
                "model": args.model,
                "num_clients": args.clients,
                "final_macro_f1": results[m]["final_metrics"]["macro_f1"],
                "final_metrics": results[m]["final_metrics"],
                "round_history": results[m]["round_history"],
            }
            for m in args.modes
        }
        json.dump(summary_to_save, f, indent=2)
    print(f"\n  [SUCCESS] Saved Summary JSON -> {summary_json_path}", flush=True)


if __name__ == "__main__":
    main()
