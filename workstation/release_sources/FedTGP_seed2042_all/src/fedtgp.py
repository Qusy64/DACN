"""
FedTGP - standalone Kaggle IoV benchmark.
Paper: Zhang et al., AAAI 2024, pp. 16770-16772, Eqs. (2), (9)-(11).
Official source: github.com/TsingZ0/FedTGP, c77cbbb31eb30d13066cd11f7f4a2e732aeaae24.

Implementation target:
- Printed Eq. (9) scalar max-pairwise class-center margin and Eq. (10) ACL.
- User-selected author-code local CE + lambda * sample MSE, not literal Eq. (11).
- Trainable class embeddings -> FC-ReLU-FC. Only prototypes are communicated.
- Persistent private client models. Native inference: nearest global prototype.
- Paper Algorithm 1 initializes and broadcasts prototypes before round one.
- Post-training prototype extraction covers all local windows without sampling.

Controlled IoV substitutions (the FedTGP paper does not define these classifiers):
- Canonical StandardMLP/Standard1DCNN/StandardGRU, latent_dim=128.
- Existing centralized LightweightBERT: 4 layers,256 dim,4 heads,FF1024,CLS.
- Established EXLSTM recurrent-attention reconstruction, ordinary head and raw128.
- Canonical temporal data, label encoding, fleet evaluation and report schemas.
- T=10 CIC / T=30 Trust; K=10/100; all three precomputed Dirichlet splits.
- Lambda=10 follows released run_me.sh MSE convention; lr=.01,E=1,S=100,tau=100.

Checkpoint contract:
- Every round file stores actual SERVER generator state, prototypes and metrics.
- client_models_latest.pt stores all private client states for the latest round.
- Older round files cannot reconstruct older clients; verify bundle round.
- No automatic resume is implemented. No global averaged classifier is created.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from dagsnet import DAGSNet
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
    """Paper-guided EX-LSTM with a trainable head and raw128 features for FedTGP."""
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
        # Retain the shared feature interface; FedTGP uses the raw latent.
        early = first.mean(dim=1)
        latent = self.encoder(self.dropout(context))
        return early, latent

    def extract_features(self, x):
        return self.forward_features(x)[1]

    def forward(self, x):
        _, latent = self.forward_features(x)
        # FedTGP trains this head with CE; native inference uses global prototypes.
        return self.head(latent), latent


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


# FedTGP: AAAI 2024, paper pp. 3-5, Algorithm 1 and Eqs. (2), (9)-(11).
# Local training follows the released author's sample-MSE convention, selected
# by the user on 2026-10-29. It is not literal full-client Eq. (11).
# Server margin follows printed Eq. (9), rather than max-nearest-gap code.

def euclidean_distances(features: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Unsquared Euclidean distances; direct subtraction avoids cancellation."""
    return torch.linalg.vector_norm(features[:, None, :] - centers[None, :, :], dim=-1)


def adaptive_margin(client_prototypes: list[dict], threshold: float) -> float:
    """Printed Eq. (9): max distinct-class center distance, capped by tau."""
    by_class = {}
    for prototypes in client_prototypes:
        for label, proto in prototypes.items():
            by_class.setdefault(label, []).append(proto.detach().cpu())
    if len(by_class) < 2:
        # Eq. (9) has no distinct-class pair in this degenerate case.
        # Zero avoids manufacturing a separation margin from missing classes.
        return 0.0
    centers = torch.stack([torch.stack(by_class[c]).mean(0) for c in sorted(by_class)])
    return min(float(torch.pdist(centers, p=2).max().item()), threshold)


class TrainableGlobalPrototypes(nn.Module):
    """Paper Figure 3: trainable class vectors and shared FC-ReLU-FC."""
    def __init__(self, num_classes: int, feature_dim: int = 128):
        super().__init__()
        self.embedings = nn.Embedding(num_classes, feature_dim)
        self.middle = nn.Sequential(nn.Sequential(nn.Linear(feature_dim, feature_dim), nn.ReLU()))
        self.fc = nn.Linear(feature_dim, feature_dim)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return self.fc(self.middle(self.embedings(labels)))


def server_contrastive_loss(local_protos, labels, global_protos, margin):
    """Eq. (10): positive distance + margin, CE on negative distances."""
    distances = euclidean_distances(local_protos, global_protos)
    positive = F.one_hot(labels, num_classes=global_protos.shape[0])
    return F.cross_entropy(-(distances + positive * margin), labels)


def local_prototype_loss(features, labels, proto_matrix):
    """Released clienttgp.py:46-54: sample-level elementwise MSE."""
    return F.mse_loss(features, proto_matrix[labels].detach())


class FedTGPClient:
    def __init__(self, client_id, dataset, model, batch_size, device, lr=0.01,
                 proto_weight=10.0, latent_dim=128, num_classes=6):
        self.client_id = client_id
        self.num_samples = len(dataset)
        self.model = model.cpu()
        self.device = device
        self.lr = lr
        self.proto_weight = proto_weight
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                 drop_last=False, pin_memory=(device == "cuda")) if len(dataset) else None
        self.proto_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                       drop_last=False, pin_memory=(device == "cuda"))

    def train_epoch(self, proto_matrix, criterion, local_epochs=1):
        if self.loader is None:
            return 0.0, {}, {}
        self.model.to(self.device)
        # Released client training uses plain SGD, recreated each local call.
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        self.model.train()
        total_loss, seen = 0.0, 0
        for _ in range(local_epochs):
            for x, y in self.loader:
                x, y = x.to(self.device), y.to(self.device)
                # Preserve canonical BN layers and every sample. Singleton
                # batches use running BN statistics; dropout remains active.
                singleton_bn = [m for m in self.model.modules()
                                if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training] if len(y) == 1 else []
                for m in singleton_bn:
                    m.eval()
                try:
                    logits, features = self.model(x)
                    loss = criterion(logits, y)
                    if proto_matrix is not None:
                        loss = loss + self.proto_weight * local_prototype_loss(features, y, proto_matrix)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite client loss: client={self.client_id}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                finally:
                    for m in singleton_bn:
                        m.train()
                total_loss += float(loss.detach().item()) * len(y)
                seen += len(y)
        optimizer.zero_grad(set_to_none=True)
        # Algorithm 1 lines 5-7: collect with THIS post-training model.
        protos, counts = self.collect_prototypes()
        self.model.cpu()
        return total_loss / max(1, seen), protos, counts

    @torch.no_grad()
    def collect_prototypes(self):
        self.model.eval()
        sums, counts = {}, {}
        for x, y in self.proto_loader:
            x, y = x.to(self.device), y.to(self.device)
            features = self.model.extract_features(x)
            for label in y.unique().tolist():
                selected = features[y == label]
                contribution = selected.sum(0).detach().cpu()
                sums[label] = sums.get(label, torch.zeros_like(contribution)) + contribution
                counts[label] = counts.get(label, 0) + len(selected)
        return {c: sums[c] / counts[c] for c in sums}, counts


class FedTGPServer:
    def __init__(self, test_dataset, class_names, batch_size, device,
                 server_epochs=100, server_lr=0.01, server_batch_size=10,
                 margin_threshold=100.0):
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.device = device
        # This is the actual server model, not an averaged client backbone.
        self.global_model = TrainableGlobalPrototypes(self.num_classes, 128).to(device)
        self.server_epochs = server_epochs
        self.server_lr = server_lr
        self.server_batch_size = server_batch_size
        self.margin_threshold = margin_threshold
        self.global_prototypes = {}
        # Algorithm 1 starts by transmitting initialized trainable prototypes.
        self.refresh_prototypes()
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size * 4,
                                      shuffle=False, drop_last=False,
                                      pin_memory=(device == "cuda"))

    @torch.no_grad()
    def refresh_prototypes(self):
        self.global_model.eval()
        ids = torch.arange(self.num_classes, device=self.device)
        self.proto_matrix = self.global_model(ids).detach()
        self.proto_mask = torch.ones(self.num_classes, dtype=torch.bool, device=self.device)
        self.global_prototypes = {c: self.proto_matrix[c].clone() for c in range(self.num_classes)}

    def aggregate(self, client_updates):
        # Every client/class mean is one server example, with no sample-count
        # weights. Class centers are only for estimating the scalar margin.
        prototypes = [protos for protos, _counts in client_updates if protos]
        examples = [(p, c) for protos in prototypes for c, p in protos.items()]
        if not examples:
            raise ValueError("No client prototypes: check partitions and window sizes.")
        margin = adaptive_margin(prototypes, self.margin_threshold)
        loader = DataLoader(examples, batch_size=self.server_batch_size, shuffle=True, drop_last=False)
        optimizer = torch.optim.SGD(self.global_model.parameters(), lr=self.server_lr)
        self.global_model.train()
        total_loss, seen = 0.0, 0
        for _ in range(self.server_epochs):
            for local_protos, labels in loader:
                local_protos, labels = local_protos.to(self.device), labels.to(self.device)
                generated = self.global_model(torch.arange(self.num_classes, device=self.device))
                loss = server_contrastive_loss(local_protos, labels, generated, margin)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite server contrastive loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().item()) * len(labels)
                seen += len(labels)
        optimizer.zero_grad(set_to_none=True)
        self.refresh_prototypes()
        return {"server_loss": total_loss / max(1, seen), "margin": margin,
                "uploaded_prototypes": len(examples)}

    @torch.no_grad()
    def evaluate_fleet(self, clients: list[FedTGPClient], criterion: nn.Module) -> dict:
        """
        Canonical fleet evaluation on the project's unseen shared global test set.
        FedTGP native inference: nearest global prototype (paper p. 5, after Eq. 11).
        The shared test set and fleet-metric aggregation are controlled IoV
        benchmark substitutions for the paper's original per-client test sets.
        """
        active_clients = [c for c in clients if c.num_samples > 0]
        if not active_clients or not self.global_prototypes or self.proto_matrix is None:
            return {}

        num_active = len(active_clients)
        client_cms = torch.zeros((num_active, self.num_classes, self.num_classes), device=self.device)
        client_losses = torch.zeros(num_active, device=self.device)
        total_batches = 0

        for c in active_clients:
            c.model.eval()
            c.model.to(self.device)

        for x, y in self.test_loader:
            x = x.to(self.device, non_blocking=True)
            y_dev = y.to(self.device, non_blocking=True)
            total_batches += 1

            for i, c in enumerate(active_clients):
                z = c.model.extract_features(x)
                # Pairwise Euclidean distance to global prototypes: || z - P_global^(j) ||_2 (FedTGP paper p. 5)
                dists = torch.cdist(z, self.proto_matrix)
                if not self.proto_mask.all():
                    dists[:, ~self.proto_mask] = 1e9

                y_hat = torch.argmin(dists, dim=-1)
                loss = F.cross_entropy(-dists, y_dev)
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

        # Average metrics across all participating clients (Paper Table 1)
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



def build_model(model_name, window_size, n_features, n_classes):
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


def run_fedtgp_simulation(mode, model_name, train_df, test_dataset, partition_dir,
                          feature_cols, class_col, class_names, le, criterion,
                          window_size=16, train_stride=4, rounds=10, local_epochs=1,
                          batch_size=512, lr=0.01, proto_weight=10.0, device="cpu",
                          seed=42, dataset_name="ciciov", out_dir=None,
                          server_epochs=100, server_lr=0.01, server_batch_size=10,
                          margin_threshold=100.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"\n{'=' * 80}", flush=True)
    print(f"  RUNNING FEDTGP: {model_name.upper()} | {dataset_name.upper()} | {mode.upper()}", flush=True)
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}", flush=True)
    print(f"  FedTGP Hyperparams: proto-weight={proto_weight} | margin-threshold={margin_threshold} | server-epochs={server_epochs}", flush=True)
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
    clients = []
    total_tr_windows = 0
    for client_id in range(num_clients):
        c_idxs = sorted(client_indices[client_id])
        df_client = train_df.iloc[c_idxs].reset_index(drop=True)
        c_ds = SlidingWindowDataset(df_client, feature_cols, class_col, window_size, train_stride, le)
        total_tr_windows += len(c_ds)
        local_model, latent_dim = build_model(model_name, window_size, len(feature_cols), len(class_names))
        clients.append(FedTGPClient(client_id, c_ds, local_model, batch_size, device,
                                    lr, proto_weight, latent_dim, len(class_names)))
    if not total_tr_windows or not len(test_dataset):
        raise ValueError("Training/test windows are empty")
    print(f"  Active Clients: {len(clients)} | Model: {model_name} (Latent Dim d={latent_dim})", flush=True)
    print(f"  Train Windows: {total_tr_windows:,} | Test Windows: {len(test_dataset):,}", flush=True)
    server = FedTGPServer(test_dataset, class_names, batch_size, device, server_epochs,
                          server_lr, server_batch_size, margin_threshold)
    round_history = []
    client_state_path = ckpt_dir / "client_models_latest.pt"
    for r in range(1, rounds + 1):
        t0 = time.time()
        client_updates, client_losses = [], []
        for client in clients:
            c_loss, c_protos, c_counts = client.train_epoch(server.proto_matrix, criterion, local_epochs)
            client_updates.append((c_protos, c_counts))
            client_losses.append(c_loss)
        server_metrics = server.aggregate(client_updates)
        eval_metrics = server.evaluate_fleet(clients, criterion)
        for client in clients:
            client.model.cpu()
        elapsed = time.time() - t0
        avg_loss = float(np.mean(client_losses)) if client_losses else 0.0
        eval_metrics["round"] = r
        eval_metrics["train_loss"] = avg_loss
        eval_metrics["elapsed_s"] = elapsed
        round_history.append(eval_metrics)
        # Preserve private models once per run, overwriting latest each round.
        # Older round files retain server/metrics history, not past client models.
        private_state = {
            "round": r, "method": "FedTGP", "model_name": model_name, "seed": seed,
            "dataset": dataset_name, "mode": mode, "num_clients": num_clients,
            "class_names": class_names,
            "client_model_state_dicts": {
                c.client_id: {k: v.detach().cpu().clone() for k, v in c.model.state_dict().items()}
                for c in clients},
        }
        torch.save(private_state, client_state_path)
        del private_state
        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "seed": seed,
            "method": "FedTGP",
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "eval_metrics": eval_metrics,
            "class_names": class_names,
            "state_representation": "server_prototype_generator",
            "global_prototypes": {c: p.cpu().clone() for c, p in server.global_prototypes.items()},
            "client_state_file": client_state_path.name,
            "client_state_policy": "latest_only; check bundle round before pairing",
            "server_metrics": server_metrics,
            "method_config": {"local_loss": "author_sample_mse", "margin": "paper_eq9_max_pairwise",
                              "proto_weight": proto_weight, "lr": lr,
                              "server_epochs": server_epochs, "server_lr": server_lr,
                              "server_batch_size": server_batch_size, "margin_threshold": margin_threshold,
                              "feature_dim": 128, "local_epochs": local_epochs,
                              "window_size": window_size, "train_stride": train_stride, "seed": seed},
        }, round_ckpt_path)
        print(
            f"  Round {r:>2}/{rounds} ({elapsed:.1f}s) | "
            f"Loss: {eval_metrics['loss']:.4f} | "
            f"Acc: {eval_metrics['accuracy']*100:.2f}% | "
            f"Macro-F1: {eval_metrics['macro_f1']:.4f} | "
            f"MCC: {eval_metrics['mcc']:.4f}",
            flush=True
        )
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
    parser = argparse.ArgumentParser(description="Federated Learning Simulator (FedTGP)")
    parser.add_argument("--dataset", type=str, default="ciciov", choices=["ciciov", "trustiov"])
    parser.add_argument("--model", type=str, default="Standard1DCNN", choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"])
    parser.add_argument("--clients", type=int, default=10, choices=[10, 100])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--proto_weight", type=float, default=10.0, help="Lambda regularizer for FedTGP loss")
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--test_stride", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modes", nargs="+", default=["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"])
    parser.add_argument("--server_epochs", type=int, default=100)
    parser.add_argument("--server_lr", type=float, default=0.01)
    parser.add_argument("--server_batch_size", type=int, default=10)
    parser.add_argument("--margin_threshold", type=float, default=100.0)
    parser.add_argument("--train_csv", type=str)
    parser.add_argument("--test_csv", type=str)
    parser.add_argument("--partition_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    args = parser.parse_args()
    if args.local_epochs < 1 or args.batch_size < 1 or args.server_epochs < 1 or args.server_batch_size < 1:
        parser.error("Epoch and batch counts must be positive")
    if args.lr <= 0 or args.server_lr <= 0 or args.proto_weight < 0 or args.margin_threshold < 0:
        parser.error("Learning rates must be positive; loss weight/margin must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    print("=" * 80, flush=True)
    print("  FEDTGP BENCHMARK EXPERIMENT INITIALIZATION", flush=True)
    print(f"  Dataset: {args.dataset.upper()} | Model: {args.model} | Fleet: K={args.clients}", flush=True)
    print(f"  Rounds: {args.rounds if args.rounds is not None else (10 if args.dataset == 'ciciov' else 30)} | Hyperparams: proto-weight={args.proto_weight}, margin-threshold={args.margin_threshold}, server-epochs={args.server_epochs}", flush=True)
    print("=" * 80, flush=True)

    tr_file, te_file, part_dir, out_dir = _portable_paths(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    rounds = 10 if args.dataset == "ciciov" else 30
    if args.rounds is not None:
        rounds = args.rounds
    if rounds < 1:
        parser.error("Rounds must be positive")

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
        res = run_fedtgp_simulation(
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
            proto_weight=args.proto_weight,
            device=args.device,
            seed=args.seed,
            dataset_name=args.dataset,
            out_dir=out_dir,
            server_epochs=args.server_epochs,
            server_lr=args.server_lr,
            server_batch_size=args.server_batch_size,
            margin_threshold=args.margin_threshold,
        )
        results[mode] = res

        tag = args.model.lower()
        summary_json_path = out_dir / f"fedtgp_benchmark_results_{tag}_k{args.clients}.json"
        with open(summary_json_path, "w") as f:
            summary_to_save = {
                m: {
                    "dataset": args.dataset,
                    "method": "FedTGP",
                    "model": args.model,
                    "num_clients": args.clients,
                    "seed": args.seed,
                    "final_macro_f1": results[m]["final_metrics"]["macro_f1"],
                    "final_metrics": results[m]["final_metrics"],
                    "round_history": results[m]["round_history"],
                }
                for m in results
            }
            json.dump(summary_to_save, f, indent=2)
        print(f"\n  [SUCCESS] Saved Summary JSON -> {summary_json_path}", flush=True)

if __name__ == "__main__":
    main()
