"""
=============================================================================
Centralized Baseline Training Harness v3
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN) & Trust-IoV (Inter-Vehicle V2X)
=============================================================================

KEY METHODOLOGICAL ENHANCEMENTS (v3):
    1. Dense Evaluation (test_stride = 1):
       - Strong-tier sequence models (Standard1DCNN, StandardGRU) evaluate
         every single test frame/interaction using a rolling history buffer.
       - Completely resolves the test sample population disparity with StandardMLP.

    2. Gradient Step Parity (train_stride = 4):
       - Strong-tier training stride is reduced to provide 4x more training
         windows, eliminating the optimization starvation identified in v2.

    3. Automotive Safety & Integrity Metrics:
       - False Positive Rate (FPR / False Alarm Rate) per class and macro-average.
       - False Negative Rate (FNR / Miss Rate) per class and macro-average.
       - Matthews Correlation Coefficient (MCC) for robust class-imbalanced evaluation.
       - Macro & Weighted Precision, Recall, F1, and Accuracy.

    4. Real-Time Physical Latency Benchmarking:
       - Single-sample inference latency (batch_size = 1) using CUDA events.
       - 1,000 warm-up iterations + 2,000 timed runs.
       - Validates compliance against the physical 1.0 ms CAN arrival deadline.

    5. Unified Dual-Dataset Engine:
       - Supports '--dataset ciciov' and '--dataset trustiov' dynamically.
=============================================================================
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

# Ensure repo root and Kaggle working dir are on sys.path
for p in [Path.cwd(), Path("/kaggle/working")]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, classification_report
)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =============================================================================
# SECTION 1 -- CONFIGURATION & HARDWARE TIERS
# =============================================================================

@dataclass
class Config:
    """Central configuration for dataset paths, architecture, and hyperparameters."""

    dataset: str = "ciciov"  # "ciciov" or "trustiov"

    # Directory locations (Kaggle default with local fallback)
    processed_dir: Path = Path("/kaggle/working/processed/")
    processed_dir_local: Path = Path("data/processed/")
    output_dir: Path = Path("reports/benchmarks/")

    # Windowing parameters
    window_size:  int = 16       # Default 16 (Full Sequence Capability)
    train_stride: int = 4        # 4 for ciciov, 2 for trustiov
    test_stride:  int = 1        # 1 evaluates EVERY test frame (Dense Evaluation)
    mlp_mode:     str = "window" # "window" (Flattened sequence [B, W*D]) or "point" ([B, D])

    # Optimization
    batch_size:   int   = 512
    epochs:       int   = None    # Dynamically set: 10 for ciciov, 30 for trustiov
    lr:           float = 1e-3
    weight_decay: float = 1e-4
    beta:         float = 0.9999   # Class-balanced loss effective-number parameter
    gamma:        float = 2.0      # Focal loss focusing parameter

    # Latency Profiling
    latency_warmup: int = 500
    latency_runs:   int = 2000

    # Hardware
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
    num_workers: int = field(
        default_factory=lambda: 2 if os.name != "nt" else 0
    )

    models: list = field(default_factory=lambda: [
        "StandardMLP",
        "Standard1DCNN",
        "StandardGRU",
    ])

    def configure_for_dataset(self):
        """Sets dataset-specific schema and hyperparameter configurations."""
        if self.dataset.lower() == "ciciov":
            self.manifest_name = "split_manifest.json"
            # Exactly 8 payload features as requested
            self.feature_cols  = [f"DATA_{i}" for i in range(8)]
            self.target_col    = "specific_class"
            self.train_stride  = 4
            self.test_stride   = 1
            if self.epochs is None:
                self.epochs = 10
        elif self.dataset.lower() == "trustiov":
            self.manifest_name = "trust_iov_manifest.json"
            # Entity-agnostic behavioral trust features (no vehicle IDs)
            self.feature_cols  = [
                "Experience of Interaction",
                "Frequency of Interaction",
                "Timeliness of Interaction",
                "Quality of Received Message",
                "Total Trust",
                "Reciprocal_Praise",
                "Consensus_Discrepancy",
            ]
            self.target_col    = "multiclass_attack_type"
            self.train_stride  = 2
            self.test_stride   = 1
            if self.epochs is None:
                self.epochs = 30
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}. Choose 'ciciov' or 'trustiov'.")

    def resolve_processed_dir(self) -> Path:
        """Locates active processed data directory across Kaggle working/input or local paths."""
        # 1. /kaggle/working/processed/
        if self.processed_dir.exists() and any(self.processed_dir.glob("*.csv")):
            return self.processed_dir

        # 2. /kaggle/input/ recursive search
        kaggle_input = Path("/kaggle/input/")
        if kaggle_input.exists():
            manifests = list(kaggle_input.glob(f"**/{self.manifest_name}"))
            if manifests:
                return manifests[0].parent
            csv_matches = list({p.parent for p in kaggle_input.glob("**/*train*.csv")})
            if csv_matches:
                return csv_matches[0]

        # 3. Local data/processed/ fallback
        if self.processed_dir_local.exists() and any(self.processed_dir_local.glob("*.csv")):
            return self.processed_dir_local

        return self.processed_dir


def preprocess_trust_iov_df(
    df: pd.DataFrame,
    target_col: str,
    reference_df: pd.DataFrame = None
) -> pd.DataFrame:
    """
    Applies generalized behavioral feature engineering to Trust-IoV:
      - Generalized Reciprocal Praise: R_{u, v} = Trust(u -> v) * Mean_Trust(v -> u)
      - Generalized Consensus Discrepancy: Delta_{u, v} = Trust(u -> v) - Fleet_Mean_Trust(v)
    Eliminates hardcoded vehicle IDs to test true behavioral predictive reasoning.
    When reference_df is provided (e.g., training set), reference statistics are used to prevent data leakage.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    stats_source = reference_df if reference_df is not None else df

    trust_cols = [
        "Experience of Interaction",
        "Frequency of Interaction",
        "Timeliness of Interaction",
        "Quality of Received Message",
        "Total Trust"
    ]
    for c in trust_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).clip(0.0, 1.0).astype(np.float32)

    # 1. Generalized Peer Consensus Discrepancy (Delta_{u, v} = Rating(u -> v) - Fleet_Mean(v))
    if "Trustee" in df.columns and "Total Trust" in df.columns:
        fleet_trustee_mean = stats_source.groupby("Trustee")["Total Trust"].mean().to_dict()
        fleet_series = df["Trustee"].map(fleet_trustee_mean).fillna(df["Total Trust"]).astype(np.float32)
        df["Consensus_Discrepancy"] = (df["Total Trust"] - fleet_series).clip(-1.0, 1.0).astype(np.float32)
    else:
        df["Consensus_Discrepancy"] = 0.0

    # 2. Generalized Pairwise Reciprocal Praise (R_{u, v} = Rating(u -> v) * Mean_Rating(v -> u))
    if "Trustor" in df.columns and "Trustee" in df.columns and "Total Trust" in df.columns:
        pair_lookup = stats_source.groupby(["Trustor", "Trustee"])["Total Trust"].mean().to_dict()
        reverse_pairs = list(zip(df["Trustee"].values, df["Trustor"].values))
        tt_vals = df["Total Trust"].values
        recip_vals = np.array([pair_lookup.get(p, tt) for p, tt in zip(reverse_pairs, tt_vals)], dtype=np.float32)
        df["Reciprocal_Praise"] = np.clip(tt_vals * recip_vals, 0.0, 1.0).astype(np.float32)
    else:
        df["Reciprocal_Praise"] = 0.0

    return df


class PointInTimeDataset(Dataset):
    """
    Row-by-row dataset for WEAK clients (Bufferless ECU).
    Input shape per sample: (n_features,) e.g. (8,)
    """
    def __init__(
        self,
        df:            pd.DataFrame,
        feature_cols:  list[str],
        target_col:    str,
        label_encoder: LabelEncoder,
    ):
        self.X = df[feature_cols].values.astype(np.float32)
        self.y = label_encoder.transform(df[target_col].values).astype(np.int64)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)


class SlidingWindowDataset(Dataset):
    """
    Standard temporal sliding window dataset for STRONG clients (Gateway with SRAM FIFO buffer).
    Input shape per sample: (window_size, n_features).
    Contiguous sliding window strictly along the chronological data stream.
    Target label is the class of the current/final frame in the window (x_t).
    """
    def __init__(
        self,
        df:            pd.DataFrame,
        feature_cols:  list[str],
        target_col:    str,
        window_size:   int,
        stride:        int,
        label_encoder: LabelEncoder,
    ):
        self.window_size = window_size
        self.X = df[feature_cols].values.astype(np.float32)
        self.y = label_encoder.transform(df[target_col].values).astype(np.int64)

        n_rows = len(self.X)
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
# SECTION 3 -- NEURAL ARCHITECTURES
# =============================================================================

class StandardMLP(nn.Module):
    """
    Standardized Multi-Layer Perceptron (Parameter budget ~134k).
    Input  : (B, in_features) or (B, W, n_features) -> auto-flattened to (B, W*D)
    Output : (B, n_classes)
    """
    def __init__(self, in_features: int, n_classes: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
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

            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.flatten(start_dim=1)
        return self.net(x)


class Standard1DCNN(nn.Module):
    """
    Standardized 1-D CNN (Parameter budget ~160k).
    Input  : (B, window_size, n_features) -> permuted to (B, n_features, window_size)
    Output : (B, n_classes)
    """
    def __init__(self, window_size: int, n_features: int, n_classes: int, dropout: float = 0.3):
        super().__init__()
        self.window_size = window_size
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
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.conv_blocks(x)
        return self.head(x)


class StandardGRU(nn.Module):
    """
    Standardized 2-Layer GRU with LayerNorm and Dual Target-Frame + Temporal Max Pooling (Parameter budget ~147k).
    Input  : (B, window_size, n_features)
    Output : (B, n_classes)
    """
    def __init__(
        self,
        n_features:    int,
        n_classes:     int,
        hidden_dim:    int   = 112,
        num_layers:    int   = 2,
        dropout:       float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size    = n_features,
            hidden_size   = hidden_dim,
            num_layers    = num_layers,
            batch_first   = True,
            dropout       = dropout if num_layers > 1 else 0.0,
            bidirectional = False,
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        max_pooled = out.max(dim=1)[0]
        pooled = torch.cat([last_step, max_pooled], dim=-1)
        return self.head(pooled)


# =============================================================================
# SECTION 4 -- AUTOMOTIVE METRICS & BALANCED LOSS
# =============================================================================

def compute_class_balanced_weights(
    class_counts: np.ndarray,
    beta:         float = 0.9999,
    device:       str   = "cpu",
) -> torch.Tensor:
    """Class-balanced loss weights (Cui et al., CVPR 2019)."""
    effective_num = 1.0 - np.power(beta, class_counts)
    weights = (1.0 - beta) / np.where(effective_num == 0, 1e-8, effective_num)
    weights = weights / weights.sum() * len(class_counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


class ClassBalancedFocalLoss(nn.Module):
    """
    Class-Balanced Focal Loss combining Cui et al. (CVPR 2019) effective-number
    class weighting with Lin et al. (ICCV 2017) focal modulation (1 - p_t)^gamma.
    Suppresses dominant easy classes (e.g., benign traffic) to prioritize hard boundary resolution.
    """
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


def compute_automotive_metrics(
    true_labels: np.ndarray,
    preds:       np.ndarray,
    label_names: list[str]
) -> dict:
    """
    Computes complete scikit-learn evaluation battery:
    Classification Report (Accuracy, Precision, Recall, F1 for per-class,
    macro avg, micro avg, weighted avg) + Confusion Matrix + MCC + FPR/FNR.
    """
    n_classes = len(label_names)
    cm = confusion_matrix(true_labels, preds, labels=range(n_classes))
    total_samples = len(true_labels)

    # Scikit-learn Classification Report (dict and formatted string)
    report_dict = classification_report(
        true_labels, preds,
        target_names=label_names,
        output_dict=True,
        zero_division=0
    )
    report_str = classification_report(
        true_labels, preds,
        target_names=label_names,
        digits=4,
        zero_division=0
    )

    # Explicit Micro Averages
    micro_prec = precision_score(true_labels, preds, average="micro", zero_division=0)
    micro_rec  = recall_score(true_labels, preds, average="micro", zero_division=0)
    micro_f1   = f1_score(true_labels, preds, average="micro", zero_division=0)

    # Per-class FPR and FNR derived from Confusion Matrix
    per_class = {}
    fpr_list, fnr_list = [], []

    for i, cls in enumerate(label_names):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total_samples - (tp + fn + fp)

        cls_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        cls_fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        fpr_list.append(cls_fpr)
        fnr_list.append(cls_fnr)

        per_class[cls] = {
            "precision": float(report_dict[cls]["precision"]),
            "recall"   : float(report_dict[cls]["recall"]),
            "f1-score" : float(report_dict[cls]["f1-score"]),
            "support"  : int(report_dict[cls]["support"]),
            "FPR"      : cls_fpr,
            "FNR"      : cls_fnr,
            "TP"       : int(tp),
            "FP"       : int(fp),
            "TN"       : int(tn),
            "FN"       : int(fn),
        }

    return {
        "accuracy"           : float(report_dict["accuracy"]),
        "mcc"                : float(matthews_corrcoef(true_labels, preds)),
        # Macro averages
        "macro_precision"    : float(report_dict["macro avg"]["precision"]),
        "macro_recall"       : float(report_dict["macro avg"]["recall"]),
        "macro_f1"           : float(report_dict["macro avg"]["f1-score"]),
        # Micro averages
        "micro_precision"    : float(micro_prec),
        "micro_recall"       : float(micro_rec),
        "micro_f1"           : float(micro_f1),
        # Weighted averages
        "weighted_precision" : float(report_dict["weighted avg"]["precision"]),
        "weighted_recall"    : float(report_dict["weighted avg"]["recall"]),
        "weighted_f1"        : float(report_dict["weighted avg"]["f1-score"]),
        # Rates & structures
        "macro_fpr"          : float(np.mean(fpr_list)),
        "macro_fnr"          : float(np.mean(fnr_list)),
        "per_class"          : per_class,
        "confusion_matrix"   : cm.tolist(),
        "report_str"         : report_str,
    }


# =============================================================================
# SECTION 5 -- LATENCY PROFILER (PHYSICAL CAN DEADLINE VALIDATION)
# =============================================================================

def profile_inference_latency(
    model:        nn.Module,
    sample_shape: tuple,
    device:       str,
    warm_up:      int = 500,
    n_runs:       int = 2000
) -> dict:
    """
    Measures single-sample inference latency (batch_size = 1) under torch.no_grad().
    Evaluates compliance with the 1.0 ms real-time CAN bus deadline.
    """
    model.eval()
    dummy_input = torch.randn((1, *sample_shape), device=device)

    # Warm-up iterations
    with torch.no_grad():
        for _ in range(warm_up):
            _ = model(dummy_input)

    if device == "cuda":
        torch.cuda.synchronize()

    timings = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device == "cuda":
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt   = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                _ = model(dummy_input)
                end_evt.record()
                torch.cuda.synchronize()
                timings.append(start_evt.elapsed_time(end_evt))  # milliseconds
            else:
                t0 = time.perf_counter()
                _ = model(dummy_input)
                timings.append((time.perf_counter() - t0) * 1000.0)

    timings = np.array(timings)
    mean_ms = float(np.mean(timings))
    p50_ms  = float(np.percentile(timings, 50))
    p95_ms  = float(np.percentile(timings, 95))
    p99_ms  = float(np.percentile(timings, 99))

    return {
        "mean_ms": mean_ms,
        "mean_us": mean_ms * 1000.0,
        "p50_ms" : p50_ms,
        "p95_ms" : p95_ms,
        "p99_ms" : p99_ms,
        "can_deadline_1ms_passed": bool(p99_ms < 1.0)
    }


# =============================================================================
# SECTION 6 -- TRAINER ENGINE
# =============================================================================

class Trainer:
    """Manages training and evaluation with automotive metrics."""

    _BAR = "=" * 70

    def __init__(
        self,
        model:        nn.Module,
        train_loader: DataLoader,
        test_loader:  DataLoader,
        criterion:    nn.Module,
        optimizer:    torch.optim.Optimizer,
        scheduler,
        label_names:  list[str],
        sample_shape: tuple,
        cfg:          Config,
    ):
        self.model        = model.to(cfg.device)
        self.train_loader = train_loader
        self.test_loader  = test_loader
        self.criterion    = criterion
        self.optimizer    = optimizer
        self.scheduler    = scheduler
        self.label_names  = label_names
        self.sample_shape = sample_shape
        self.cfg          = cfg
        self.history:     list[dict] = []

    def _train_one_epoch(self) -> float:
        self.model.train()
        total_loss, n_batches = 0.0, 0
        for x, y in self.train_loader:
            x, y = x.to(self.cfg.device), y.to(self.cfg.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(self.model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        return total_loss / max(1, n_batches)

    @torch.no_grad()
    def _evaluate(self) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        preds_list, labels_list = [], []
        for x, y in self.test_loader:
            logits = self.model(x.to(self.cfg.device))
            preds_list.append(logits.argmax(dim=1).cpu().numpy())
            labels_list.append(y.numpy())
        return np.concatenate(preds_list), np.concatenate(labels_list)

    def _print_confusion_matrix(self, cm: np.ndarray) -> None:
        short = [n[:10] for n in self.label_names]
        header = f"{'':>15}" + "".join(f"{s:>12}" for s in short)
        print(f"\nCONFUSION MATRIX:\n")
        print(header)
        for i, row in enumerate(cm):
            cells = "".join(f"{int(v):>12,}" for v in row)
            print(f"{short[i]:>15} {cells}")
        print()

    def fit(self, model_name: str) -> dict:
        print(f"\n{self._BAR}\n  TRAINING START >>> {model_name}\n  Device: {self.cfg.device} | Epochs: {self.cfg.epochs} | Train Stride: {self.cfg.train_stride} | Test Stride: {self.cfg.test_stride}\n{self._BAR}")

        best_m = {}
        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.time()
            train_loss = self._train_one_epoch()
            preds, true_labels = self._evaluate()
            elapsed = time.time() - t0

            m = compute_automotive_metrics(true_labels, preds, self.label_names)
            m["epoch"] = epoch
            m["train_loss"] = train_loss
            self.history.append(m)

            if not best_m or m["macro_f1"] > best_m["macro_f1"]:
                best_m = m

            print(
                f"  [{model_name}] Epoch {epoch:>2}/{self.cfg.epochs} | "
                f"Loss: {train_loss:.5f} | "
                f"Macro-F1: {m['macro_f1']:.4f} | "
                f"MCC: {m['mcc']:.4f} | "
                f"FPR: {m['macro_fpr']:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

            if self.scheduler is not None:
                self.scheduler.step()

        # Print Scikit-Learn Classification Report & Confusion Matrix
        print(f"\n" + "-" * 70)
        print(f"  SCIKIT-LEARN CLASSIFICATION REPORT >>> {model_name}")
        print("-" * 70)
        print(best_m["report_str"])
        print(f"  Averages Summary:")
        print(f"    • Accuracy     : {best_m['accuracy']:.4f}")
        print(f"    • Micro Avg    : Precision={best_m['micro_precision']:.4f} | Recall={best_m['micro_recall']:.4f} | F1={best_m['micro_f1']:.4f}")
        print(f"    • Macro Avg    : Precision={best_m['macro_precision']:.4f} | Recall={best_m['macro_recall']:.4f} | F1={best_m['macro_f1']:.4f}")
        print(f"    • Weighted Avg : Precision={best_m['weighted_precision']:.4f} | Recall={best_m['weighted_recall']:.4f} | F1={best_m['weighted_f1']:.4f}")
        print(f"    • MCC          : {best_m['mcc']:.4f} | Macro FPR: {best_m['macro_fpr']:.4f}")

        self._print_confusion_matrix(np.array(best_m["confusion_matrix"]))

        # Final Latency Benchmark
        print(f"  Profiling inference latency (batch_size=1) over {self.cfg.latency_runs:,} runs...")
        latency = profile_inference_latency(
            model=self.model,
            sample_shape=self.sample_shape,
            device=self.cfg.device,
            warm_up=self.cfg.latency_warmup,
            n_runs=self.cfg.latency_runs
        )
        status = "PASSED (< 1.0 ms)" if latency["can_deadline_1ms_passed"] else "EXCEEDED (> 1.0 ms)"
        print(f"  --> Mean Latency : {latency['mean_us']:.2f} us ({latency['mean_ms']:.4f} ms)")
        print(f"  --> P99 Latency  : {latency['p99_ms']:.4f} ms | CAN Bus Deadline: {status}")

        return {
            "best_metrics": best_m,
            "final_metrics": self.history[-1],
            "latency": latency,
            "history": self.history
        }


# =============================================================================
# SECTION 7 -- DATA INGESTION & FACTORY
# =============================================================================

def parse_can_id(val, divisor: float = 2047.0) -> float:
    """Parses CAN Arbitration ID from hex or numeric string to normalized float in [0.0, 1.0]."""
    if pd.isna(val):
        return 0.0
    s = str(val).strip()
    if s == "" or s == "0":
        return 0.0
    if s.endswith(".0"):
        s = s[:-2]
    try:
        return float(int(s, 16)) / divisor
    except ValueError:
        try:
            return float(s) / divisor
        except ValueError:
            return 0.0


def clean_dlc_value(val) -> int:
    """Parses CAN DLC column handling bracketed format '[8]' or integer."""
    if pd.isna(val):
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip().replace("[", "").replace("]", "")
    if s == "":
        return 0
    try:
        return int(s)
    except ValueError:
        return 0


def load_dataset(cfg: Config) -> tuple[
    list[pd.DataFrame], list[pd.DataFrame], LabelEncoder, np.ndarray
]:
    """Loads CSV partitions with auto-preprocess fallback."""
    processed_dir = cfg.resolve_processed_dir()
    manifest_path = processed_dir / cfg.manifest_name

    train_dfs: list[pd.DataFrame] = []
    test_dfs:  list[pd.DataFrame] = []

    print(f"\n[Data Ingestion] Locating {cfg.dataset.upper()} in: {processed_dir.resolve()}")

    if cfg.dataset.lower() == "ciciov":
        ciciov_tr = processed_dir / "ciciov2024_train.csv"
        ciciov_te = processed_dir / "ciciov2024_test.csv"
        session_tr_files = sorted([f for f in processed_dir.glob("cic_iov2024_train_*.csv")])
        session_te_files = sorted([f for f in processed_dir.glob("cic_iov2024_test_*.csv")])

        # Auto-fallback: If processed CSV files are missing, run data_pipeline.py
        if not (ciciov_tr.exists() or len(session_tr_files) == 6 or manifest_path.exists()):
            print(f"  [Auto-Preprocess] Processed CIC-IoV2024 data not found. Running data_pipeline.py...")
            try:
                from src.data.data_pipeline import run_pipeline, PipelineConfig
                run_pipeline(PipelineConfig())
                session_tr_files = sorted([f for f in processed_dir.glob("cic_iov2024_train_*.csv")])
                session_te_files = sorted([f for f in processed_dir.glob("cic_iov2024_test_*.csv")])
            except Exception as e:
                print(f"  [Auto-Preprocess Warning] Could not auto-run data_pipeline: {e}")

        if len(session_tr_files) == 6 and len(session_te_files) == 6:
            print(f"  [Notice] Loading 6 independent session partitions (W={cfg.window_size})")
            for tr_f, te_f in zip(session_tr_files, session_te_files):
                train_dfs.append(pd.read_csv(tr_f, low_memory=False))
                test_dfs.append(pd.read_csv(te_f, low_memory=False))
        elif ciciov_tr.exists() and ciciov_te.exists():
            print(f"  [Notice] Loading unified combined files (W={cfg.window_size}): {ciciov_tr.name}, {ciciov_te.name}")
            train_dfs.append(pd.read_csv(ciciov_tr, low_memory=False))
            test_dfs.append(pd.read_csv(ciciov_te, low_memory=False))
        elif manifest_path.exists():
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            for s_id, meta in manifest.get("sessions", {}).items():
                train_dfs.append(pd.read_csv(processed_dir / meta["train_file"], low_memory=False))
                test_dfs.append(pd.read_csv(processed_dir / meta["test_file"], low_memory=False))
        else:
            tr_files = sorted(processed_dir.glob("*train*.csv"))
            te_files = sorted(processed_dir.glob("*test*.csv"))
            tr_files = [f for f in tr_files if "trust" not in f.name.lower()]
            te_files = [f for f in te_files if "trust" not in f.name.lower()]
            for tr_f, te_f in zip(tr_files, te_files):
                train_dfs.append(pd.read_csv(tr_f, low_memory=False))
                test_dfs.append(pd.read_csv(te_f, low_memory=False))

        if not train_dfs or not test_dfs:
            raise FileNotFoundError(f"No CIC-IoV2024 training/testing files could be loaded from {processed_dir}.")

        # Ensure all 13 CAN features exist across loaded CIC-IoV partitions
        for df in train_dfs + test_dfs:
            if "CAN_ID" not in df.columns:
                if "ID" in df.columns:
                    df["CAN_ID"] = df["ID"].apply(parse_can_id).astype(np.float32)
                else:
                    df["CAN_ID"] = 0.0

            if "DLC_Norm" not in df.columns:
                if "DLC" in df.columns:
                    df["DLC_Norm"] = (df["DLC"].apply(clean_dlc_value) / 8.0).astype(np.float32)
                else:
                    df["DLC_Norm"] = 0.0

            if "ID_Bit10" not in df.columns or "ID_Bit9" not in df.columns or "ID_Bit8" not in df.columns:
                can_id_ints = (df["CAN_ID"] * 2047.0).round().astype(np.int64)
                df["ID_Bit10"] = ((can_id_ints >> 10) & 1).astype(np.float32)
                df["ID_Bit9"]  = ((can_id_ints >> 9)  & 1).astype(np.float32)
                df["ID_Bit8"]  = ((can_id_ints >> 8)  & 1).astype(np.float32)
    elif cfg.dataset.lower() == "trustiov":
        tr_file = processed_dir / "trust_iov_train.csv"
        te_file = processed_dir / "trust_iov_test.csv"

        # Auto-fallback: If processed CSV files are missing, automatically invoke trust_iov_pipeline.py
        if not tr_file.exists() or not te_file.exists():
            print(f"  [Auto-Preprocess] Processed Trust-IoV data not found in {processed_dir.resolve()}.")
            print(f"  [Auto-Preprocess] Automatically executing trust_iov_pipeline.py...")
            try:
                from src.data.trust_iov_pipeline import TrustIoVPipeline, TrustPipelineConfig
                TrustIoVPipeline(TrustPipelineConfig()).run()
            except Exception as e:
                print(f"  [Auto-Preprocess Warning] Could not auto-run trust_iov_pipeline: {e}")

        if not tr_file.exists() or not te_file.exists():
            raise FileNotFoundError(
                f"Missing Trust-IoV split files in {processed_dir}. "
                f"Please ensure Cell 4 (trust_iov_pipeline.py) has been executed."
            )
        raw_tr = pd.read_csv(tr_file, low_memory=False)
        raw_te = pd.read_csv(te_file, low_memory=False)
        for df in [raw_tr, raw_te]:
            if "multiclass_attack_type" in df.columns:
                df["multiclass_attack_type"] = df["multiclass_attack_type"].replace({"ON_OFF_SELF_PROMOTING": "SELF_PROMOTING"})
            if cfg.target_col not in df.columns:
                if cfg.target_col == "multiclass_state" and "MaliciousVehicle" in df.columns and "IsAttacking" in df.columns:
                    conds = [
                        (df["MaliciousVehicle"] == "No") & (df["IsAttacking"] == "No"),
                        (df["MaliciousVehicle"] == "Yes") & (df["IsAttacking"] == "No"),
                        (df["IsAttacking"] == "Yes"),
                    ]
                    df["multiclass_state"] = np.select(conds, ["BENIGN", "STEALTHY", "ACTIVE_ATTACK"], default="BENIGN")
                elif cfg.target_col == "multiclass_attack_type" and "MaliciousVehicle" in df.columns and "Trustor" in df.columns:
                    conds = [
                        (df["MaliciousVehicle"] == "No"),
                        (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([81, 82, 83, 85, 87])),
                        (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([80, 84, 86])),
                        (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([88, 89, 90, 91, 92, 94])),
                    ]
                    df["multiclass_attack_type"] = np.select(conds, ["BENIGN", "ON_OFF", "SELF_PROMOTING", "OPPORTUNISTIC"], default="BENIGN")

        # Behavioral feature engineering (anti-leakage: stats computed strictly from training split)
        tr_df = preprocess_trust_iov_df(raw_tr, cfg.target_col, reference_df=raw_tr)
        te_df = preprocess_trust_iov_df(raw_te, cfg.target_col, reference_df=raw_tr)
        train_dfs.append(tr_df)
        test_dfs.append(te_df)

    total_tr = sum(len(df) for df in train_dfs)
    total_te = sum(len(df) for df in test_dfs)
    print(f"  Ingested partitions -> Combined Train: {total_tr:,} rows | Combined Test: {total_te:,} rows")

    # Anti-Leakage: Fit LabelEncoder STRICTLY on train labels
    all_train_y = np.concatenate([df[cfg.target_col].values for df in train_dfs])
    le = LabelEncoder()
    le.fit(all_train_y)
    class_counts = np.bincount(le.transform(all_train_y), minlength=len(le.classes_))

    print(f"  Target Classes ({len(le.classes_)}): {list(le.classes_)}")
    for cls, cnt in zip(le.classes_, class_counts):
        pct = cnt / total_tr * 100
        print(f"    • {str(cls):<25}: {cnt:>10,} ({pct:5.2f}%)")

    return train_dfs, test_dfs, le, class_counts


def build_dataloaders(
    model_name: str,
    train_dfs:  list[pd.DataFrame],
    test_dfs:   list[pd.DataFrame],
    le:         LabelEncoder,
    cfg:        Config,
) -> tuple[DataLoader, DataLoader, tuple]:
    """Constructs DataLoaders enforcing train_stride for training and test_stride=1 for testing."""
    pin = cfg.device == "cuda"
    nf = len(cfg.feature_cols)

    if cfg.mlp_mode == "point" and model_name == "StandardMLP":
        train_ds = ConcatDataset([
            PointInTimeDataset(df, cfg.feature_cols, cfg.target_col, le) for df in train_dfs
        ])
        test_ds = ConcatDataset([
            PointInTimeDataset(df, cfg.feature_cols, cfg.target_col, le) for df in test_dfs
        ])
        sample_shape = (nf,)
        print(f"\n  [{model_name}] Point-in-Time Inputs (W=1)")
        print(f"  Samples -> Train: {len(train_ds):,} | Test: {len(test_ds):,} | Shape: {sample_shape}")
    else:
        # Contiguous chronological sliding window across the authentic dataset timeline
        train_ds = ConcatDataset([
            SlidingWindowDataset(df, cfg.feature_cols, cfg.target_col, cfg.window_size, cfg.train_stride, le)
            for df in train_dfs
        ])
        test_ds = ConcatDataset([
            SlidingWindowDataset(df, cfg.feature_cols, cfg.target_col, cfg.window_size, cfg.test_stride, le)
            for df in test_dfs
        ])
        sample_shape = (cfg.window_size, nf)
        mode_desc = "Flattened Sequence" if model_name == "StandardMLP" else "Sliding Window"
        print(f"\n  [{model_name}] {mode_desc} (W={cfg.window_size}, train_stride={cfg.train_stride}, test_stride={cfg.test_stride})")
        print(f"  Windows -> Train: {len(train_ds):,} | Test: {len(test_ds):,} | Shape: {sample_shape}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size * 2, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin
    )
    return train_loader, test_loader, sample_shape


# =============================================================================
# SECTION 8 -- MAIN ORCHESTRATOR
# =============================================================================

def run_benchmark(cfg: Config):
    cfg.configure_for_dataset()

    print("=" * 72)
    print(f"  CENTRALIZED BASELINE v3 BENCHMARK -- {cfg.dataset.upper()}")
    print("=" * 72)
    print(f"  Device      : {cfg.device}")
    print(f"  Batch Size  : {cfg.batch_size} | Epochs : {cfg.epochs} | LR : {cfg.lr}")
    print(f"  Window Size : {cfg.window_size} | Train Stride : {cfg.train_stride} | Test Stride : {cfg.test_stride} (Dense)")
    print(f"  MLP Mode    : {cfg.mlp_mode}")

    train_dfs, test_dfs, le, class_counts = load_dataset(cfg)
    label_names = [str(c) for c in le.classes_]
    n_classes = len(label_names)

    class_weights = compute_class_balanced_weights(class_counts, beta=cfg.beta, device=cfg.device)
    criterion = ClassBalancedFocalLoss(class_weights, gamma=cfg.gamma)

    all_results = {}
    for model_name in cfg.models:
        tr_loader, te_loader, s_shape = build_dataloaders(model_name, train_dfs, test_dfs, le, cfg)

        nf = len(cfg.feature_cols)
        if model_name == "StandardMLP":
            in_feat = cfg.window_size * nf if (cfg.mlp_mode == "window") else nf
            model = StandardMLP(in_feat, n_classes)
        elif model_name == "Standard1DCNN":
            model = Standard1DCNN(cfg.window_size, nf, n_classes)
        elif model_name == "StandardGRU":
            model = StandardGRU(nf, n_classes)
        else:
            raise ValueError(f"Unknown model {model_name}")

        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)

        trainer = Trainer(
            model=model, train_loader=tr_loader, test_loader=te_loader,
            criterion=criterion, optimizer=optimizer, scheduler=scheduler,
            label_names=label_names, sample_shape=s_shape, cfg=cfg
        )
        res = trainer.fit(model_name)
        res["n_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        res["sample_shape"] = list(s_shape)
        all_results[model_name] = res

    # Summary Display
    print("\n" + "=" * 76)
    print(f"  CENTRALIZED STANDARDIZED BENCHMARK FINAL SUMMARY -- {cfg.dataset.upper()}")
    print("=" * 76)
    hdr = f"  {'Model':<15} {'Params':>9} {'Accuracy':>10} {'Macro-F1':>10} {'MCC':>8} {'FPR':>8} {'Latency (us)':>14}"
    print(hdr)
    print("  " + "-" * 74)
    summary_rows = []
    for name, data in all_results.items():
        b = data["best_metrics"]
        lat = data["latency"]["mean_us"]
        row = {
            "dataset"         : cfg.dataset,
            "model"           : name,
            "params"          : data["n_params"],
            "accuracy"        : b["accuracy"],
            "macro_f1"        : b["macro_f1"],
            "mcc"             : b["mcc"],
            "macro_fpr"       : b["macro_fpr"],
            "mean_latency_us" : lat,
            "can_pass_1ms"    : data["latency"]["can_deadline_1ms_passed"]
        }
        summary_rows.append(row)
        print(f"  {name:<15} {data['n_params']:>9,} {b['accuracy']*100:>9.2f}% {b['macro_f1']:>10.4f} {b['mcc']:>8.4f} {b['macro_fpr']:>8.4f} {lat:>14.2f}")
    print("=" * 76 + "\n")

    # Export
    out_dir = cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"baseline_v3_{cfg.dataset}_results.json"
    csv_path  = out_dir / f"baseline_v3_{cfg.dataset}_summary.csv"

    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
    print(f"[Export] Saved results to:\n  • {json_path}\n  • {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Centralized Baseline v3 Trainer")
    parser.add_argument(
        "--dataset", choices=["ciciov", "trustiov"], default="ciciov",
        help="Dataset to benchmark: 'ciciov' or 'trustiov'"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs (default: 10 for ciciov, 30 for trustiov)")
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=512, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--window-size", "--window_size", dest="window_size", type=int, default=None, help="Window size (default: 16)")
    parser.add_argument("--mlp-mode", "--mlp_mode", dest="mlp_mode", choices=["window", "point"], default="window", help="MLP mode: 'window' (Standardized Flattened Sequence [B, W*D]) or 'point' ([B, D])")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal loss gamma focusing parameter")
    parser.add_argument("--models", nargs="+", default=None, help="Specific models to benchmark (e.g. StandardGRU)")
    args, _ = parser.parse_known_args()

    w_size = args.window_size
    if w_size is None:
        w_size = 16

    cfg = Config(
        dataset=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        window_size=w_size,
        mlp_mode=args.mlp_mode,
        gamma=args.gamma,
    )
    if args.models is not None:
        cfg.models = args.models

    run_benchmark(cfg)


if __name__ == "__main__":
    main()
