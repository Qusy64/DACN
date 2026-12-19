"""
=============================================================================
Step 2: Federated Learning Simulator (FedAvg + Canonical Focal Loss)
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN Bus) & Trust-IoV (Inter-Vehicle V2X)
=============================================================================
Updates:
    1. Supports K=10 and K=100 clients seamlessly.
    2. Default Non-IID Dirichlet modes: alpha in {0.5, 0.1, 0.01}.
    3. Per-Round Model Checkpointing: Saves round_01.pt..round_R.pt and best_model.pt
       for weight trajectory inspection, verification, and Gate M4 Continual Learning.
    4. Namespaced outputs: federated_results/{dataset}/k{clients}/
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
from sklearn.metrics import classification_report, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset


# =============================================================================
# 1. CANONICAL STANDARDIZED MODEL ARCHITECTURES
# =============================================================================

class StandardMLP(nn.Module):
    """Standardized Multi-Layer Perceptron (Parameter budget ~134k, identical to centralized baseline)."""
    def __init__(self, in_features: int = 128, n_classes: int = 6, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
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

            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Standard1DCNN(nn.Module):
    """Standardized 1-D CNN (~160k params)."""
    def __init__(self, window_size: int = 16, n_features: int = 8, n_classes: int = 6, dropout: float = 0.3):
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
    """Standardized 2-Layer Canonical GRU with Dual Pooling (~147k params)."""
    def __init__(
        self,
        n_features: int = 8,
        n_classes: int = 6,
        hidden_dim: int = 112,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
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
# 2. CLASS-BALANCED FOCAL LOSS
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


# =============================================================================
# 3. AUTOMOTIVE METRICS & CONFUSION MATRIX
# =============================================================================

def compute_automotive_metrics(y_true: np.ndarray, y_pred: np.ndarray, label_names: list[str]) -> dict:
    true_labels = np.array(y_true, dtype=int)
    preds = np.array(y_pred, dtype=int)
    num_classes = len(label_names)
    labels_idx = list(range(num_classes))

    cm = confusion_matrix(true_labels, preds, labels=labels_idx)
    report_dict = classification_report(
        true_labels, preds, labels=labels_idx, target_names=label_names, output_dict=True, zero_division=0
    )
    report_str = classification_report(
        true_labels, preds, labels=labels_idx, target_names=label_names, digits=4, zero_division=0
    )

    total_samples = float(cm.sum())
    micro_prec = precision_score(true_labels, preds, average="micro", zero_division=0)
    micro_rec  = recall_score(true_labels, preds, average="micro", zero_division=0)
    micro_f1   = f1_score(true_labels, preds, average="micro", zero_division=0)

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
        "macro_precision"    : float(report_dict["macro avg"]["precision"]),
        "macro_recall"       : float(report_dict["macro avg"]["recall"]),
        "macro_f1"           : float(report_dict["macro avg"]["f1-score"]),
        "micro_precision"    : float(micro_prec),
        "micro_recall"       : float(micro_rec),
        "micro_f1"           : float(micro_f1),
        "weighted_precision" : float(report_dict["weighted avg"]["precision"]),
        "weighted_recall"    : float(report_dict["weighted avg"]["recall"]),
        "weighted_f1"        : float(report_dict["weighted avg"]["f1-score"]),
        "macro_fpr"          : float(np.mean(fpr_list)),
        "macro_fnr"          : float(np.mean(fnr_list)),
        "per_class"          : per_class,
        "confusion_matrix"   : cm.tolist(),
        "report_str"         : report_str,
    }


def print_confusion_matrix(cm: np.ndarray, label_names: list[str]) -> None:
    short = [n[:10] for n in label_names]
    header = f"{'':>15}" + "".join(f"{s:>12}" for s in short)
    print(f"\nCONFUSION MATRIX:\n")
    print(header)
    for i, row in enumerate(cm):
        cells = "".join(f"{int(v):>12,}" for v in row)
        print(f"{short[i]:>15} {cells}")
    print()


# =============================================================================
# 4. FEATURE ENGINEERING & PATH RESOLUTION
# =============================================================================

def preprocess_trust_iov_df(df: pd.DataFrame, reference_df: pd.DataFrame = None) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    stats_source = reference_df if reference_df is not None else df

    trust_cols = [
        "Experience of Interaction",
        "Frequency of Interaction",
        "Timeliness of Interaction",
        "Quality of Received Message",
    ]
    for col in trust_cols:
        if col in df.columns:
            df[col] = df[col].astype(np.float32)

    if "Total Trust" in df.columns:
        df["Total Trust"] = df["Total Trust"].astype(np.float32)
    else:
        df["Total Trust"] = df[trust_cols].mean(axis=1).astype(np.float32)

    if "Trustee" in df.columns and "Total Trust" in df.columns:
        peer_means = stats_source.groupby("Trustee")["Total Trust"].mean().to_dict()
        global_mean = float(stats_source["Total Trust"].mean())
        target_means = df["Trustee"].map(peer_means).fillna(global_mean).values
        df["Consensus_Discrepancy"] = np.abs(df["Total Trust"].values - target_means).astype(np.float32)
    else:
        df["Consensus_Discrepancy"] = 0.0

    if "Trustor" in df.columns and "Trustee" in df.columns and "Total Trust" in df.columns:
        pair_lookup = stats_source.groupby(["Trustor", "Trustee"])["Total Trust"].mean().to_dict()
        reverse_pairs = list(zip(df["Trustee"].values, df["Trustor"].values))
        tt_vals = df["Total Trust"].values
        recip_vals = np.array([pair_lookup.get(p, tt) for p, tt in zip(reverse_pairs, tt_vals)], dtype=np.float32)
        df["Reciprocal_Praise"] = np.clip(tt_vals * recip_vals, 0.0, 1.0).astype(np.float32)
    else:
        df["Reciprocal_Praise"] = 0.0

    return df


def resolve_paths(dataset: str, num_clients: int = 10) -> tuple[Path, Path, Path, Path]:
    tr_name = "ciciov2024_train.csv" if dataset == "ciciov" else "trust_iov_train.csv"
    te_name = "ciciov2024_test.csv" if dataset == "ciciov" else "trust_iov_test.csv"

    kaggle_proc = Path("/kaggle/working/processed/")
    kaggle_input = Path("/kaggle/input/")
    local_proc = Path("data/processed/")

    tr_file, te_file = None, None
    if (kaggle_proc / tr_name).exists() and (kaggle_proc / te_name).exists():
        tr_file, te_file = kaggle_proc / tr_name, kaggle_proc / te_name
    elif kaggle_input.exists():
        tr_matches = list(kaggle_input.glob(f"**/{tr_name}"))
        te_matches = list(kaggle_input.glob(f"**/{te_name}"))
        if tr_matches and te_matches:
            tr_file, te_file = tr_matches[0], te_matches[0]
    elif (local_proc / tr_name).exists() and (local_proc / te_name).exists():
        tr_file, te_file = local_proc / tr_name, local_proc / te_name

    # Check for client-namespaced partition directory
    part_dir = Path(f"/kaggle/working/federated_partitions/{dataset}/k{num_clients}/")
    if not part_dir.exists():
        local_part = Path(f"reports/partitions/{dataset}/k{num_clients}/")
        legacy_part = Path(f"/kaggle/working/federated_partitions/{dataset}/")
        if local_part.exists():
            part_dir = local_part
        elif legacy_part.exists():
            part_dir = legacy_part

    out_dir = Path(f"/kaggle/working/federated_results/{dataset}/k{num_clients}/")
    if not Path("/kaggle/working/").exists():
        out_dir = Path(f"reports/federated_results/{dataset}/k{num_clients}/")

    return tr_file, te_file, part_dir, out_dir


# =============================================================================
# 5. SLIDING WINDOW DATASET
# =============================================================================

class SlidingWindowDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_cols: list, target_col: str, window_size: int, stride: int, label_encoder: LabelEncoder):
        self.window_size = window_size
        self.X = df[feature_cols].values.astype(np.float32)
        if target_col in df.columns:
            vals = df[target_col].values
            if np.issubdtype(vals.dtype, np.integer) or vals.dtype in (np.int64, np.int32, int):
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
        s = self.starts[idx]
        e = s + self.window_size
        x = torch.from_numpy(self.X[s:e])
        y = torch.tensor(self.y[e - 1], dtype=torch.long)
        return x, y


# =============================================================================
# 6. CLIENT & SERVER
# =============================================================================

class Client:
    def __init__(self, client_id: int, dataset: Dataset, batch_size: int, device: str, lr: float = 1e-3):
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
            return {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0.0

        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)

        total_loss, total_steps = 0.0, 0
        for _ in range(local_epochs):
            for x, y in self.loader:
                if x.size(0) <= 1:
                    continue

                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                preds = model(x)
                loss = criterion(preds, y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item()
                total_steps += 1

        avg_loss = total_loss / max(1, total_steps)
        updated_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        return updated_state, avg_loss


class Server:
    def __init__(self, global_model: nn.Module, test_dataset: Dataset, class_names: list[str], batch_size: int, device: str):
        self.global_model = global_model
        self.class_names = class_names
        self.device = device
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False, drop_last=False, pin_memory=(device == "cuda"))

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
    def evaluate(self, criterion: nn.Module) -> dict:
        self.global_model.eval()
        self.global_model.to(self.device)

        total_loss, total_steps = 0.0, 0
        all_preds, all_targets = [], []

        for x, y in self.test_loader:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            logits = self.global_model(x)
            loss = criterion(logits, y)

            total_loss += loss.item()
            total_steps += 1
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y.cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)

        m = compute_automotive_metrics(y_true, y_pred, self.class_names)
        m["loss"] = float(total_loss / max(1, total_steps))
        return m


# =============================================================================
# 7. MODEL BUILDER & EXPERIMENT RUNNER
# =============================================================================

def build_model(model_name: str, window_size: int, n_features: int, n_classes: int) -> nn.Module:
    if model_name == "StandardMLP":
        return StandardMLP(in_features=window_size * n_features, n_classes=n_classes)
    elif model_name == "Standard1DCNN":
        return Standard1DCNN(window_size=window_size, n_features=n_features, n_classes=n_classes)
    elif model_name == "StandardGRU":
        return StandardGRU(n_features=n_features, n_classes=n_classes, hidden_dim=112, num_layers=2)
    raise ValueError(f"Unknown model: {model_name}")


def run_fedavg_simulation(
    mode: str,
    model_name: str,
    train_df: pd.DataFrame,
    test_dataset: Dataset,
    partition_dir: Path,
    feature_cols: list,
    class_col: str,
    class_names: list[str],
    le: LabelEncoder,
    criterion: nn.Module,
    window_size: int = 16,
    train_stride: int = 4,
    rounds: int = 10,
    local_epochs: int = 1,
    batch_size: int = 512,
    lr: float = 1e-3,
    device: str = "cuda",
    seed: int = 42,
    dataset_name: str = "ciciov",
    out_dir: Path = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("\n" + "=" * 80)
    print(f"  RUNNING FEDAVG SIMULATION: {model_name.upper()} on {mode.upper()}")
    print(f"  Rounds: {rounds} | Local Epochs: {local_epochs} | Batch Size: {batch_size}")
    print(f"  Window Size: {window_size} | Train Stride: {train_stride} | Device: {device}")
    print("=" * 80)

    json_path = partition_dir / f"client_indices_{mode}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Partition file not found: {json_path}")

    with open(json_path, "r") as f:
        client_indices_raw = json.load(f)
    client_indices = {int(k): v for k, v in client_indices_raw.items()}
    num_clients = len(client_indices)

    # Dedicated checkpoint directory for this run
    ckpt_dir = out_dir / "checkpoints" / model_name / f"{mode}_k{num_clients}" if out_dir else Path(f"checkpoints/{model_name}/{mode}_k{num_clients}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    clients = []
    total_tr_windows = 0
    for client_id in range(num_clients):
        c_idxs = sorted(client_indices[client_id])
        df_client = train_df.iloc[c_idxs].reset_index(drop=True)
        c_ds = SlidingWindowDataset(df_client, feature_cols, class_col, window_size, train_stride, le)
        total_tr_windows += len(c_ds)
        client = Client(client_id=client_id, dataset=c_ds, batch_size=batch_size, device=device, lr=lr)
        clients.append(client)

    print(f"  Active Clients: {num_clients} | Total Train Windows: {total_tr_windows:,} | Test Windows: {len(test_dataset):,}")

    global_model = build_model(model_name, window_size, len(feature_cols), len(class_names)).to(device)
    server = Server(global_model, test_dataset, class_names, batch_size, device)

    best_macro_f1 = -1.0
    best_model_state = None
    best_round_idx = 1
    round_history = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        client_updates = []
        client_losses = []
        global_state = server.global_model.state_dict()

        for client in clients:
            local_model = build_model(model_name, window_size, len(feature_cols), len(class_names)).to(device)
            local_model.load_state_dict(global_state)
            c_state, c_loss = client.train(local_model, criterion, local_epochs=local_epochs)
            client_updates.append((c_state, client.num_samples))
            client_losses.append(c_loss)

        server.aggregate(client_updates)
        eval_metrics = server.evaluate(criterion)
        elapsed = time.time() - t0

        avg_loss = float(np.mean(client_losses)) if client_losses else 0.0
        eval_metrics["round"] = r
        eval_metrics["train_loss"] = avg_loss
        eval_metrics["elapsed_s"] = elapsed
        round_history.append(eval_metrics)

        # 1. Save per-round checkpoint
        round_ckpt_path = ckpt_dir / f"round_{r:02d}.pt"
        torch.save({
            "round": r,
            "model_name": model_name,
            "dataset": dataset_name,
            "mode": mode,
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "eval_metrics": eval_metrics,
            "class_names": class_names,
        }, round_ckpt_path)

        # 2. Track best model weights
        if eval_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = eval_metrics["macro_f1"]
            best_model_state = {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()}
            best_round_idx = r

        print(
            f"  Round {r:>2}/{rounds} | "
            f"Train Loss: {avg_loss:.4f} | "
            f"Test Loss: {eval_metrics['loss']:.4f} | "
            f"Macro-F1: {eval_metrics['macro_f1']:.4f} | "
            f"Micro-F1: {eval_metrics['micro_f1']:.4f} | "
            f"Acc: {eval_metrics['accuracy']:.4f} | "
            f"MCC: {eval_metrics['mcc']:.4f} | "
            f"Time: {elapsed:.2f}s"
        )

    best_round = max(round_history, key=lambda x: x["macro_f1"])

    # 3. Save best checkpoint
    best_ckpt_path = ckpt_dir / "best_model.pt"
    torch.save({
        "round": best_round["round"],
        "model_name": model_name,
        "dataset": dataset_name,
        "mode": mode,
        "num_clients": num_clients,
        "model_state_dict": best_model_state,
        "best_metrics": best_round,
        "class_names": class_names,
    }, best_ckpt_path)
    print(f"\n  [Saved Best Checkpoint] -> {best_ckpt_path}")
    print(f"  [Saved Per-Round Checkpoints] -> {ckpt_dir}/round_01.pt .. round_{rounds:02d}.pt")

    print("\n" + "-" * 70)
    print(f"  [{model_name} - {mode.upper()} (K={num_clients})] BEST EVALUATION REPORT (Round {best_round['round']}):")
    print("-" * 70)
    print(best_round["report_str"])
    print(f"  Averages Summary:")
    print(f"    • Accuracy     : {best_round['accuracy']:.4f}")
    print(f"    • Micro Avg    : Precision={best_round['micro_precision']:.4f} | Recall={best_round['micro_recall']:.4f} | F1={best_round['micro_f1']:.4f}")
    print(f"    • Macro Avg    : Precision={best_round['macro_precision']:.4f} | Recall={best_round['macro_recall']:.4f} | F1={best_round['macro_f1']:.4f}")
    print(f"    • Weighted Avg : Precision={best_round['weighted_precision']:.4f} | Recall={best_round['weighted_recall']:.4f} | F1={best_round['weighted_f1']:.4f}")
    print(f"    • MCC          : {best_round['mcc']:.4f} | Macro FPR: {best_round['macro_fpr']:.4f}")
    print_confusion_matrix(np.array(best_round["confusion_matrix"]), class_names)

    return {
        "mode": mode,
        "model": model_name,
        "num_clients": num_clients,
        "round_history": round_history,
        "final_metrics": round_history[-1],
        "best_metrics": best_round,
    }


def plot_macro_f1_curve(
    results: dict,
    model_name: str,
    dataset_name: str,
    centralized_f1: float,
    save_path: str,
    num_clients: int = 10,
):
    color_map = {
        "dirichlet_alpha_0.5": (f"Dirichlet \u03b1=0.5 (K={num_clients})", "#9467bd", "D"),
        "dirichlet_alpha_0.1": (f"Dirichlet \u03b1=0.1 (K={num_clients})", "#d62728", "X"),
        "dirichlet_alpha_0.01": (f"Dirichlet \u03b1=0.01 (K={num_clients})", "#e7298a", "P"),
        "iid": (f"IID (K={num_clients})", "#1f77b4", "o"),
        "dirichlet_alpha_1.0": (f"Dirichlet \u03b1=1.0 (K={num_clients})", "#ff7f0e", "^"),
    }

    order = [("Centralized (Upper Bound)", centralized_f1, "#2ca02c", "s")]
    for mode, res in results.items():
        if mode in color_map:
            label, color, marker = color_map[mode]
            order.append((label, res["best_metrics"]["macro_f1"], color, marker))
        else:
            order.append((mode, res["best_metrics"]["macro_f1"], "#1f77b4", "o"))

    labels = [item[0] for item in order]
    f1_scores = [item[1] for item in order]
    colors = [item[2] for item in order]
    markers = [item[3] for item in order]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    x_pos = np.arange(len(labels))

    ax.plot(x_pos, f1_scores, color="#333333", linestyle="--", linewidth=1.5, zorder=2)
    for i in range(len(labels)):
        ax.scatter(x_pos[i], f1_scores[i], color=colors[i], marker=markers[i], s=120, zorder=3, label=labels[i])
        ax.annotate(f"{f1_scores[i]:.4f}", (x_pos[i], f1_scores[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold", fontsize=10)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=10, fontweight="semibold")
    ax.set_ylabel("Global Test Macro-F1", fontsize=12, fontweight="bold")
    ax.set_title(f"FedAvg Macro-F1 vs. Non-IID Skew ({dataset_name.upper()} — {model_name}, K={num_clients})", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylim(min(f1_scores) - 0.05, 1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.axhline(centralized_f1, color="#2ca02c", linestyle=":", linewidth=1.2, alpha=0.8)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  [Saved Plot] -> {save_path}")


# =============================================================================
# 8. MAIN ORCHESTRATION PIPELINE
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="FedAvg Benchmark Simulator")
    parser.add_argument("--dataset", choices=["ciciov", "trustiov"], default="ciciov")
    parser.add_argument("--model", type=str, default="StandardMLP", choices=["StandardMLP", "Standard1DCNN", "StandardGRU"])
    parser.add_argument("--clients", type=int, default=10, help="Number of clients: 10 or 100 (default: 10)")
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--train_stride", type=int, default=None)
    parser.add_argument("--test_stride", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--modes", nargs="+", default=["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    default_rounds = 10 if args.dataset == "ciciov" else 30
    rounds = args.rounds if args.rounds is not None else default_rounds

    default_stride = 4 if args.dataset == "ciciov" else 2
    train_stride = args.train_stride if args.train_stride is not None else default_stride

    tr_file, te_file, part_dir, out_dir = resolve_paths(dataset=args.dataset, num_clients=args.clients)
    if tr_file is None or te_file is None or not tr_file.exists() or not te_file.exists():
        print(f"[Error] Datasets not found at: {tr_file} or {te_file}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"  FEDERATED LEARNING BENCHMARK ({args.dataset.upper()} - {args.model.upper()} - K={args.clients})")
    print(f"  Window Size: {args.window_size} | Train Stride: {train_stride} | Device: {args.device} | Rounds: {rounds}")
    print(f"  Partition Dir: {part_dir}")
    print(f"  Results Dir  : {out_dir}")
    print("=" * 80)

    raw_tr = pd.read_csv(tr_file, low_memory=False)
    raw_te = pd.read_csv(te_file, low_memory=False)

    if args.dataset == "ciciov":
        feature_cols = [f"DATA_{i}" for i in range(8)]
        target_col = "specific_class" if "specific_class" in raw_tr.columns else "label"
        train_df = raw_tr
        test_df = raw_te
        centralized_f1 = 1.0000
    else:  # trustiov
        target_col = "multiclass_attack_type"
        for df in [raw_tr, raw_te]:
            if target_col in df.columns:
                df[target_col] = df[target_col].astype(str).str.strip().replace({
                    "ON_OFF_SELF_PROMOTING": "SELF_PROMOTING",
                    "SELF_PROMO": "SELF_PROMOTING"
                })
            else:
                conds = [
                    (df["MaliciousVehicle"].astype(str).str.strip() == "No"),
                    (df["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (df["Trustor"].isin([81, 82, 83, 85, 87])),
                    (df["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (df["Trustor"].isin([80, 84, 86])),
                    (df["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (df["Trustor"].isin([88, 89, 90, 91, 92, 94])),
                ]
                df[target_col] = np.select(conds, ["BENIGN", "ON_OFF", "SELF_PROMOTING", "OPPORTUNISTIC"], default="BENIGN")

        train_df = preprocess_trust_iov_df(raw_tr, reference_df=raw_tr)
        test_df = preprocess_trust_iov_df(raw_te, reference_df=raw_tr)

        feature_cols = [
            "Experience of Interaction",
            "Frequency of Interaction",
            "Timeliness of Interaction",
            "Quality of Received Message",
            "Total Trust",
            "Reciprocal_Praise",
            "Consensus_Discrepancy",
        ]
        centralized_f1 = 0.9264

    if args.dataset == "trustiov":
        class_names = ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]
    else:
        class_names = sorted(train_df[target_col].unique().tolist())
    le = LabelEncoder()
    le.fit(class_names)
    train_labels = le.transform(train_df[target_col].values)

    # Build Global Evaluation Test Set
    if args.dataset == "ciciov":
        session_te_files = sorted(list(tr_file.parent.glob("cic_iov2024_test_*.csv")))
        if len(session_te_files) == 6:
            test_dfs = [pd.read_csv(f, low_memory=False) for f in session_te_files]
            test_dataset = ConcatDataset([
                SlidingWindowDataset(df, feature_cols, target_col, args.window_size, args.test_stride, le)
                for df in test_dfs
            ])
        else:
            test_dataset = SlidingWindowDataset(test_df, feature_cols, target_col, args.window_size, args.test_stride, le)
    else:
        test_dataset = SlidingWindowDataset(test_df, feature_cols, target_col, args.window_size, args.test_stride, le)

    print(f"  Total Test Windows: {len(test_dataset):,} (Dense evaluation)\n")

    # Canonical Class-Balanced Focal Loss
    class_counts = np.bincount(train_labels, minlength=len(class_names))
    class_weights = compute_class_balanced_weights(class_counts, device=args.device)
    criterion = ClassBalancedFocalLoss(class_weights=class_weights, gamma=2.0)

    results = {}
    for mode in args.modes:
        res = run_fedavg_simulation(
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
            device=args.device,
            seed=args.seed,
            dataset_name=args.dataset,
            out_dir=out_dir,
        )
        results[mode] = res

    # Summary Table
    print("\n" + "#" * 95)
    print(f"  FINAL BENCHMARK SUMMARY: {args.dataset.upper()} — {args.model.upper()} (K={args.clients}, FEDAVG vs NON-IID SKEW)")
    print("#" * 95)
    header = f"  {'Configuration':<25} {'Accuracy':>10} {'Macro-F1':>10} {'Micro-F1':>10} {'Weighted-F1':>12} {'MCC':>8} {'Round':>6}"
    print(header)
    print("  " + "-" * 93)
    cent_acc = "100.00%" if args.dataset == "ciciov" else "98.57%"
    print(f"  {'Centralized Upper Bound':<25} {cent_acc:>10} {centralized_f1:>10.4f} {'-':>10} {'-':>12} {'-':>8} {'N/A':>6}")
    for mode in args.modes:
        b = results[mode]["best_metrics"]
        print(f"  {mode:<25} {b['accuracy']*100:>9.2f}% {b['macro_f1']:>10.4f} {b['micro_f1']:>10.4f} {b['weighted_f1']:>12.4f} {b['mcc']:>8.4f} {b['round']:>6}")
    print("#" * 95 + "\n")

    tag = args.model.lower()
    curve_path = out_dir / f"macro_f1_vs_alpha_{tag}_k{args.clients}.png"
    plot_macro_f1_curve(results, model_name=args.model, dataset_name=args.dataset, centralized_f1=centralized_f1, save_path=str(curve_path), num_clients=args.clients)

    summary_json_path = out_dir / f"fedavg_benchmark_results_{tag}_k{args.clients}.json"
    with open(summary_json_path, "w") as f:
        summary_to_save = {
            m: {
                "dataset": args.dataset,
                "model": args.model,
                "num_clients": args.clients,
                "final_macro_f1": results[m]["final_metrics"]["macro_f1"],
                "best_macro_f1": results[m]["best_metrics"]["macro_f1"],
                "best_accuracy": results[m]["best_metrics"]["accuracy"],
                "best_micro_f1": results[m]["best_metrics"]["micro_f1"],
                "best_weighted_f1": results[m]["best_metrics"]["weighted_f1"],
                "best_mcc": results[m]["best_metrics"]["mcc"],
                "best_round": results[m]["best_metrics"]["round"],
                "final_metrics": results[m]["final_metrics"],
                "best_metrics": results[m]["best_metrics"],
                "round_history": results[m]["round_history"],
                "per_class": results[m]["best_metrics"]["per_class"],
                "confusion_matrix": results[m]["best_metrics"]["confusion_matrix"],
            }
            for m in args.modes
        }
        json.dump(summary_to_save, f, indent=2)
    print(f"  [Saved Summary JSON] -> {summary_json_path}")


if __name__ == "__main__":
    main()
