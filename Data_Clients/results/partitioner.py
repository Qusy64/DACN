"""
Federated Data Partitioner — Client-Wise Dirichlet (0 Empty Clients Guaranteed)
"""
import argparse
import json
import os
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def resolve_data_paths(dataset: str = "ciciov", num_clients: int = 10) -> tuple[Path, Path]:
    target_filename = "ciciov2024_train.csv" if dataset == "ciciov" else "trust_iov_train.csv"
    part_subpath = f"federated_partitions/{dataset}/k{num_clients}/"
    kaggle_proc = Path("/kaggle/working/processed/")
    kaggle_input = Path("/kaggle/input/")
    local_proc = Path("data/processed/")

    if (kaggle_proc / target_filename).exists():
        return kaggle_proc / target_filename, Path("/kaggle/working/") / part_subpath
    if kaggle_input.exists():
        matches = list(kaggle_input.glob(f"**/{target_filename}"))
        if matches:
            return matches[0], Path("/kaggle/working/") / part_subpath
    return local_proc / target_filename, Path("reports/") / part_subpath


def load_dataset_and_labels(csv_path: Path, dataset: str = "ciciov") -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    df = pd.read_csv(csv_path, low_memory=False)
    if dataset == "ciciov":
        target_col = "specific_class" if "specific_class" in df.columns else "label"
        class_names = sorted(df[target_col].unique().tolist())
    else:
        target_col = "multiclass_attack_type"
        if target_col in df.columns:
            df[target_col] = df[target_col].replace({"ON_OFF_SELF_PROMOTING": "SELF_PROMOTING"})
        else:
            conds = [
                (df["MaliciousVehicle"] == "No"),
                (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([81, 82, 83, 85, 87])),
                (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([80, 84, 86])),
                (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([88, 89, 90, 91, 92, 94])),
            ]
            df[target_col] = np.select(conds, ["BENIGN", "ON_OFF", "SELF_PROMOTING", "OPPORTUNISTIC"], default="BENIGN")
        class_names = ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]
        present_classes = sorted(df[target_col].unique().tolist())
        class_names = [c for c in class_names if c in present_classes]

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    labels = df[target_col].map(class_to_idx).values
    return df, labels, class_names


def partition_clientwise_dirichlet(
    labels: np.ndarray, class_names: list[str], num_clients: int = 10,
    alpha: float = 0.5, window_size: int = 16, seed: int = 42,
) -> dict[int, list[int]]:
    rng = np.random.default_rng(seed)
    K = num_clients
    C = len(class_names)
    N = len(labels)

    # 1. Client preferences q_k ~ Dir(alpha * 1_C)
    client_prefs = rng.dirichlet(alpha=np.full(C, alpha), size=K)
    class_alloc = client_prefs.T.copy()
    col_sums = np.maximum(class_alloc.sum(axis=1, keepdims=True), 1e-300)
    class_alloc /= col_sums
    # 2. Shuffle per class
    class_indices = {}
    for c in range(C):
        idx = np.where(labels == c)[0].copy()
        rng.shuffle(idx)
        class_indices[c] = idx

    # 3. Largest remainder allocation
    client_idx_lists = {k: [] for k in range(K)}
    for c in range(C):
        N_c = len(class_indices[c])
        if N_c == 0:
            continue
        props = class_alloc[c]
        raw = props * N_c
        floors = np.floor(raw).astype(np.int64)
        remainder = N_c - floors.sum()
        if remainder > 0:
            fractional = raw - floors + rng.uniform(0, 1e-12, size=K)
            winners = np.argsort(-fractional)[:remainder]
            floors[winners] += 1
        offset = 0
        for k in range(K):
            count = floors[k]
            if count > 0:
                client_idx_lists[k].extend(class_indices[c][offset : offset + count].tolist())
                offset += count

    # 4. Strict chronological order
    for k in range(K):
        client_idx_lists[k].sort()

    # 5. Sliding window safety net (>= window_size)
    for _ in range(1000):
        deficit = {k: window_size - len(v) for k, v in client_idx_lists.items() if len(v) < window_size}
        if not deficit:
            break
        donor_id = max(client_idx_lists, key=lambda k: len(client_idx_lists[k]))
        donor_surplus = len(client_idx_lists[donor_id]) - window_size
        if donor_surplus <= 0:
            break
        worst_client = max(deficit, key=deficit.get)
        transfer_count = min(deficit[worst_client], donor_surplus)
        transferred = client_idx_lists[donor_id][-transfer_count:]
        client_idx_lists[donor_id] = client_idx_lists[donor_id][:-transfer_count]
        client_idx_lists[worst_client].extend(transferred)
        client_idx_lists[worst_client].sort()

    return {int(k): [int(x) for x in v] for k, v in client_idx_lists.items()}


def audit_client_distribution(client_indices: dict, labels: np.ndarray, class_names: list, partition_name: str, output_dir: Path = None) -> pd.DataFrame:
    num_clients = len(client_indices)
    num_classes = len(class_names)
    matrix = np.zeros((num_clients, num_classes), dtype=int)
    for client_id, idxs in client_indices.items():
        client_labels = labels[idxs]
        for c in range(num_classes):
            matrix[client_id, c] = np.sum(client_labels == c)

    df_audit = pd.DataFrame(matrix, columns=class_names, index=[f"Client_{i}" for i in range(num_clients)])
    df_audit["Total"] = df_audit.sum(axis=1)

    print("\n" + "=" * 80)
    print(f"  DISTRIBUTION AUDIT: {partition_name.upper()} (K={num_clients})")
    print("=" * 80)
    zero_clients = (df_audit["Total"] == 0).sum()
    print(f"  Active Clients (>0 samples): {num_clients - zero_clients}/{num_clients}")
    print(f"  Min / Max Client Samples   : {df_audit['Total'].min():,} / {df_audit['Total'].max():,}")
    print("=" * 80 + "\n")

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        df_audit.to_csv(output_dir / f"audit_{partition_name}.csv", mode="w", index=True)
    return df_audit


def plot_client_distribution(df_audit: pd.DataFrame, class_names: list, partition_name: str, save_path: str):
    num_clients = len(df_audit)
    counts = df_audit[class_names].values
    totals = counts.sum(axis=1, keepdims=True)
    percentages = (counts / np.maximum(totals, 1)) * 100.0

    fig_width = 10 if num_clients <= 20 else 16
    fig, ax = plt.subplots(figsize=(fig_width, 5), dpi=150)
    bottom = np.zeros(num_clients)
    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    client_x = np.arange(num_clients)
    bar_width = 0.8 if num_clients <= 20 else 0.85

    for c_idx, c_name in enumerate(class_names):
        ax.bar(client_x, percentages[:, c_idx], bottom=bottom, label=c_name, color=colors[c_idx % len(colors)],
               edgecolor="none" if num_clients > 50 else "white", linewidth=0.5, width=bar_width)
        bottom += percentages[:, c_idx]

    ax.set_ylabel("Class Proportion (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"Federated Clients ({num_clients} Vehicles / Nodes)", fontsize=11, fontweight="bold")
    ax.set_title(f"Client Class Distribution — {partition_name} (K={num_clients})", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 100)

    if num_clients <= 20:
        ax.set_xticks(client_x)
        ax.set_xticklabels([f"C{i}" for i in range(num_clients)], fontsize=9)
    else:
        step = 10 if num_clients >= 50 else 5
        tick_locs = list(range(0, num_clients, step))
        if (num_clients - 1) not in tick_locs:
            tick_locs.append(num_clients - 1)
        ax.set_xticks(tick_locs)
        ax.set_xticklabels([f"C{i}" for i in tick_locs], fontsize=9)

    ax.set_xlim(-0.8, num_clients - 0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(class_names), frameon=True)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_combined_dirichlet_partitions(noniid_dict: dict, class_names: list, num_clients: int, save_path: str, method_name: str = "Client-Wise Dirichlet"):
    alphas = sorted(noniid_dict.keys(), reverse=True)
    valid_modes = [(f"{method_name} (alpha={alpha})", noniid_dict[alpha]) for alpha in alphas if noniid_dict[alpha] is not None]
    n_plots = len(valid_modes)
    if n_plots == 0:
        return

    fig_width = 10 if num_clients <= 20 else 16
    fig, axes = plt.subplots(n_plots, 1, figsize=(fig_width, 3.2 * n_plots), dpi=150, sharex=True)
    if n_plots == 1:
        axes = [axes]

    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    client_x = np.arange(num_clients)
    bar_width = 0.8 if num_clients <= 20 else 0.85

    for ax, (title, df_audit) in zip(axes, valid_modes):
        counts = df_audit[class_names].values
        totals = counts.sum(axis=1, keepdims=True)
        percentages = (counts / np.maximum(totals, 1)) * 100.0
        bottom = np.zeros(num_clients)
        for c_idx, c_name in enumerate(class_names):
            ax.bar(client_x, percentages[:, c_idx], bottom=bottom, label=c_name, color=colors[c_idx % len(colors)],
                   edgecolor="none" if num_clients > 50 else "white", linewidth=0.5, width=bar_width)
            bottom += percentages[:, c_idx]
        ax.set_ylabel("Class Proportion (%)", fontsize=10, fontweight="bold")
        ax.set_title(f"Client Class Distribution — {title} (K={num_clients})", fontsize=11, fontweight="bold", pad=8)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    if num_clients <= 20:
        axes[-1].set_xticks(client_x)
        axes[-1].set_xticklabels([f"C{i}" for i in range(num_clients)], fontsize=9)
    else:
        step = 10 if num_clients >= 50 else 5
        tick_locs = list(range(0, num_clients, step))
        if (num_clients - 1) not in tick_locs:
            tick_locs.append(num_clients - 1)
        axes[-1].set_xticks(tick_locs)
        axes[-1].set_xticklabels([f"C{i}" for i in tick_locs], fontsize=9)

    axes[-1].set_xlim(-0.8, num_clients - 0.2)
    axes[-1].set_xlabel(f"Federated Clients ({num_clients} Vehicles / Nodes)", fontsize=11, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=len(class_names), frameon=True, fontsize=9)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def run_noniid_step(labels, class_names, output_dir, alphas=[0.5, 0.1, 0.01], num_clients=10, seed=42, method="clientwise", window_size=16):
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_tables = {}
    for alpha in alphas:
        tag = f"dirichlet_alpha_{alpha}"
        print(f"\n>>> Generating Non-IID Partition: {tag.upper()} (K={num_clients}, Method={method}) ...")
        indices = partition_clientwise_dirichlet(labels, class_names, num_clients, alpha, window_size, seed)
        audit_df = audit_client_distribution(indices, labels, class_names, tag, output_dir=output_dir)
        audit_tables[alpha] = audit_df

        plot_path = output_dir / f"{tag}_distribution.png"
        plot_client_distribution(audit_df, class_names, f"Client-Wise Dirichlet (alpha={alpha})", str(plot_path))
        json_path = output_dir / f"client_indices_{tag}.json"
        with open(json_path, "w") as f:
            json.dump(indices, f)
        print(f"  [Saved Partition Map] -> {json_path}")
    return audit_tables


def main():
    parser = argparse.ArgumentParser(description="Federated Partitioner")
    parser.add_argument("--dataset", choices=["ciciov", "trustiov"], default="ciciov")
    parser.add_argument("--method", choices=["clientwise"], default="clientwise")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.5, 0.1, 0.01])
    parser.add_argument("--window-size", type=int, default=16)
    args = parser.parse_args()

    csv_path, output_dir = resolve_data_paths(dataset=args.dataset, num_clients=args.clients)
    if not csv_path.exists():
        print(f"[Error] Dataset not found: {csv_path}")
        return

    df, labels, class_names = load_dataset_and_labels(csv_path, dataset=args.dataset)
    noniid_audits = run_noniid_step(labels, class_names, output_dir, alphas=args.alphas, num_clients=args.clients, seed=args.seed, method=args.method, window_size=args.window_size)
    if noniid_audits:
        plot_combined_dirichlet_partitions(noniid_audits, class_names, num_clients=args.clients, save_path=str(output_dir / "dirichlet_partitions_combined.png"))


if __name__ == "__main__":
    main()
