"""
=============================================================================
Federated Data Partitioner — Three Strategies for IoV IDS Benchmarking
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (CAN Bus) & Trust-IoV (V2X Trust)
=============================================================================
Methods:
    1. 'clientwise' ★ RECOMMENDED — Client-Wise Dirichlet:
        For each client k, draw q_k ~ Dir(α · 1_C) to determine that
        client's class preference. Then allocate each class's N_c samples
        across clients proportionally to their preferences.
        ✓ Guarantees ALL K clients are active (0 empty slots) at any α.
        ✓ BENIGN traffic fluctuates naturally from ~0% to ~100%.
        ✓ At α=0.01, produces extreme single-class specialization.
        ✓ Sliding-window-safe: enforces n_k ≥ window_size per client.

    2. 'twotier' — Two-Tier IoV (Legacy):
        Tier 1: Distributes BENIGN evenly across all K clients.
        Tier 2: Partitions attack classes via class-wise Dir(α · 1_K).
        ⚠ BENIGN baseline is flat/identical — no Dirichlet skew on majority.

    3. 'standard' — Pure Class-Wise Dirichlet (Legacy):
        Standard Dir(α · 1_K) across ALL classes including BENIGN.
        ⚠ At α=0.01/K=100, causes 75%+ client starvation (ghost nodes).
=============================================================================
References:
    [1] Hsu et al. 2019 — "Measuring the Effects of Non-Identical Data
        Distribution for Federated Visual Classification"
    [2] Flower DirichletPartitioner — min_partition_size & self_balancing
    [3] Kairouz et al. 2021 — FL heterogeneity taxonomy
=============================================================================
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


# =============================================================================
# 1. PATH RESOLUTION
# =============================================================================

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

    if (local_proc / target_filename).exists():
        return local_proc / target_filename, Path("reports/") / part_subpath

    return local_proc / target_filename, Path("reports/") / part_subpath


# =============================================================================
# 2. DATASET INGESTION & LABEL EXTRACTION
# =============================================================================

def load_dataset_and_labels(csv_path: Path, dataset: str = "ciciov") -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    df = pd.read_csv(csv_path, low_memory=False)

    if dataset == "ciciov":
        target_col = "specific_class" if "specific_class" in df.columns else "label"
        class_names = sorted(df[target_col].unique().tolist())
    else:  # trustiov
        target_col = "multiclass_attack_type"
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

        class_names = ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    labels = df[target_col].map(class_to_idx).values
    return df, labels, class_names


# =============================================================================
# 3. CORE PARTITIONING ALGORITHMS
# =============================================================================

# ─────────────────────────────────────────────────────────────────────────────
# 3A. CLIENT-WISE DIRICHLET ★ RECOMMENDED
# ─────────────────────────────────────────────────────────────────────────────

def partition_clientwise_dirichlet(
    labels: np.ndarray,
    class_names: list[str],
    num_clients: int = 10,
    alpha: float = 0.5,
    window_size: int = 16,
    seed: int = 42,
) -> dict[int, list[int]]:
    """
    Client-Wise Dirichlet partitioning for federated learning.

    For each client k, draw q_k ~ Dir(α · 1_C) to determine that client's
    class preference. Then for each class c, allocate its N_c samples
    proportionally to all clients' preferences for class c.

    Guarantees
    ----------
    1. ALL K clients receive data (0 empty slots) at any α ∈ (0, ∞).
    2. BENIGN traffic fluctuates naturally across clients (not flat).
    3. At α=0.01, each client specializes in ~1 class (extreme label skew).
    4. Each client receives ≥ window_size samples (sliding window safety).
    5. Samples within each client are in strict chronological order.

    Mathematical Basis
    ------------------
    Unlike class-wise Dirichlet (which draws C vectors of length K, risking
    client starvation when K >> C), client-wise Dirichlet draws K vectors of
    length C. Since every client draws its own preference vector, every client
    is guaranteed to "prefer" at least one class, ensuring universal coverage.

    At α=0.01 with C=6, each q_k collapses to a near-one-hot vector (one
    dominant class per client). With K=100 clients and C=6 classes, each class
    is "preferred" by ~K/C ≈ 17 clients, who then share that class's N_c
    samples. No client is left empty.

    Parameters
    ----------
    labels : np.ndarray, shape (N,)
        Integer class labels for each sample. Assumed to be in chronological
        order (index 0 = earliest timestamp).
    class_names : list[str]
        Human-readable class names (length C).
    num_clients : int
        Number of federated clients K.
    alpha : float
        Dirichlet concentration parameter. Smaller = more skew.
    window_size : int
        Minimum samples per client, enforced for sliding window models.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict[int, list[int]]
        Mapping from client_id (0..K-1) to sorted list of global sample
        indices. Every list has length ≥ window_size.
    """
    rng = np.random.default_rng(seed)
    K = num_clients
    C = len(class_names)
    N = len(labels)

    # ── Step 1: Draw client-wise Dirichlet preferences ──────────────────
    # q_k ~ Dir(α · 1_C) for each client k.  Shape: (K, C)
    client_prefs = rng.dirichlet(alpha=np.full(C, alpha), size=K)

    # ── Step 2: Derive per-class allocation proportions ─────────────────
    # For each class c, normalize across clients:
    #   p_{c,k} = q_{k,c} / Σ_j q_{j,c}
    # This ensures Σ_k p_{c,k} = 1 (all samples of class c are allocated).
    # Transpose: (C, K)
    class_alloc = client_prefs.T.copy()  # class_alloc[c, k] = q_{k, c}

    col_sums = class_alloc.sum(axis=1, keepdims=True)  # (C, 1)
    # Guard against pathological zero-sum columns (virtually impossible but
    # defensive programming for float64 edge cases at extreme α).
    col_sums = np.maximum(col_sums, 1e-300)
    class_alloc /= col_sums  # Now class_alloc[c, :] sums to 1.0

    # ── Step 3: Gather per-class sample indices ─────────────────────────
    class_indices = {}
    for c in range(C):
        idx = np.where(labels == c)[0]
        # Shuffle within class to prevent systematic temporal bias
        # (otherwise the first "winning" clients always get earliest samples).
        shuffled = idx.copy()
        rng.shuffle(shuffled)
        class_indices[c] = shuffled

    # ── Step 4: Allocate via floor + largest-remainder ──────────────────
    client_idx_lists: dict[int, list[int]] = {k: [] for k in range(K)}

    for c in range(C):
        N_c = len(class_indices[c])
        if N_c == 0:
            continue

        props = class_alloc[c]  # Shape: (K,)
        raw = props * N_c
        floors = np.floor(raw).astype(np.int64)

        # Distribute the remainder (at most K-1 extra samples) to clients
        # with the largest fractional parts.
        remainder = N_c - floors.sum()
        if remainder > 0:
            fractional = raw - floors
            # Tie-breaking: add tiny random noise to avoid systematic bias
            fractional += rng.uniform(0, 1e-12, size=K)
            winners = np.argsort(-fractional)[:remainder]
            floors[winners] += 1

        # Assign contiguous chunks from the shuffled class pool
        offset = 0
        for k in range(K):
            count = floors[k]
            if count > 0:
                client_idx_lists[k].extend(
                    class_indices[c][offset : offset + count].tolist()
                )
                offset += count

    # ── Step 5: Sort for chronological order ────────────────────────────
    for k in range(K):
        client_idx_lists[k].sort()

    # ── Step 6: Enforce minimum sample guarantee ────────────────────────
    _enforce_minimum_samples(client_idx_lists, min_samples=window_size)

    # ── Step 7: Validate partition integrity ────────────────────────────
    _validate_partition(client_idx_lists, N, K, window_size, class_names, labels)

    return {int(k): [int(x) for x in v] for k, v in client_idx_lists.items()}


def _enforce_minimum_samples(
    client_indices: dict[int, list[int]],
    min_samples: int,
) -> None:
    """
    Post-hoc redistribution: steal samples from the richest clients and
    donate to clients below the minimum threshold.

    This should rarely trigger with client-wise Dirichlet (all clients
    naturally receive data), but acts as a safety net for edge cases with
    very small datasets or very large K.
    """
    max_iterations = 1000  # Safety valve against infinite loops
    for _ in range(max_iterations):
        # Find deficit clients
        deficit = {
            k: min_samples - len(v)
            for k, v in client_indices.items()
            if len(v) < min_samples
        }
        if not deficit:
            return  # All clients satisfy the minimum

        # Find the richest donor (must have surplus beyond min_samples)
        donor_id = max(
            client_indices,
            key=lambda k: len(client_indices[k]),
        )
        donor_surplus = len(client_indices[donor_id]) - min_samples

        if donor_surplus <= 0:
            # Cannot redistribute further — dataset too small for K clients
            deficit_ids = list(deficit.keys())
            print(
                f"  [Warning] Cannot satisfy min_samples={min_samples} for "
                f"clients {deficit_ids}. Dataset may be too small for K={len(client_indices)}."
            )
            return

        # Transfer from donor to the most deficit client
        worst_client = max(deficit, key=deficit.get)
        transfer_count = min(deficit[worst_client], donor_surplus)

        # Take from end of donor's sorted list (preserves most of donor's
        # chronological coverage; the recipient will re-sort).
        transferred = client_indices[donor_id][-transfer_count:]
        client_indices[donor_id] = client_indices[donor_id][:-transfer_count]
        client_indices[worst_client].extend(transferred)
        client_indices[worst_client].sort()


def _validate_partition(
    client_indices: dict[int, list[int]],
    total_samples: int,
    num_clients: int,
    window_size: int,
    class_names: list[str],
    labels: np.ndarray,
) -> None:
    """Validate partition integrity with detailed diagnostics."""
    all_indices = []
    for k in range(num_clients):
        all_indices.extend(client_indices[k])

    all_indices_set = set(all_indices)

    # Check for duplicates
    if len(all_indices) != len(all_indices_set):
        dup_count = len(all_indices) - len(all_indices_set)
        raise ValueError(
            f"Partition integrity error: {dup_count} duplicate sample(s) "
            f"found across clients."
        )

    # Check total coverage
    if len(all_indices_set) != total_samples:
        missing = total_samples - len(all_indices_set)
        raise ValueError(
            f"Partition integrity error: {missing} sample(s) unassigned. "
            f"Expected {total_samples}, got {len(all_indices_set)}."
        )

    # Check minimum sample guarantee
    for k in range(num_clients):
        n_k = len(client_indices[k])
        if n_k < window_size:
            print(
                f"  [Warning] Client {k} has {n_k} samples "
                f"(< window_size={window_size}). Sliding window will produce "
                f"0 training windows for this client."
            )

    # Check chronological order within each client
    for k in range(num_clients):
        idxs = client_indices[k]
        if idxs and idxs != sorted(idxs):
            raise ValueError(
                f"Partition integrity error: Client {k} indices are not in "
                f"chronological (ascending) order."
            )


# ─────────────────────────────────────────────────────────────────────────────
# 3B. TWO-TIER IoV DIRICHLET (Legacy)
# ─────────────────────────────────────────────────────────────────────────────

def partition_twotier_dirichlet(
    labels: np.ndarray,
    class_names: list,
    num_clients: int = 10,
    alpha: float = 0.5,
    seed: int = 42,
) -> dict:
    """
    Two-Tier IoV Dirichlet Partitioning:
    - Tier 1: Distributes BENIGN telemetry evenly across all K clients so 100% of vehicles
              are actively driving on the network (GUARANTEES 0 EMPTY SLOTS).
    - Tier 2: Distributes cyberattack classes across K clients using Dirichlet Dir(alpha * 1_K)
              to simulate realistic localized cyberattacks.
    - Chronological Guarantee: Strictly sorts client_indices[i].sort().
    """
    np.random.seed(seed)
    client_indices = {i: [] for i in range(num_clients)}

    benign_idx = [i for i, name in enumerate(class_names) if name == "BENIGN"]
    benign_class_id = benign_idx[0] if benign_idx else 0

    # --- Tier 1: Distribute BENIGN across all K clients ---
    idx_benign = np.where(labels == benign_class_id)[0]
    shuffled_benign = np.random.permutation(idx_benign)
    splits = np.array_split(shuffled_benign, num_clients)
    for i in range(num_clients):
        client_indices[i].extend(splits[i].tolist())

    # --- Tier 2: Distribute Cyberattack Classes via Dirichlet Dir(alpha) ---
    for c in range(len(class_names)):
        if c == benign_class_id:
            continue

        idx_c = np.where(labels == c)[0]
        n_c = len(idx_c)
        if n_c == 0:
            continue

        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        exact_counts = proportions * n_c
        counts = exact_counts.astype(int)

        remainder = n_c - counts.sum()
        if remainder > 0:
            fractional_parts = exact_counts - counts
            top_clients = np.argsort(-fractional_parts)[:remainder]
            counts[top_clients] += 1

        shuffled_c = np.random.permutation(idx_c)
        curr = 0
        for i in range(num_clients):
            allocated = shuffled_c[curr : curr + counts[i]]
            client_indices[i].extend(allocated.tolist())
            curr += counts[i]

    # Enforce strict chronological order for every client
    for i in range(num_clients):
        client_indices[i].sort()

    return {int(k): [int(x) for x in v] for k, v in client_indices.items()}


# ─────────────────────────────────────────────────────────────────────────────
# 3C. STANDARD CLASS-WISE DIRICHLET (Legacy)
# ─────────────────────────────────────────────────────────────────────────────

def partition_dirichlet(
    labels: np.ndarray,
    num_classes: int,
    num_clients: int = 10,
    alpha: float = 0.5,
    seed: int = 42,
) -> dict:
    """Standard Class-wise Dirichlet across all classes."""
    np.random.seed(seed)
    client_indices = {i: [] for i in range(num_clients)}

    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]
        np.random.shuffle(idx_c)
        n_c = len(idx_c)
        if n_c == 0:
            continue

        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        exact_counts = proportions * n_c
        counts = exact_counts.astype(int)

        remainder = n_c - counts.sum()
        if remainder > 0:
            fractional_parts = exact_counts - counts
            top_clients = np.argsort(-fractional_parts)[:remainder]
            counts[top_clients] += 1

        current_idx = 0
        for i in range(num_clients):
            allocated = idx_c[current_idx : current_idx + counts[i]]
            client_indices[i].extend(allocated.tolist())
            current_idx += counts[i]

    for i in range(num_clients):
        client_indices[i].sort()

    return {int(k): [int(x) for x in v] for k, v in client_indices.items()}


# =============================================================================
# 4. AUDIT & VISUALIZATION
# =============================================================================

def audit_client_distribution(
    client_indices: dict,
    labels: np.ndarray,
    class_names: list,
    partition_name: str,
    output_dir: Path = None,
) -> pd.DataFrame:
    num_clients = len(client_indices)
    num_classes = len(class_names)
    matrix = np.zeros((num_clients, num_classes), dtype=int)

    for client_id, idxs in client_indices.items():
        client_labels = labels[idxs]
        for c in range(num_classes):
            matrix[client_id, c] = np.sum(client_labels == c)

    df_audit = pd.DataFrame(matrix, columns=class_names)
    df_audit.index = [f"Client_{i}" for i in range(num_clients)]
    df_audit["Total"] = df_audit.sum(axis=1)

    print("\n" + "=" * 80)
    print(f"  DISTRIBUTION AUDIT: {partition_name.upper()} (K={num_clients})")
    print("=" * 80)
    if num_clients <= 20:
        print(df_audit.to_string())
    else:
        print(f"  Showing First 5 and Last 5 Clients (out of {num_clients}):")
        head_tail = pd.concat([df_audit.head(5), df_audit.tail(5)])
        print(head_tail.to_string())

    print("-" * 80)
    print(f"  Total Partitioned Samples : {df_audit['Total'].sum():,}")
    print(f"  Min Client Samples        : {df_audit['Total'].min():,}")
    print(f"  Max Client Samples        : {df_audit['Total'].max():,}")
    print(f"  Median Client Samples     : {df_audit['Total'].median():,.0f}")
    zero_clients = (df_audit["Total"] == 0).sum()
    print(f"  Active Clients (>0 samples): {num_clients - zero_clients}/{num_clients}")
    if zero_clients > 0:
        print(f"  [Warning] Idle / Empty Clients: {zero_clients}")

    # Client-wise Dirichlet specific: show BENIGN % range
    if "BENIGN" in class_names:
        benign_pct = (df_audit["BENIGN"] / df_audit["Total"].clip(lower=1)) * 100
        print(f"  BENIGN % Range            : {benign_pct.min():.1f}% — {benign_pct.max():.1f}%")
        print(f"  BENIGN % Std Dev          : {benign_pct.std():.1f}%")

    # Effective number of classes per client (Shannon entropy-based)
    class_counts = df_audit[class_names].values.astype(float)
    totals = class_counts.sum(axis=1, keepdims=True)
    probs = class_counts / np.maximum(totals, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.nansum(probs * np.log(np.maximum(probs, 1e-30)), axis=1)
    eff_classes = np.exp(entropy)
    print(f"  Avg Effective Classes/Client: {np.mean(eff_classes):.2f} (of {num_classes})")
    print("=" * 80 + "\n")

    if output_dir:
        csv_path = output_dir / f"audit_{partition_name}.csv"
        df_audit.to_csv(csv_path)

    return df_audit


def plot_client_distribution(
    df_audit: pd.DataFrame, class_names: list, partition_name: str, save_path: str
):
    num_clients = len(df_audit)
    counts = df_audit[class_names].values

    totals = counts.sum(axis=1, keepdims=True)
    percentages = (counts / np.maximum(totals, 1)) * 100.0

    fig_width = 10 if num_clients <= 20 else 16
    fig, ax = plt.subplots(figsize=(fig_width, 5), dpi=150)
    bottom = np.zeros(num_clients)

    colors = [
        "#2b5c8f",  # Deep Blue (BENIGN)
        "#d95f02",  # Vibrant Orange (DoS / ON_OFF)
        "#7570b3",  # Purple (GAS / OPPORTUNISTIC)
        "#e7298a",  # Magenta / Pink (RPM / SELF_PROMOTING)
        "#66a61e",  # Leaf Green (SPEED)
        "#e6ab02",  # Gold / Yellow (STEERING_WHEEL)
    ]

    client_x = np.arange(num_clients)
    bar_width = 0.8 if num_clients <= 20 else 0.85

    for c_idx, c_name in enumerate(class_names):
        ax.bar(
            client_x,
            percentages[:, c_idx],
            bottom=bottom,
            label=c_name,
            color=colors[c_idx % len(colors)],
            edgecolor="none" if num_clients > 50 else "white",
            linewidth=0.5,
            width=bar_width,
        )
        bottom += percentages[:, c_idx]

    ax.set_ylabel("Class Proportion (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"Federated Clients ({num_clients} Vehicles / Nodes)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Client Class Distribution — {partition_name} (K={num_clients})",
        fontsize=12,
        fontweight="bold",
    )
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
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=len(class_names),
        frameon=True,
    )
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  [Saved Plot] -> {save_path}")


def plot_combined_dirichlet_partitions(
    noniid_dict: dict,
    class_names: list,
    num_clients: int,
    save_path: str,
    method_name: str = "Client-Wise Dirichlet",
):
    alphas = sorted(noniid_dict.keys(), reverse=True)
    valid_modes = [
        (f"{method_name} (alpha={alpha})", noniid_dict[alpha])
        for alpha in alphas
        if noniid_dict[alpha] is not None
    ]
    n_plots = len(valid_modes)
    if n_plots == 0:
        return

    fig_width = 10 if num_clients <= 20 else 16
    fig, axes = plt.subplots(n_plots, 1, figsize=(fig_width, 3.2 * n_plots), dpi=150, sharex=True)
    if n_plots == 1:
        axes = [axes]

    colors = [
        "#2b5c8f",  # Deep Blue
        "#d95f02",  # Vibrant Orange
        "#7570b3",  # Purple
        "#e7298a",  # Magenta / Pink
        "#66a61e",  # Leaf Green
        "#e6ab02",  # Gold / Yellow
    ]

    client_x = np.arange(num_clients)
    bar_width = 0.8 if num_clients <= 20 else 0.85

    for ax, (title, df_audit) in zip(axes, valid_modes):
        counts = df_audit[class_names].values
        totals = counts.sum(axis=1, keepdims=True)
        percentages = (counts / np.maximum(totals, 1)) * 100.0

        bottom = np.zeros(num_clients)
        for c_idx, c_name in enumerate(class_names):
            ax.bar(
                client_x,
                percentages[:, c_idx],
                bottom=bottom,
                label=c_name,
                color=colors[c_idx % len(colors)],
                edgecolor="none" if num_clients > 50 else "white",
                linewidth=0.5,
                width=bar_width,
            )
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
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=len(class_names),
        frameon=True,
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  [Saved 3-Panel Combined Plot] -> {save_path}")


# =============================================================================
# 5. ORCHESTRATION PIPELINE
# =============================================================================

def run_noniid_step(
    labels: np.ndarray,
    class_names: list,
    output_dir: Path,
    alphas: list[float] = [0.5, 0.1, 0.01],
    num_clients: int = 10,
    seed: int = 42,
    method: str = "clientwise",
    window_size: int = 16,
):
    print("\n" + "#" * 80)
    print(f"  PHASE: NON-IID DIRICHLET PARTITIONING (METHOD={method.upper()}, K={num_clients}, ALPHAS={alphas})")
    print("#" * 80)
    num_classes = len(class_names)
    output_dir.mkdir(parents=True, exist_ok=True)

    audit_tables = {}
    for alpha in alphas:
        tag = f"dirichlet_alpha_{alpha}"
        print(f"\n>>> Generating Non-IID Partition: {tag.upper()} (K={num_clients}, Method={method}) ...")

        if method == "clientwise":
            indices = partition_clientwise_dirichlet(
                labels,
                class_names=class_names,
                num_clients=num_clients,
                alpha=alpha,
                window_size=window_size,
                seed=seed,
            )
        elif method == "twotier":
            indices = partition_twotier_dirichlet(
                labels, class_names=class_names, num_clients=num_clients, alpha=alpha, seed=seed
            )
        else:
            indices = partition_dirichlet(
                labels, num_classes=num_classes, num_clients=num_clients, alpha=alpha, seed=seed
            )

        audit_df = audit_client_distribution(indices, labels, class_names, tag, output_dir=output_dir)
        audit_tables[alpha] = audit_df

        # Method display name mapping
        method_display = {
            "clientwise": "Client-Wise Dirichlet",
            "twotier": "Two-Tier IoV",
            "standard": "Standard Class-Wise",
        }
        display = method_display.get(method, method)

        plot_path = output_dir / f"{tag}_distribution.png"
        plot_client_distribution(audit_df, class_names, f"{display} Dirichlet (alpha={alpha})", str(plot_path))

        json_path = output_dir / f"client_indices_{tag}.json"
        with open(json_path, "w") as f:
            json.dump(indices, f)
        print(f"  [Saved Partition Map] -> {json_path}")

    return audit_tables


def main():
    parser = argparse.ArgumentParser(description="Federated Partitioner (Client-Wise, Two-Tier, & Standard)")
    parser.add_argument(
        "--dataset", choices=["ciciov", "trustiov"], default="ciciov",
        help="Target dataset: 'ciciov' or 'trustiov' (default: ciciov)"
    )
    parser.add_argument(
        "--method", choices=["clientwise", "twotier", "standard"], default="clientwise",
        help="Partitioning method: 'clientwise' (RECOMMENDED), 'twotier' (IoV legacy), or 'standard' (pure class-wise)"
    )
    parser.add_argument("--clients", type=int, default=10, help="Number of clients: 10 or 100 (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--alphas", nargs="+", type=float, default=[0.5, 0.1, 0.01],
        help="Dirichlet concentration parameters (default: 0.5 0.1 0.01)"
    )
    parser.add_argument(
        "--window-size", type=int, default=16,
        help="Minimum samples per client for sliding window models (default: 16)"
    )
    args = parser.parse_args()

    csv_path, output_dir = resolve_data_paths(dataset=args.dataset, num_clients=args.clients)
    if not csv_path.exists():
        print(f"[Error] Target dataset not found at: {csv_path}")
        print(f"Please ensure {csv_path.name} has been generated by the data pipeline.")
        return

    print("=" * 80)
    print(f"  FEDERATED DATA PARTITIONER ({args.dataset.upper()} - K={args.clients} - METHOD={args.method.upper()})")
    print("=" * 80)
    print(f"  Target Dataset  : {args.dataset.upper()}")
    print(f"  Method Strategy : {args.method.upper()}")
    print(f"  Input Dataset   : {csv_path}")
    print(f"  Output Directory: {output_dir}")
    print(f"  Num Clients (K) : {args.clients}")
    print(f"  Alphas          : {args.alphas}")
    print(f"  Window Size     : {args.window_size}")
    print("=" * 80)

    df, labels, class_names = load_dataset_and_labels(csv_path, dataset=args.dataset)
    print(f"  Loaded {len(df):,} samples across classes: {class_names}")

    noniid_audits = run_noniid_step(
        labels, class_names, output_dir,
        alphas=args.alphas,
        num_clients=args.clients,
        seed=args.seed,
        method=args.method,
        window_size=args.window_size,
    )

    if noniid_audits:
        method_display = {
            "clientwise": "Client-Wise Dirichlet",
            "twotier": "Two-Tier IoV Dirichlet",
            "standard": "Standard Class-Wise Dirichlet",
        }
        plot_combined_dirichlet_partitions(
            noniid_audits, class_names, num_clients=args.clients,
            save_path=str(output_dir / "dirichlet_partitions_combined.png"),
            method_name=method_display.get(args.method, args.method),
        )

    print("\n" + "=" * 80)
    print(f"  ALL PARTITIONS FOR {args.dataset.upper()} (K={args.clients}, METHOD={args.method.upper()}) COMPLETED")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
