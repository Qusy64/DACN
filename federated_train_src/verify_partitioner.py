"""
Verification Script: Client-Wise vs Class-Wise Dirichlet Partitioning
=====================================================================
Demonstrates that the client-wise Dirichlet method solves the starvation
problem at α=0.01, K=100 while preserving extreme label skew.

Uses synthetic labels matching the real dataset class distributions:
  - CIC-IoV2024: C=6, N=1,126,492 (BENIGN ≈ 79.5%)
  - Trust-IoV:   C=4, N=157,063   (BENIGN ≈ 95%)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
from partitioner import (
    partition_clientwise_dirichlet,
    partition_dirichlet,
)


def make_synthetic_labels(n_total: int, class_probs: list[float]) -> np.ndarray:
    """Generate synthetic labels following a given class distribution."""
    rng = np.random.default_rng(0)
    labels = rng.choice(len(class_probs), size=n_total, p=class_probs)
    return labels.astype(np.int64)


def analyze_partition(
    client_indices: dict,
    labels: np.ndarray,
    class_names: list[str],
    method: str,
    K: int,
    alpha: float,
):
    """Print summary statistics for a partition."""
    C = len(class_names)
    active = sum(1 for v in client_indices.values() if len(v) > 0)
    sizes = [len(v) for v in client_indices.values()]
    total = sum(sizes)
    empty = K - active

    # Compute per-client class distributions
    benign_pcts = []
    eff_classes_list = []
    for k in range(K):
        idxs = client_indices[k]
        if len(idxs) == 0:
            continue
        client_labels = labels[idxs]
        counts = np.bincount(client_labels, minlength=C).astype(float)
        pct = counts / counts.sum()

        # BENIGN percentage
        benign_pcts.append(pct[0] * 100)

        # Effective number of classes (exp of Shannon entropy)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.nansum(pct * np.log(np.maximum(pct, 1e-30)))
        eff_classes_list.append(np.exp(ent))

    status = "✅ ALL ACTIVE" if empty == 0 else f"❌ {empty} EMPTY"

    print(f"  {'Method':<22s}: {method}")
    print(f"  {'K':<22s}: {K}")
    print(f"  {'α':<22s}: {alpha}")
    print(f"  {'Active Clients':<22s}: {active}/{K}  {status}")
    print(f"  {'Total Samples':<22s}: {total:,}")
    print(f"  {'Min/Max Client Size':<22s}: {min(sizes):,} / {max(sizes):,}")
    if benign_pcts:
        print(f"  {'BENIGN % Range':<22s}: {min(benign_pcts):.1f}% — {max(benign_pcts):.1f}%")
        print(f"  {'BENIGN % Std Dev':<22s}: {np.std(benign_pcts):.1f}%")
    if eff_classes_list:
        print(f"  {'Avg Eff. Classes':<22s}: {np.mean(eff_classes_list):.2f} / {C}")
    print()


def run_comparison(
    dataset_name: str,
    n_total: int,
    class_probs: list[float],
    class_names: list[str],
):
    """Run side-by-side comparison for a dataset configuration."""
    labels = make_synthetic_labels(n_total, class_probs)
    C = len(class_names)

    print(f"\n{'═' * 80}")
    print(f"  DATASET: {dataset_name}  |  N={n_total:,}  |  C={C}  |  Classes={class_names}")
    print(f"{'═' * 80}\n")

    configs = [
        (10, 0.5),
        (10, 0.1),
        (10, 0.01),
        (100, 0.5),
        (100, 0.1),
        (100, 0.01),  # ← The critical test case
    ]

    for K, alpha in configs:
        print(f"{'─' * 80}")
        print(f"  K={K}, α={alpha}")
        print(f"{'─' * 80}")

        # ── Class-Wise (Standard) ──
        try:
            cw = partition_dirichlet(labels, C, K, alpha, seed=42)
            analyze_partition(cw, labels, class_names, "Class-Wise (standard)", K, alpha)
        except Exception as e:
            print(f"  Class-Wise FAILED: {e}\n")

        # ── Client-Wise (New) ──
        try:
            kw = partition_clientwise_dirichlet(labels, class_names, K, alpha, window_size=16, seed=42)
            analyze_partition(kw, labels, class_names, "Client-Wise ★ NEW", K, alpha)
        except Exception as e:
            print(f"  Client-Wise FAILED: {e}\n")


if __name__ == "__main__":
    # ── CIC-IoV2024 ──
    run_comparison(
        dataset_name="CIC-IoV2024 (CAN Bus)",
        n_total=1_126_492,
        class_probs=[0.795, 0.05, 0.035, 0.04, 0.04, 0.04],  # BENIGN dominant
        class_names=["BENIGN", "DoS", "GAS", "RPM", "SPEED", "STEERING_WHEEL"],
    )

    # ── Trust-IoV ──
    run_comparison(
        dataset_name="Trust-IoV (V2X Trust)",
        n_total=157_063,
        class_probs=[0.95, 0.02, 0.015, 0.015],  # BENIGN extremely dominant
        class_names=["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"],
    )

    print("\n" + "═" * 80)
    print("  VERIFICATION COMPLETE")
    print("═" * 80)
