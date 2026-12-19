"""
=============================================================================
Proxy Dataset & Partition Generator for Federated Distillation (FedCD)
Project: Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (In-Vehicle CAN Bus) & Trust-IoV (Inter-Vehicle V2X)
Specification:
  - 5% contiguous temporal extraction per client.
  - 95% remaining local data retained per client for local training.
  - Complete label stripping for server-side proxy representation.
  - Deterministic generation (seed=42).
=============================================================================
"""

import json
import os
import shutil
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
import pandas as pd

# Paths
BASE_DIR = Path(r"c:\Users\vanqu\Hoc_tap\DACN\Data_Clients")
RAW_PROC = BASE_DIR / "processed"
ORIG_PARTS = BASE_DIR / "federated_partitions"
PROXY_PARTS = BASE_DIR / "federated_partitions_proxy"

SEED = 42
PROXY_RATIO = 0.05  # 5% contiguous slice per client

DATASETS = {
    "ciciov": {
        "train_csv": "ciciov2024_train.csv",
        "drop_labels": ["specific_class", "label", "category"],
        "target_col": "specific_class",
    },
    "trustiov": {
        "train_csv": "trust_iov_train.csv",
        "drop_labels": ["multiclass_attack_type", "IsAttacking", "MaliciousVehicle"],
        "target_col": "multiclass_attack_type",
    },
}

def generate_proxy_partitions():
    rng = np.random.default_rng(SEED)
    summary_audit = []

    for ds_name, config in DATASETS.items():
        print(f"\n{'=' * 80}", flush=True)
        print(f"  GENERATING PROXY SUITE FOR: {ds_name.upper()}", flush=True)
        print(f"{'=' * 80}", flush=True)

        train_path = RAW_PROC / config["train_csv"]
        print(f"  Loading master training table: {train_path.name} ...", flush=True)
        df = pd.read_csv(train_path, low_memory=False)
        total_rows = len(df)
        print(f"  Master Rows: {total_rows:,} | Total Columns: {len(df.columns)}", flush=True)

        # Unlabeled feature columns
        feature_cols = [c for c in df.columns if c not in config["drop_labels"]]
        print(f"  Features Retained for Proxy ({len(feature_cols)} cols): {feature_cols}", flush=True)

        for k in [10, 100]:
            for alpha in ["0.5", "0.1", "0.01"]:
                mode = f"dirichlet_alpha_{alpha}"
                orig_json = ORIG_PARTS / ds_name / f"k{k}" / f"client_indices_{mode}.json"
                if not orig_json.exists():
                    orig_json = ORIG_PARTS / ds_name / f"k{k}" / f"client_indices_{mode}_k{k}.json"
                
                with open(orig_json, "r") as f:
                    orig_client_map = json.load(f)

                new_client_map = {}
                aggregated_proxy_indices = []

                for cid_str, indices in orig_client_map.items():
                    sorted_indices = sorted(indices)
                    n_samples = len(sorted_indices)

                    # Extract contiguous 5% block (min 16 for sliding window feasibility)
                    seg_len = max(16, int(n_samples * PROXY_RATIO))
                    if seg_len >= n_samples:
                        # Fallback if client is extremely starved
                        seg_len = max(1, int(n_samples * PROXY_RATIO))

                    max_start = max(0, n_samples - seg_len)
                    start_offset = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

                    proxy_slice = sorted_indices[start_offset : start_offset + seg_len]
                    train_slice = sorted_indices[:start_offset] + sorted_indices[start_offset + seg_len:]

                    new_client_map[cid_str] = train_slice
                    aggregated_proxy_indices.extend(proxy_slice)

                # Save new proxy partition directory
                out_dir = PROXY_PARTS / ds_name / f"k{k}"
                out_dir.mkdir(parents=True, exist_ok=True)

                # Save both standard naming and _k{k} naming for 100% path compatibility
                part_json_path = out_dir / f"client_indices_{mode}.json"
                part_k_json_path = out_dir / f"client_indices_{mode}_k{k}.json"
                proxy_json_path = out_dir / f"proxy_indices_{mode}.json"
                proxy_k_json_path = out_dir / f"proxy_indices_{mode}_k{k}.json"

                with open(part_json_path, "w") as f:
                    json.dump(new_client_map, f)
                shutil.copyfile(part_json_path, part_k_json_path)

                sorted_proxy_indices = sorted(list(set(aggregated_proxy_indices)))
                with open(proxy_json_path, "w") as f:
                    json.dump(sorted_proxy_indices, f)
                shutil.copyfile(proxy_json_path, proxy_k_json_path)

                client_total = sum(len(v) for v in new_client_map.values())
                proxy_total = len(sorted_proxy_indices)
                ratio_pct = (proxy_total / total_rows) * 100.0

                print(f"  * {ds_name.upper():<8} | K={k:>3} | alpha={alpha:<4} | Client Data: {client_total:>9,} ({(client_total/total_rows)*100:.1f}%) | Proxy: {proxy_total:>7,} ({ratio_pct:.2f}%)", flush=True)

                summary_audit.append({
                    "dataset": ds_name,
                    "num_clients": k,
                    "alpha": alpha,
                    "total_samples": total_rows,
                    "client_train_samples": client_total,
                    "proxy_samples": proxy_total,
                    "proxy_ratio_percent": ratio_pct,
                })

        # Generate Canonical Standalone Unlabeled Proxy CSV in processed/
        canonical_json = PROXY_PARTS / ds_name / "k10" / "proxy_indices_dirichlet_alpha_0.5.json"
        with open(canonical_json, "r") as f:
            canonical_proxy_indices = json.load(f)

        proxy_df = df.iloc[canonical_proxy_indices][feature_cols].copy().reset_index(drop=True)
        proxy_csv_out = RAW_PROC / f"{ds_name}2024_proxy_unlabeled.csv" if ds_name == "ciciov" else RAW_PROC / "trust_iov_proxy_unlabeled.csv"
        proxy_df.to_csv(proxy_csv_out, index=False)
        print(f"  [SAVED] Unlabeled Proxy CSV -> {proxy_csv_out.name} ({len(proxy_df):,} rows, {len(feature_cols)} feature columns)", flush=True)

    # Save summary audit CSV
    audit_df = pd.DataFrame(summary_audit)
    audit_path = BASE_DIR / "proxy_partition_audit.csv"
    audit_df.to_csv(audit_path, index=False)
    print(f"\n{'=' * 80}", flush=True)
    print(f"  [SUCCESS] All proxy suites generated! Audit written to: {audit_path.name}", flush=True)
    print(f"{'=' * 80}", flush=True)

if __name__ == "__main__":
    generate_proxy_partitions()
