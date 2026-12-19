"""Regenerate canonical client-wise Dirichlet partition maps with the original partitioner.

Calls the unmodified functions in partitioner_original.py (verbatim copy of the
partitioner cell in l-u-dataset-chia-client.ipynb) exactly as its main() does,
replacing only the Kaggle path resolution with explicit local paths.

Usage (from the DACN root):
    python Data_Clients/federated_partitions/provenance/generate_partitions.py --clients 500
    python Data_Clients/federated_partitions/provenance/generate_partitions.py --clients 100 --verify-only
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from partitioner_original import (  # noqa: E402
    load_dataset_and_labels,
    partition_clientwise_dirichlet,
    plot_combined_dirichlet_partitions,
    run_noniid_step,
)

ROOT = HERE.parents[2]
PROCESSED = ROOT / "Data_Clients" / "processed"
PARTITIONS = ROOT / "Data_Clients" / "federated_partitions"
DATASETS = {"ciciov": "ciciov2024_train.csv", "trustiov": "trust_iov_train.csv"}
ALPHAS = [0.5, 0.1, 0.01]  # partitioner_original.main() default order
SEED = 42
WINDOW_SIZE = 16


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, required=True)
    parser.add_argument("--verify-only", action="store_true",
                        help="Recompute maps in memory and compare bytes with the existing JSON files.")
    args = parser.parse_args()

    for dataset, csv_name in DATASETS.items():
        _, labels, class_names = load_dataset_and_labels(PROCESSED / csv_name, dataset=dataset)
        output_dir = PARTITIONS / dataset / f"k{args.clients}"
        if args.verify_only:
            for alpha in ALPHAS:
                indices = partition_clientwise_dirichlet(labels, class_names, args.clients, alpha, WINDOW_SIZE, SEED)
                existing = output_dir / f"client_indices_dirichlet_alpha_{alpha}.json"
                same = json.dumps(indices).encode() == existing.read_bytes()
                print(f"{dataset} K={args.clients} alpha={alpha}: byte-identical={same}")
            continue
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty {output_dir}")
        audits = run_noniid_step(labels, class_names, output_dir, alphas=ALPHAS, num_clients=args.clients,
                                 seed=SEED, method="clientwise", window_size=WINDOW_SIZE)
        plot_combined_dirichlet_partitions(audits, class_names, num_clients=args.clients,
                                           save_path=str(output_dir / "dirichlet_partitions_combined.png"))
        for alpha in ALPHAS:
            path = output_dir / f"client_indices_dirichlet_alpha_{alpha}.json"
            print(f"{path.relative_to(ROOT).as_posix()} sha256={sha256(path)}")


if __name__ == "__main__":
    main()
