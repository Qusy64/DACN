"""Build the DACN data package that is distributed separately from the Git repository.

The archive stores paths relative to the repository root. Extract it at the root of a
clone and every runner finds its data where the code expects it.

Usage (from the repository root):
    python -B make_data_package.py [--out onboarding_package]
"""
import argparse
import hashlib
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FILES = [
    "Dataset_original/CICIoV2024.tar.xz",
    "Dataset_original/Trust-based-IoV-dataset-v1.0.0.zip",
    "Dataset_original/raw_iov_datasets.zip",
    "Dataset_original/README.pdf",
    "Dataset_original/CICIoV2024/README.pdf",
    "Dataset_original/CICIoV2024/CICIoV2024_website.docx",
    "Dataset_original/Trust-IoV-dataset/README.md",
    "Data_Clients/processed/ciciov2024_proxy_unlabeled.csv",
    "Data_Clients/processed/trust_iov_proxy_unlabeled.csv",
]
GLOBS = [
    "Dataset_original/Trust-IoV-dataset/Fig*.png",
    "workstation/HCFedIoV_V4Gen_3seeds/data/**/*",
    "federated_train_src/kaggle_fedcd_trust/data/**/*",
    "Data_Clients/federated_partitions/*/k*/client_indices_*.json",
    "Data_Clients/federated_partitions_proxy/**/*.json",
]


def collect():
    chosen = {}
    for name in FILES:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(name)
        chosen[name] = path
    for pattern in GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                chosen[path.relative_to(ROOT).as_posix()] = path
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="onboarding_package")
    args = parser.parse_args()
    out_dir = (ROOT / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"DACN_data_{date.today().isoformat()}.zip"
    partial = archive.with_suffix(".zip.partial")

    manifest = []
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel, path in sorted(collect().items()):
            data = path.read_bytes()
            zf.writestr(rel, data)
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
        zf.writestr("DATA_MANIFEST.txt", "\n".join(manifest) + "\n")
    with zipfile.ZipFile(partial) as zf:
        if zf.testzip() is not None:
            raise RuntimeError("Archive check failed")
    partial.replace(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="utf-8", newline="\n")
    print(f"Wrote {archive} ({archive.stat().st_size / 2**20:.1f} MB, {len(manifest)} files, SHA-256 {digest})")


if __name__ == "__main__":
    main()
