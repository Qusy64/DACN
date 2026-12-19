"""
=============================================================================
Task 1: Per-Session Chronological Split & Preprocessing Pipeline
Project: Federated Continual Learning for IDS in IoV
Dataset: CIC-IoV2024 (Hexadecimal CAN bus data)
=============================================================================
"""

import glob
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class PipelineConfig:
    raw_dir: Path = Path("/kaggle/working/hexadecimal/")
    raw_dir_kaggle_input: Path = Path("/kaggle/input/ciciov2024/hexadecimal/")
    raw_dir_local: Path = Path("Dataset/CICIoV2024/hexadecimal/")
    output_dir: Path = Path("/kaggle/working/processed/")
    train_ratio: float = 0.80
    test_ratio: float = 0.20
    id_col: str = "ID"
    feature_cols: tuple = (
        "CAN_ID", "DLC_Norm",
        "DATA_0", "DATA_1", "DATA_2", "DATA_3",
        "DATA_4", "DATA_5", "DATA_6", "DATA_7",
        "ID_Bit10", "ID_Bit9", "ID_Bit8"
    )
    dlc_col: str = "DLC"
    label_col: str = "label"
    category_col: str = "category"
    class_col: str = "specific_class"
    hex_divisor: float = 255.0
    can_id_divisor: float = 2047.0
    dlc_divisor: float = 8.0

    def resolve_paths(self) -> tuple[Path, Path]:
        kaggle_input_root = Path("/kaggle/input/")
        if kaggle_input_root.exists():
            candidates = list(kaggle_input_root.glob("**/*benign*.csv")) + \
                         list(kaggle_input_root.glob("**/*Benign*.csv")) + \
                         list(kaggle_input_root.glob("**/*DoS*.csv")) + \
                         list(kaggle_input_root.glob("**/*dos*.csv"))
            matches = list({p.parent for p in candidates if "trust" not in p.name.lower() and not p.name.startswith((".", "._"))})
            if matches:
                return matches[0], self.output_dir

        if self.raw_dir.exists() and any(self.raw_dir.glob("*.csv")):
            return self.raw_dir, self.output_dir
        if self.raw_dir_kaggle_input.exists() and any(self.raw_dir_kaggle_input.glob("*.csv")):
            return self.raw_dir_kaggle_input, self.output_dir
        return self.raw_dir, self.output_dir


def safe_can_id_to_int(val) -> int:
    if pd.isna(val): return 0
    s = str(val).strip()
    if s == "" or s == "0": return 0
    if s.endswith(".0"): s = s[:-2]
    try: return int(s, 16)
    except ValueError:
        try: return int(float(s))
        except ValueError: return 0


def safe_hex_to_int(val) -> int:
    if pd.isna(val): return 0
    if isinstance(val, (int, float)): return int(val)
    s = str(val).strip()
    if s == "" or s == "0": return 0
    try: return int(s, 16)
    except ValueError: return 0


def clean_dlc_value(val) -> int:
    if pd.isna(val): return 0
    if isinstance(val, (int, float)): return int(val)
    s = str(val).strip().replace("[", "").replace("]", "")
    if s == "": return 0
    try: return int(s)
    except ValueError: return 0


def get_session_identifier(filename: str) -> str:
    stem = Path(filename).stem
    if stem.startswith("hexadecimal_"):
        stem = stem[len("hexadecimal_"):]
    return stem.replace("-", "_").lower()


class SessionDataProcessor:
    def __init__(self, file_path: Path, config: PipelineConfig):
        self.file_path = file_path
        self.config = config
        self.session_id = get_session_identifier(file_path.name)

    def process_and_split(self) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        print(f"\n[{self.session_id.upper()}] Loading {self.file_path.name}...")
        df = pd.read_csv(self.file_path, low_memory=False)
        total_rows = len(df)

        if self.config.id_col in df.columns:
            can_id_ints = df[self.config.id_col].apply(safe_can_id_to_int)
            df["CAN_ID"] = (can_id_ints / self.config.can_id_divisor).astype(np.float32)
        elif "CAN_ID" in df.columns:
            df["CAN_ID"] = df["CAN_ID"].astype(np.float32)
            can_id_ints = (df["CAN_ID"] * self.config.can_id_divisor).round().astype(int)
        else:
            df["CAN_ID"] = 0.0
            can_id_ints = pd.Series(0, index=df.index)

        if self.config.dlc_col not in df.columns:
            df[self.config.dlc_col] = 0
        else:
            df[self.config.dlc_col] = df[self.config.dlc_col].apply(clean_dlc_value)
        df["DLC_Norm"] = (df[self.config.dlc_col] / self.config.dlc_divisor).astype(np.float32)

        for col in [f"DATA_{i}" for i in range(8)]:
            if col not in df.columns:
                df[col] = 0.0
            else:
                df[col] = df[col].apply(safe_hex_to_int).astype(np.float32) / self.config.hex_divisor

        can_id_arr = np.array(can_id_ints.values, dtype=np.int64)
        df["ID_Bit10"] = ((can_id_arr >> 10) & 1).astype(np.float32)
        df["ID_Bit9"]  = ((can_id_arr >> 9)  & 1).astype(np.float32)
        df["ID_Bit8"]  = ((can_id_arr >> 8)  & 1).astype(np.float32)

        for str_col in (self.config.label_col, self.config.category_col, self.config.class_col):
            if str_col in df.columns:
                df[str_col] = df[str_col].astype(str).str.strip()

        df["session_id"] = self.session_id

        if self.config.id_col in df.columns:
            id_series = df[self.config.id_col].astype(str).str.strip()
            block_ids = (id_series != id_series.shift()).cumsum()
            unique_blocks = block_ids.unique()
        else:
            unique_blocks = [1]

        if len(unique_blocks) > 1 and self.session_id in ["spoofing_speed", "spoofing_rpm"]:
            print(f"  [Sub-Session Aware] Detected {len(unique_blocks)} injection streams in {self.session_id}:")
            train_parts, test_parts = [], []
            for b_id in unique_blocks:
                b_df = df[block_ids == b_id].copy().reset_index(drop=True)
                b_can_id = b_df[self.config.id_col].iloc[0] if self.config.id_col in b_df.columns else "UNKNOWN"
                n_b = len(b_df)
                n_tr = int(np.floor(n_b * self.config.train_ratio))
                n_tr = max(1, min(n_tr, n_b - 1))
                train_parts.append(b_df.iloc[:n_tr])
                test_parts.append(b_df.iloc[n_tr:])
                print(f"    • Stream ID {b_can_id}: {n_b:,} rows -> Train: {n_tr:,} | Test: {n_b - n_tr:,}")
            train_df = pd.concat(train_parts, ignore_index=True)
            test_df  = pd.concat(test_parts, ignore_index=True)
        else:
            n_train = int(np.floor(total_rows * self.config.train_ratio))
            n_train = max(1, min(n_train, total_rows - 1))
            train_df = df.iloc[:n_train].copy().reset_index(drop=True)
            test_df = df.iloc[n_train:].copy().reset_index(drop=True)
        
        meta = {
            "session_id": self.session_id,
            "raw_filename": self.file_path.name,
            "total_rows": total_rows,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "actual_train_ratio": round(len(train_df) / total_rows, 4),
            "specific_class": df[self.config.class_col].iloc[0] if self.config.class_col in df.columns else "UNKNOWN",
            "category": df[self.config.category_col].iloc[0] if self.config.category_col in df.columns else "UNKNOWN",
            "label": df[self.config.label_col].iloc[0] if self.config.label_col in df.columns else "UNKNOWN",
        }

        print(f"  Rows: {total_rows:,} -> Train: {len(train_df):,} ({meta['actual_train_ratio']:.1%}) | Test: {len(test_df):,}")
        return train_df, test_df, meta


def run_pipeline() -> dict:
    cfg = PipelineConfig()
    in_dir, out_dir = cfg.resolve_paths()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  PER-SESSION CHRONOLOGICAL SPLIT PIPELINE -- CIC-IoV2024")
    print("=" * 72)

    all_csvs = [f for f in in_dir.glob("*.csv") if not f.name.startswith((".", "._")) and "trust" not in f.name.lower()]
    if not all_csvs:
        raise FileNotFoundError(f"No valid CIC-IoV CSV files found in {in_dir}")

    raw_files = [f for f in all_csvs if not ("train" in f.name.lower() or "test" in f.name.lower())]
    if not raw_files:
        raw_files = all_csvs

    combined_train_path = out_dir / "ciciov2024_train.csv"
    combined_test_path  = out_dir / "ciciov2024_test.csv"

    manifest = {
        "dataset": "CIC-IoV2024",
        "split_strategy": "Per-Session Chronological Slice (Option A)",
        "train_ratio": cfg.train_ratio,
        "test_ratio": cfg.test_ratio,
        "sessions": {},
        "summary": {"train_files": [], "test_files": []}
    }

    all_train_dfs, all_test_dfs = [], []

    for fpath in raw_files:
        processor = SessionDataProcessor(fpath, cfg)
        train_df, test_df, meta = processor.process_and_split()
        all_train_dfs.append(train_df)
        all_test_dfs.append(test_df)

        session_id = meta["session_id"]
        train_filename = f"cic_iov2024_train_{session_id}.csv"
        test_filename  = f"cic_iov2024_test_{session_id}.csv"

        train_df.to_csv(out_dir / train_filename, index=False)
        test_df.to_csv(out_dir / test_filename, index=False)

        meta["train_file"] = train_filename
        meta["test_file"] = test_filename
        manifest["sessions"][session_id] = meta
        manifest["summary"]["train_files"].append(train_filename)
        manifest["summary"]["test_files"].append(test_filename)

    combined_train_df = pd.concat(all_train_dfs, ignore_index=True)
    combined_test_df  = pd.concat(all_test_dfs, ignore_index=True)
    combined_train_df.to_csv(combined_train_path, index=False)
    combined_test_df.to_csv(combined_test_path, index=False)

    manifest["summary"]["total_train_rows"] = len(combined_train_df)
    manifest["summary"]["total_test_rows"] = len(combined_test_df)
    manifest["summary"]["total_raw_rows"] = len(combined_train_df) + len(combined_test_df)
    manifest["summary"]["combined_train_file"] = combined_train_path.name
    manifest["summary"]["combined_test_file"] = combined_test_path.name

    manifest_path = out_dir / "split_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 72)
    print("  CIC-IOV2024 PIPELINE EXECUTION COMPLETE")
    print("=" * 72)
    print(f"  Combined Train : {combined_train_path.name} ({len(combined_train_df):,} rows)")
    print(f"  Combined Test  : {combined_test_path.name} ({len(combined_test_df):,} rows)")
    print("=" * 72 + "\n")
    return manifest

if __name__ == "__main__":
    run_pipeline()
