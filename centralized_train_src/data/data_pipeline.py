"""
=============================================================================
Task 1: Per-Session Chronological Split & Preprocessing Pipeline
Project: Federated Continual Learning for IDS in IoV
Dataset: CIC-IoV2024 (Hexadecimal CAN bus data)
=============================================================================
Description:
    Implements the 'Per-Session Temporal Split + ConcatDataset' data pipeline
    for the CIC-IoV2024 CAN bus dataset.

    Because CIC-IoV2024 contains 6 isolated session captures (one per class)
    with NO unified global clock, concatenating and shuffling the raw data
    would contaminate sequential integrity and introduce synthetic transition
    artifacts across session borders.

    This pipeline:
        1. Ingests each raw session CSV independently.
        2. Applies domain-aware null handling:
           - DLC is absent in DoS attacks (empty packets) -> filled with 0.
           - DATA_0 to DATA_7 NaNs -> filled with 0.
        3. Parses hexadecimal payloads (0x00-0xFF) to decimal (0-255).
        4. Normalizes payload bytes to [0.0, 1.0] by dividing by 255.0.
        5. Executes a strict positional slice (first 80% Train, last 20% Test)
           on each session INDEPENDENTLY without row shuffling.
        6. Persists 12 distinct session CSVs (6 Train, 6 Test) plus a manifest.
=============================================================================
"""

import glob
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class PipelineConfig:
    """Pipeline paths and operational parameters."""
    # Input path: Kaggle working directory, Kaggle input, or local workspace fallback
    raw_dir: Path = Path("/kaggle/working/hexadecimal/")
    raw_dir_kaggle_input: Path = Path("/kaggle/input/ciciov2024/hexadecimal/")
    raw_dir_local: Path = Path("Dataset/CICIoV2024/hexadecimal/")

    # Output path: Kaggle working processed or local processed directory
    output_dir: Path = Path("/kaggle/working/processed/")
    output_dir_local: Path = Path("data/processed/")

    # Split parameters
    train_ratio: float = 0.80
    test_ratio: float = 0.20

    # CAN Bus Schema
    id_col: str = "ID"
    feature_cols: tuple = (
        "CAN_ID",
        "DLC_Norm",
        "DATA_0", "DATA_1", "DATA_2", "DATA_3",
        "DATA_4", "DATA_5", "DATA_6", "DATA_7",
        "ID_Bit10", "ID_Bit9", "ID_Bit8"
    )
    dlc_col: str = "DLC"
    label_col: str = "label"
    category_col: str = "category"
    class_col: str = "specific_class"

    # Normalization
    hex_divisor: float = 255.0
    can_id_divisor: float = 2047.0  # Standard 11-bit CAN arbitration ID (0x000 - 0x7FF)
    dlc_divisor: float = 8.0        # Standard max DLC value

    def resolve_paths(self) -> tuple[Path, Path]:
        """Resolves input and output directories dynamically across Kaggle and local environments."""
        # 1. Check dynamic Kaggle input directory (searches any dataset slug)
        kaggle_input_root = Path("/kaggle/input/")
        if kaggle_input_root.exists():
            candidates = list(kaggle_input_root.glob("**/*benign*.csv")) + \
                         list(kaggle_input_root.glob("**/*Benign*.csv")) + \
                         list(kaggle_input_root.glob("**/*DoS*.csv")) + \
                         list(kaggle_input_root.glob("**/*dos*.csv"))
            matches = list({p.parent for p in candidates if "trust" not in p.name.lower() and not p.name.startswith((".", "._"))})
            if matches:
                return matches[0], self.output_dir

        # 2. Check explicit Kaggle working directory
        if self.raw_dir.exists() and any(self.raw_dir.glob("*.csv")):
            return self.raw_dir, self.output_dir

        # 3. Check explicit Kaggle input subpath
        if self.raw_dir_kaggle_input.exists() and any(self.raw_dir_kaggle_input.glob("*.csv")):
            return self.raw_dir_kaggle_input, self.output_dir

        # 4. Local workspace fallback
        if self.raw_dir_local.exists() and any(self.raw_dir_local.glob("*.csv")):
            return self.raw_dir_local, self.output_dir_local

        # Default fallback
        return self.raw_dir, self.output_dir



# =============================================================================
# DOMAIN HELPERS
# =============================================================================

def safe_can_id_to_float(val, divisor: float = 2047.0) -> float:
    """
    Parses CAN Arbitration ID to a normalized float in [0.0, 1.0].
    Handles hex strings (e.g., '158', '000001DC', '041', '123'), integers, and NaNs.
    Standard 11-bit CAN ID range is 0x000 to 0x7FF (0 to 2047).
    """
    if pd.isna(val):
        return 0.0
    s = str(val).strip()
    if s == "" or s == "0":
        return 0.0
    if s.endswith(".0"):
        s = s[:-2]
    try:
        can_id_int = int(s, 16)
        return float(can_id_int) / divisor
    except ValueError:
        try:
            return float(s) / divisor
        except ValueError:
            return 0.0


def safe_can_id_to_int(val) -> int:
    """
    Parses CAN Arbitration ID to a raw integer value.
    Used for bitwise feature extraction (priority bits 10, 9, 8).
    """
    if pd.isna(val):
        return 0
    s = str(val).strip()
    if s == "" or s == "0":
        return 0
    if s.endswith(".0"):
        s = s[:-2]
    try:
        return int(s, 16)
    except ValueError:
        try:
            return int(float(s))
        except ValueError:
            return 0


def safe_hex_to_int(val) -> int:
    """
    Parses a single hex payload cell to an integer in [0, 255].
    Gracefully handles NaN, 0, whitespace, and hex strings.
    """
    if pd.isna(val):
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip()
    if s == "" or s == "0":
        return 0
    try:
        return int(s, 16)
    except ValueError:
        return 0


def clean_dlc_value(val) -> int:
    """
    Parses CAN DLC column. Raw benign/spoofing files format DLC as '[8]'.
    DoS files omit DLC entirely.
    """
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


def get_session_identifier(filename: str) -> str:
    """
    Normalizes a raw CSV filename into a standardized session tag.
    Examples:
        'hexadecimal_benign.csv'                 -> 'benign'
        'hexadecimal_DoS.csv'                    -> 'dos'
        'hexadecimal_spoofing-GAS.csv'           -> 'spoofing_gas'
        'hexadecimal_spoofing-RPM.csv'           -> 'spoofing_rpm'
        'hexadecimal_spoofing-SPEED.csv'         -> 'spoofing_speed'
        'hexadecimal_spoofing-STEERING_WHEEL.csv'-> 'spoofing_steering_wheel'
    """
    stem = Path(filename).stem
    if stem.startswith("hexadecimal_"):
        stem = stem[len("hexadecimal_"):]
    stem = stem.replace("-", "_").lower()
    return stem


# =============================================================================
# DATA PREPROCESSOR & SPLITTER
# =============================================================================

class SessionDataProcessor:
    """Processes an individual CAN bus session CSV file."""

    def __init__(self, file_path: Path, config: PipelineConfig):
        self.file_path = file_path
        self.config = config
        self.session_id = get_session_identifier(file_path.name)

    def process_and_split(self) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Loads the session CSV, cleans features, and performs chronological slice.

        Returns:
            train_df, test_df, metadata_dict
        """
        print(f"\n[{self.session_id.upper()}] Loading {self.file_path.name}...")
        df = pd.read_csv(self.file_path, low_memory=False)
        total_rows = len(df)

        # 1. Handle CAN Arbitration ID (normalized continuous + raw integer for bit extraction)
        if self.config.id_col in df.columns:
            can_id_ints = df[self.config.id_col].apply(safe_can_id_to_int)
            df["CAN_ID"] = (can_id_ints / self.config.can_id_divisor).astype(np.float32)
        elif "CAN_ID" in df.columns:
            df["CAN_ID"] = df["CAN_ID"].astype(np.float32)
            can_id_ints = (df["CAN_ID"] * self.config.can_id_divisor).round().astype(int)
        else:
            df["CAN_ID"] = 0.0
            can_id_ints = pd.Series(0, index=df.index)

        # 2. Handle DLC column (absent in DoS)
        if self.config.dlc_col not in df.columns:
            df[self.config.dlc_col] = 0
        else:
            df[self.config.dlc_col] = df[self.config.dlc_col].apply(clean_dlc_value)

        # 3. Normalize DLC to [0.0, 1.0] — Critical for DoS (DLC=0) vs normal traffic (DLC=8)
        df["DLC_Norm"] = (df[self.config.dlc_col] / self.config.dlc_divisor).astype(np.float32)

        # 4. Handle Payload (DATA_0 to DATA_7)
        for col in [f"DATA_{i}" for i in range(8)]:
            if col not in df.columns:
                df[col] = 0.0
            else:
                # fillna(0) -> hex decode -> normalize to [0.0, 1.0]
                df[col] = df[col].apply(safe_hex_to_int).astype(np.float32) / self.config.hex_divisor

        # 5. Extract CAN_ID high bits (11-bit priority structure: bits 10, 9, 8)
        # These group CAN IDs into 8 priority bands for coarse semantic discrimination
        can_id_arr = np.array(can_id_ints.values, dtype=np.int64)
        df["ID_Bit10"] = ((can_id_arr >> 10) & 1).astype(np.float32)
        df["ID_Bit9"]  = ((can_id_arr >> 9)  & 1).astype(np.float32)
        df["ID_Bit8"]  = ((can_id_arr >> 8)  & 1).astype(np.float32)

        # 6. Clean string columns
        for str_col in (self.config.label_col, self.config.category_col, self.config.class_col):
            if str_col in df.columns:
                df[str_col] = df[str_col].astype(str).str.strip()

        # Add session tag for global traceability
        df["session_id"] = self.session_id

        # 5. Sub-Session Aware Strict Chronological Split (NO RANDOM SHUFFLE)
        # Multi-injection sessions (SPEED: 158 vs 201; RPM: 1DC vs 201) contain concatenated
        # sub-sessions with distinct CAN Arbitration IDs. Splitting purely at the 80% mark
        # causes a 100% covariate shift (e.g., 100% of ID 158 into train, 100% of ID 201 into test).
        # We split each contiguous sub-session block 80/20 chronologically to ensure both
        # attack injection streams are represented across historical train and future test.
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
                print(f"    • Stream ID {b_can_id}: {n_b:,} rows -> Train: {n_tr:,} (80%) | Test: {n_b - n_tr:,} (20%)")
            train_df = pd.concat(train_parts, ignore_index=True)
            test_df  = pd.concat(test_parts, ignore_index=True)
            n_train  = len(train_df)
            n_test   = len(test_df)
        else:
            n_train = int(np.floor(total_rows * self.config.train_ratio))
            n_train = max(1, min(n_train, total_rows - 1))
            n_test = total_rows - n_train
            train_df = df.iloc[:n_train].copy().reset_index(drop=True)
            test_df = df.iloc[n_train:].copy().reset_index(drop=True)

        meta = {
            "session_id": self.session_id,
            "raw_filename": self.file_path.name,
            "total_rows": total_rows,
            "train_rows": n_train,
            "test_rows": n_test,
            "actual_train_ratio": round(n_train / total_rows, 4),
            "specific_class": df[self.config.class_col].iloc[0] if self.config.class_col in df.columns else "UNKNOWN",
            "category": df[self.config.category_col].iloc[0] if self.config.category_col in df.columns else "UNKNOWN",
            "label": df[self.config.label_col].iloc[0] if self.config.label_col in df.columns else "UNKNOWN",
        }

        print(f"  Rows: {total_rows:,} -> Train: {n_train:,} ({meta['actual_train_ratio']:.1%}) | Test: {n_test:,}")
        return train_df, test_df, meta


# =============================================================================
# PIPELINE ORCHESTRATOR
# =============================================================================

def run_pipeline(cfg: PipelineConfig = None) -> dict:
    """Executes the per-session split pipeline across all raw CSV files."""
    if cfg is None:
        cfg = PipelineConfig()
    in_dir, out_dir = cfg.resolve_paths()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  PER-SESSION CHRONOLOGICAL SPLIT PIPELINE -- CIC-IoV2024")
    print("=" * 72)
    print(f"  Input  Directory : {in_dir.resolve()}")
    print(f"  Output Directory : {out_dir.resolve()}")
    print(f"  Train Ratio      : {cfg.train_ratio:.0%}")
    print(f"  Test  Ratio      : {cfg.test_ratio:.0%}")
    print("=" * 72)

    # Filter all CSV files, strictly excluding metadata and trust files
    all_csvs = [f for f in in_dir.glob("*.csv") if not f.name.startswith((".", "._")) and "trust" not in f.name.lower()]

    if not all_csvs:
        raise FileNotFoundError(f"No valid CIC-IoV CSV files found in {in_dir}")

    # Check if raw files exist
    raw_files = [f for f in all_csvs if not ("train" in f.name.lower() or "test" in f.name.lower()) and "ciciov" not in f.name.lower()]
    existing_train = sorted([f for f in all_csvs if "train" in f.name.lower() and "ciciov2024_train.csv" not in f.name])
    existing_test = sorted([f for f in all_csvs if "test" in f.name.lower() and "ciciov2024_test.csv" not in f.name])

    combined_train_filename = "ciciov2024_train.csv"
    combined_test_filename = "ciciov2024_test.csv"
    combined_train_path = out_dir / combined_train_filename
    combined_test_path = out_dir / combined_test_filename

    manifest = {
        "dataset": "CIC-IoV2024",
        "split_strategy": "Sub-Session Aware Per-Session Chronological Slice",
        "train_ratio": cfg.train_ratio,
        "test_ratio": cfg.test_ratio,
        "sessions": {},
        "summary": {
            "total_raw_rows": 0,
            "total_train_rows": 0,
            "total_test_rows": 0,
            "train_files": [],
            "test_files": [],
            "combined_train_file": combined_train_filename,
            "combined_test_file": combined_test_filename,
        }
    }

    if len(raw_files) >= 6:
        print(f"\n[Ingest] Processing {len(raw_files)} raw session captures with Sub-Session Aware Temporal Splitting...")
        all_train_dfs = []
        all_test_dfs = []

        for fpath in sorted(raw_files):
            processor = SessionDataProcessor(fpath, cfg)
            train_df, test_df, meta = processor.process_and_split()

            all_train_dfs.append(train_df)
            all_test_dfs.append(test_df)

            session_id = meta["session_id"]
            train_filename = f"cic_iov2024_train_{session_id}.csv"
            test_filename = f"cic_iov2024_test_{session_id}.csv"

            train_save_path = out_dir / train_filename
            test_save_path = out_dir / test_filename

            train_df.to_csv(train_save_path, index=False)
            test_df.to_csv(test_save_path, index=False)

            meta["train_file"] = train_filename
            meta["test_file"] = test_filename
            manifest["sessions"][session_id] = meta

            manifest["summary"]["train_files"].append(train_filename)
            manifest["summary"]["test_files"].append(test_filename)

    elif len(existing_train) == 6 and len(existing_test) == 6:
        print("\n[Auto-Detection] Found 12 already-split session partitions in input directory.")
        print("  Checking for CAN_ID and aggregating partitions...")

        all_train_dfs = [pd.read_csv(f, low_memory=False) for f in existing_train]
        all_test_dfs = [pd.read_csv(f, low_memory=False) for f in existing_test]

        # Ensure all v5 features exist in pre-split partitions
        for df_list in (all_train_dfs, all_test_dfs):
            for df in df_list:
                # CAN_ID (normalized continuous)
                if "CAN_ID" not in df.columns:
                    if cfg.id_col in df.columns:
                        can_id_ints = df[cfg.id_col].apply(safe_can_id_to_int)
                        df["CAN_ID"] = (can_id_ints / cfg.can_id_divisor).astype(np.float32)
                    else:
                        df["CAN_ID"] = 0.0
                        can_id_ints = pd.Series(0, index=df.index)
                else:
                    can_id_ints = (df["CAN_ID"] * cfg.can_id_divisor).round().astype(int)

                # DLC_Norm (critical for DoS discrimination)
                if "DLC_Norm" not in df.columns:
                    if cfg.dlc_col in df.columns:
                        df["DLC_Norm"] = (df[cfg.dlc_col].apply(clean_dlc_value) / cfg.dlc_divisor).astype(np.float32)
                    else:
                        df["DLC_Norm"] = 0.0

                # CAN_ID high bits (priority band grouping)
                if "ID_Bit10" not in df.columns:
                    can_id_arr = np.array(can_id_ints.values, dtype=np.int64)
                    df["ID_Bit10"] = ((can_id_arr >> 10) & 1).astype(np.float32)
                    df["ID_Bit9"]  = ((can_id_arr >> 9)  & 1).astype(np.float32)
                    df["ID_Bit8"]  = ((can_id_arr >> 8)  & 1).astype(np.float32)

        for f, df in zip(existing_train, all_train_dfs):
            manifest["summary"]["train_files"].append(f.name)
            s_id = f.name.replace("cic_iov2024_train_", "").replace(".csv", "")
            manifest["sessions"][s_id] = {
                "session_id": s_id,
                "train_file": f.name,
                "train_rows": len(df),
            }
            target = out_dir / f.name
            df.to_csv(target, index=False)

        for f, df in zip(existing_test, all_test_dfs):
            manifest["summary"]["test_files"].append(f.name)
            s_id = f.name.replace("cic_iov2024_test_", "").replace(".csv", "")
            if s_id in manifest["sessions"]:
                manifest["sessions"][s_id]["test_file"] = f.name
                manifest["sessions"][s_id]["test_rows"] = len(df)
            target = out_dir / f.name
            df.to_csv(target, index=False)
    # Aggregate into two combined files (Supervisor requirement)
    print(f"\n[Aggregator] Merging partitions into two combined files:")
    combined_train_df = pd.concat(all_train_dfs, ignore_index=True)
    combined_test_df = pd.concat(all_test_dfs, ignore_index=True)
    combined_train_df.to_csv(combined_train_path, index=False)
    combined_test_df.to_csv(combined_test_path, index=False)

    manifest["summary"]["total_train_rows"] = len(combined_train_df)
    manifest["summary"]["total_test_rows"] = len(combined_test_df)
    manifest["summary"]["total_raw_rows"] = len(combined_train_df) + len(combined_test_df)

    print(f"  Combined Train : {combined_train_path.name} ({len(combined_train_df):,} rows)")
    print(f"  Combined Test  : {combined_test_path.name} ({len(combined_test_df):,} rows)")

    manifest["summary"]["combined_train_file"] = combined_train_filename
    manifest["summary"]["combined_test_file"] = combined_test_filename

    # Save manifest JSON
    manifest_path = out_dir / "split_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 72)
    print("  PIPELINE EXECUTION COMPLETE")
    print("=" * 72)
    tot = manifest["summary"]["total_raw_rows"]
    tr = manifest["summary"]["total_train_rows"]
    te = manifest["summary"]["total_test_rows"]
    print(f"  Total Rows Ingested : {tot:,}")
    print(f"  Total Train Rows    : {tr:,} ({tr/tot:.2%})")
    print(f"  Total Test  Rows    : {te:,} ({te/tot:.2%})")
    print(f"  Combined Files      : {combined_train_filename}, {combined_test_filename}")
    print(f"  Session Partitions  : 12 CSVs (6 train, 6 test)")
    print(f"  Manifest written to : {manifest_path.resolve()}")
    print("=" * 72 + "\n")

    return manifest


if __name__ == "__main__":
    run_pipeline()
