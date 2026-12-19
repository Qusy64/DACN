"""
=============================================================================
Task: Trust-IoV Global Chronological Split & Preprocessing Pipeline
Project: Federated Continual Learning for IDS in IoV
Dataset: Trust-IoV (V2X Trust Interaction Dataset)
=============================================================================
Description:
    Implements the 'Global Temporal Split + Class-Presence Audit' strategy for
    the Trust-IoV benchmark dataset.

    Unlike raw CAN bus packets (which are isolated per-class files), Trust-IoV
    originates from a unified, continuous V2X simulation where benign and
    malicious vehicles interacted concurrently along a shared global clock
    ('Interaction Time' from 0.702 to 49.69).

    This pipeline:
        1. Ingests 'Trust-based IoV dataset - Part 1.xlsx' (benign interactions)
           and 'Part 2.xlsx' (malicious vehicle interactions).
        2. Sanitizes column headers (stripping trailing whitespace).
        3. Re-stitches the two parts into a unified concurrent timeline.
        4. Sorts strictly chronologically by ['Interaction Time', 'Trustor', 'Trustee'].
        5. Executes a strict positional slice (first 80% Train, last 20% Test)
           WITHOUT any random row shuffling.
        6. Audits class presence to guarantee attack representation in both splits.
        7. Persists 'trust_iov_train.csv', 'trust_iov_test.csv', and a manifest.
=============================================================================
"""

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
class TrustPipelineConfig:
    """Paths and parameters for Trust-IoV data pipeline."""

    # Input paths (Kaggle vs local fallback)
    input_dir_kaggle: Path = Path("/kaggle/input/")
    input_dir_local: Path = Path("Dataset/Trust-IoV-dataset/")

    # Output paths
    output_dir_kaggle: Path = Path("/kaggle/working/processed/")
    output_dir_local: Path = Path("data/processed/")

    # Filename patterns
    part1_pattern: str = "*Part*1*.xlsx"
    part2_pattern: str = "*Part*2*.xlsx"
    train_csv_pattern: str = "*trust_iov_train*.csv"
    test_csv_pattern: str = "*trust_iov_test*.csv"

    # Splitting parameters
    train_ratio: float = 0.80
    test_ratio: float = 0.20

    # Schema definition
    time_col: str = "Interaction Time"
    trustor_col: str = "Trustor"
    trustee_col: str = "Trustee"
    target_col: str = "multiclass_attack_type"
    binary_target_col: str = "IsAttacking"
    aux_target_col: str = "MaliciousVehicle"
    state_target_col: str = "multiclass_state"

    trust_feature_cols: tuple = (
        "Experience of Interaction",
        "Frequency of Interaction",
        "Timeliness of Interaction",
        "Quality of Received Message",
        "Total Trust",
    )

    def resolve_paths(self) -> tuple[str, Path, Path, Path]:
        """
        Locates Part 1 and Part 2 Excel files OR existing pre-split CSV files.
        Returns: (source_type, path1, path2, output_dir)
        """
        # 1. Environment: Kaggle (/kaggle/input/)
        if self.input_dir_kaggle.exists():
            p1_matches = list(self.input_dir_kaggle.glob(f"**/{self.part1_pattern}")) + \
                         list(self.input_dir_kaggle.glob("**/*part*1*.xlsx")) + \
                         list(self.input_dir_kaggle.glob("**/*Part*1*.xlsx"))
            p2_matches = list(self.input_dir_kaggle.glob(f"**/{self.part2_pattern}")) + \
                         list(self.input_dir_kaggle.glob("**/*part*2*.xlsx")) + \
                         list(self.input_dir_kaggle.glob("**/*Part*2*.xlsx"))
            p1 = [p for p in p1_matches if not p.name.startswith((".", "._"))]
            p2 = [p for p in p2_matches if not p.name.startswith((".", "._"))]
            if p1 and p2:
                return "EXCEL", p1[0], p2[0], self.output_dir_kaggle

            tr = [p for p in self.input_dir_kaggle.glob(f"**/{self.train_csv_pattern}") if "ciciov" not in p.name.lower()]
            te = [p for p in self.input_dir_kaggle.glob(f"**/{self.test_csv_pattern}") if "ciciov" not in p.name.lower()]
            if tr and te:
                return "CSV", tr[0], te[0], self.output_dir_kaggle

        # 2. Environment: Local workspace fallback
        if self.input_dir_local.exists():
            p1 = list(self.input_dir_local.glob(self.part1_pattern))
            p2 = list(self.input_dir_local.glob(self.part2_pattern))
            if p1 and p2:
                return "EXCEL", p1[0], p2[0], self.output_dir_local

        local_proc = Path("data/processed/")
        if local_proc.exists():
            tr = [p for p in local_proc.glob(self.train_csv_pattern) if "ciciov" not in p.name.lower()]
            te = [p for p in local_proc.glob(self.test_csv_pattern) if "ciciov" not in p.name.lower()]
            if tr and te:
                return "CSV", tr[0], te[0], self.output_dir_local

        raise FileNotFoundError(
            f"Trust-IoV files (Excel or CSV) not found. Searched in:\n"
            f"  - {self.input_dir_kaggle}\n"
            f"  - {self.input_dir_local}\n"
            f"  - {local_proc}"
        )


# =============================================================================
# PIPELINE IMPLEMENTATION
# =============================================================================

class TrustIoVPipeline:
    """Orchestrates loading, temporal re-stitching, splitting, and persistence."""

    def __init__(self, config: TrustPipelineConfig):
        self.cfg = config
        self.source_type, self.path1, self.path2, self.output_dir = self.cfg.resolve_paths()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def engineer_multiclass_labels(df: pd.DataFrame) -> pd.DataFrame:
        """Applies multiclass state and attack type taxonomy if not already present."""
        df.columns = [c.strip() for c in df.columns]

        if df.isna().sum().sum() > 0:
            df = df.fillna(0)

        if "MaliciousVehicle" in df.columns:
            df["MaliciousVehicle"] = df["MaliciousVehicle"].astype(str).str.strip()
        if "IsAttacking" in df.columns:
            df["IsAttacking"] = df["IsAttacking"].astype(str).str.strip()
        if "Trustor" in df.columns:
            df["Trustor"] = pd.to_numeric(df["Trustor"], errors="coerce").fillna(0).astype(int)

        # 1. Behavior-State Taxonomy (3 Classes: BENIGN, STEALTHY, ACTIVE_ATTACK)
        if "multiclass_state" not in df.columns and "MaliciousVehicle" in df.columns and "IsAttacking" in df.columns:
            conditions_state = [
                (df["MaliciousVehicle"] == "No") & (df["IsAttacking"] == "No"),
                (df["MaliciousVehicle"] == "Yes") & (df["IsAttacking"] == "No"),
                (df["IsAttacking"] == "Yes"),
            ]
            choices_state = ["BENIGN", "STEALTHY", "ACTIVE_ATTACK"]
            df["multiclass_state"] = np.select(conditions_state, choices_state, default="BENIGN")

        # 2. Vehicle-Role Attack Taxonomy (4 Classes: Wang et al., 2026)
        # - BENIGN: Vehicles 0-79
        # - ON_OFF: Vehicles 81, 82, 83, 85, 87
        # - SELF_PROMOTING: Vehicles 80, 84, 86
        # - OPPORTUNISTIC: Vehicles 88, 89, 90, 91, 92, 94
        if "multiclass_attack_type" not in df.columns or df["multiclass_attack_type"].nunique() < 4:
            if "MaliciousVehicle" in df.columns and "Trustor" in df.columns:
                on_off_trustors = [81, 82, 83, 85, 87]
                self_promo_trustors = [80, 84, 86]
                opportunistic_trustors = [88, 89, 90, 91, 92, 94]

                conditions_type = [
                    (df["MaliciousVehicle"] == "No"),
                    (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin(on_off_trustors)),
                    (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin(self_promo_trustors)),
                    (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin(opportunistic_trustors)),
                ]
                choices_type = ["BENIGN", "ON_OFF", "SELF_PROMOTING", "OPPORTUNISTIC"]
                df["multiclass_attack_type"] = np.select(conditions_type, choices_type, default="BENIGN")

        return df

    def load_and_sanitize(self) -> pd.DataFrame:
        """Loads both Excel files, sanitizes headers, engineers multiclass labels, and merges them."""
        print(f"\n[Loader] Reading Part 1: {self.path1.name} ...")
        df1 = pd.read_excel(self.path1)
        df1.columns = [c.strip() for c in df1.columns]
        print(f"         Part 1 loaded: {len(df1):,} rows (Benign vehicle interactions)")

        print(f"[Loader] Reading Part 2: {self.path2.name} ...")
        df2 = pd.read_excel(self.path2)
        df2.columns = [c.strip() for c in df2.columns]
        print(f"         Part 2 loaded: {len(df2):,} rows (Malicious vehicle interactions)")

        merged_df = pd.concat([df1, df2], ignore_index=True)
        print(f"[Loader] Combined shape: {merged_df.shape} ({len(merged_df):,} rows)")

        # Verify zero nulls & engineer labels
        merged_df = self.engineer_multiclass_labels(merged_df)
        print("  [Integrity] Sanitization and multiclass label engineering complete.")
        return merged_df

    def sort_and_split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Sorts the combined dataset chronologically and cuts strictly at 80% boundary.
        """
        print(f"\n[Sorter] Re-stitching continuous timeline by ['{self.cfg.time_col}', '{self.cfg.trustor_col}', '{self.cfg.trustee_col}'] ...")
        df_sorted = df.sort_values(
            by=[self.cfg.time_col, self.cfg.trustor_col, self.cfg.trustee_col],
            ascending=[True, True, True]
        ).reset_index(drop=True)

        t_min = df_sorted[self.cfg.time_col].min()
        t_max = df_sorted[self.cfg.time_col].max()
        print(f"         Global Time Horizon: [{t_min:.4f} -> {t_max:.4f}] ({df_sorted[self.cfg.time_col].nunique():,} unique timestamps)")

        # Positional Chronological Slice (Strictly NO SHUFFLE)
        n_total = len(df_sorted)
        n_train = int(np.floor(n_total * self.cfg.train_ratio))
        n_test = n_total - n_train

        train_df = df_sorted.iloc[:n_train].copy().reset_index(drop=True)
        test_df = df_sorted.iloc[n_train:].copy().reset_index(drop=True)

        t_split_train_end = train_df[self.cfg.time_col].iloc[-1]
        t_split_test_start = test_df[self.cfg.time_col].iloc[0]

        print(f"\n[Splitter] Global Chronological Partition:")
        print(f"  Train : {len(train_df):,} rows ({len(train_df)/n_total:.2%}) | Time: [{train_df[self.cfg.time_col].min():.4f} -> {t_split_train_end:.4f}]")
        print(f"  Test  : {len(test_df):,} rows ({len(test_df)/n_total:.2%}) | Time: [{t_split_test_start:.4f} -> {test_df[self.cfg.time_col].max():.4f}]")

        manifest = self._audit_and_build_manifest(
            train_df=train_df,
            test_df=test_df,
            t_min=float(t_min),
            t_max=float(t_max),
            t_train_end=float(t_split_train_end),
            t_test_start=float(t_split_test_start)
        )
        return train_df, test_df, manifest

    def _audit_and_build_manifest(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        t_min: float = 0.0,
        t_max: float = 0.0,
        t_train_end: float = 0.0,
        t_test_start: float = 0.0,
    ) -> dict:
        """Audits multiclass distribution and builds manifest."""
        print(f"\n[Audit] Multiclass Distribution Audit ('{self.cfg.target_col}'):")
        train_counts = dict(train_df[self.cfg.target_col].value_counts())
        test_counts = dict(test_df[self.cfg.target_col].value_counts())
        all_classes = sorted(list(set(list(train_counts.keys()) + list(test_counts.keys()))))

        print(f"  Target Classes ({len(all_classes)}): {all_classes}")
        for cls in all_classes:
            tr_c = int(train_counts.get(cls, 0))
            te_c = int(test_counts.get(cls, 0))
            print(f"    • {cls:<25}: Train={tr_c:>10,} ({tr_c/len(train_df):5.2%}) | Test={te_c:>7,} ({te_c/len(test_df):5.2%})")
            if tr_c == 0 or te_c == 0:
                raise ValueError(f"[Audit ERROR] Class '{cls}' is missing from one split!")
        print("  [Audit PASS] All multiclass categories robustly populated across splits.")

        manifest = {
            "dataset": "Trust-IoV",
            "strategy": "Global Chronological Slicing (Restitched Concurrent Stream)",
            "source_type": self.source_type,
            "train_ratio": round(len(train_df) / (len(train_df) + len(test_df)), 4),
            "test_ratio": round(len(test_df) / (len(train_df) + len(test_df)), 4),
            "total_rows": len(train_df) + len(test_df),
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "time_horizon": {
                "global_min": t_min,
                "global_max": t_max,
                "train_end_time": t_train_end,
                "test_start_time": t_test_start,
            },
            "class_distribution": {
                "target_col": self.cfg.target_col,
                "train": {str(k): int(v) for k, v in train_counts.items()},
                "test": {str(k): int(v) for k, v in test_counts.items()},
            },
            "features": list(self.cfg.trust_feature_cols),
            "output_files": {
                "train": "trust_iov_train.csv",
                "test": "trust_iov_test.csv",
            }
        }
        return manifest

    def run(self) -> dict:
        """Executes full pipeline and writes CSV outputs."""
        print("=" * 72)
        print("  TRUST-IOV DATA PREPARATION PIPELINE")
        print("=" * 72)
        print(f"  Input Source Mode: {self.source_type}")
        print(f"  Input Path 1     : {self.path1.resolve()}")
        print(f"  Input Path 2     : {self.path2.resolve()}")
        print(f"  Output Directory : {self.output_dir.resolve()}")

        if self.source_type == "EXCEL":
            df = self.load_and_sanitize()
            train_df, test_df, manifest = self.sort_and_split(df)
        else:
            print(f"\n[Loader] Loading pre-split CSV files...")
            train_df = pd.read_csv(self.path1, low_memory=False)
            test_df = pd.read_csv(self.path2, low_memory=False)
            print(f"  Loaded Train CSV: {len(train_df):,} rows")
            print(f"  Loaded Test CSV : {len(test_df):,} rows")

            train_df = self.engineer_multiclass_labels(train_df)
            test_df = self.engineer_multiclass_labels(test_df)

            t_min = float(train_df[self.cfg.time_col].min()) if self.cfg.time_col in train_df.columns else 0.0
            t_max = float(test_df[self.cfg.time_col].max()) if self.cfg.time_col in test_df.columns else 0.0
            t_train_end = float(train_df[self.cfg.time_col].iloc[-1]) if self.cfg.time_col in train_df.columns else 0.0
            t_test_start = float(test_df[self.cfg.time_col].iloc[0]) if self.cfg.time_col in test_df.columns else 0.0

            manifest = self._audit_and_build_manifest(
                train_df=train_df,
                test_df=test_df,
                t_min=t_min,
                t_max=t_max,
                t_train_end=t_train_end,
                t_test_start=t_test_start
            )

        train_path = self.output_dir / "trust_iov_train.csv"
        test_path = self.output_dir / "trust_iov_test.csv"
        manifest_path = self.output_dir / "trust_iov_manifest.json"

        print(f"\n[Saver] Persisting files to: {self.output_dir.resolve()} ...")
        train_df.to_csv(train_path, index=False)
        print(f"  -> Saved {train_path.name} ({len(train_df):,} rows)")
        test_df.to_csv(test_path, index=False)
        print(f"  -> Saved {test_path.name} ({len(test_df):,} rows)")

        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"  -> Saved {manifest_path.name}")

        print("\n" + "=" * 72)
        print("  PIPELINE EXECUTION COMPLETE")
        print("=" * 72 + "\n")
        return manifest


def main():
    cfg = TrustPipelineConfig()
    pipeline = TrustIoVPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()

