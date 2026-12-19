import json
import os
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

@dataclass
class TrustPipelineConfig:
    input_dir_kaggle: Path = Path("/kaggle/input/")
    output_dir_kaggle: Path = Path("/kaggle/working/processed/")
    train_ratio: float = 0.80
    time_col: str = "Interaction Time"
    trustor_col: str = "Trustor"
    trustee_col: str = "Trustee"
    target_col: str = "multiclass_attack_type"

    def resolve_paths(self):
        p1_matches = list(self.input_dir_kaggle.glob("**/*[Pp]art*1*.xlsx"))
        p2_matches = list(self.input_dir_kaggle.glob("**/*[Pp]art*2*.xlsx"))
        p1 = [p for p in p1_matches if not p.name.startswith((".", "._"))]
        p2 = [p for p in p2_matches if not p.name.startswith((".", "._"))]
        if p1 and p2:
            return "EXCEL", p1[0], p2[0], self.output_dir_kaggle

        tr = [p for p in self.input_dir_kaggle.glob("**/*trust_iov_train*.csv")]
        te = [p for p in self.input_dir_kaggle.glob("**/*trust_iov_test*.csv")]
        if tr and te:
            return "CSV", tr[0], te[0], self.output_dir_kaggle

        raise FileNotFoundError("Trust-IoV Part 1 & Part 2 files not found in /kaggle/input/.")

class TrustIoVPipeline:
    def __init__(self, cfg: TrustPipelineConfig):
        self.cfg = cfg
        self.source_type, self.path1, self.path2, self.output_dir = self.cfg.resolve_paths()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def engineer_multiclass_labels(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [c.strip() for c in df.columns]
        if "MaliciousVehicle" in df.columns:
            df["MaliciousVehicle"] = df["MaliciousVehicle"].astype(str).str.strip()
        if "Trustor" in df.columns:
            df["Trustor"] = pd.to_numeric(df["Trustor"], errors="coerce").fillna(0).astype(int)

        if "multiclass_attack_type" not in df.columns or df["multiclass_attack_type"].nunique() < 4:
            conds = [
                (df["MaliciousVehicle"] == "No"),
                (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([81, 82, 83, 85, 87])),
                (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([80, 84, 86])),
                (df["MaliciousVehicle"] == "Yes") & (df["Trustor"].isin([88, 89, 90, 91, 92, 94])),
            ]
            choices = ["BENIGN", "ON_OFF", "SELF_PROMOTING", "OPPORTUNISTIC"]
            df["multiclass_attack_type"] = np.select(conds, choices, default="BENIGN")
        else:
            df["multiclass_attack_type"] = df["multiclass_attack_type"].astype(str).str.strip().replace({
                "ON_OFF_SELF_PROMOTING": "SELF_PROMOTING",
                "SELF_PROMO": "SELF_PROMOTING"
            })
        return df

    def run(self):
        print(f"\n[Loader] Reading: {self.path1.name} and {self.path2.name} ...")
        if self.source_type == "EXCEL":
            df1 = pd.read_excel(self.path1)
            df2 = pd.read_excel(self.path2)
            merged_df = pd.concat([df1, df2], ignore_index=True)
            merged_df = self.engineer_multiclass_labels(merged_df)

            df_sorted = merged_df.sort_values(
                by=[self.cfg.time_col, self.cfg.trustor_col, self.cfg.trustee_col]
            ).reset_index(drop=True)

            n_train = int(np.floor(len(df_sorted) * self.cfg.train_ratio))
            train_df = df_sorted.iloc[:n_train].copy().reset_index(drop=True)
            test_df = df_sorted.iloc[n_train:].copy().reset_index(drop=True)
        else:
            train_df = self.engineer_multiclass_labels(pd.read_csv(self.path1, low_memory=False))
            test_df = self.engineer_multiclass_labels(pd.read_csv(self.path2, low_memory=False))

        tr_path = self.output_dir / "trust_iov_train.csv"
        te_path = self.output_dir / "trust_iov_test.csv"
        train_df.to_csv(tr_path, index=False)
        test_df.to_csv(te_path, index=False)
        print(f"[✓] Persisted: {tr_path.name} ({len(train_df):,} rows) | {te_path.name} ({len(test_df):,} rows)")

if __name__ == "__main__":
    TrustIoVPipeline(TrustPipelineConfig()).run()
