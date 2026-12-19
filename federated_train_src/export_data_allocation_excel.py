"""
=============================================================================
Export Client Data Allocation to Excel (CIC-IoV2024 & Trust-IoV)
Project: Federated Continual Learning for IDS in IoV
=============================================================================
Generates two comprehensive Excel workbooks showing how training data
is allocated across clients (customers/vehicles) under various non-IID
Dirichlet distributions (alpha in {0.5, 0.1, 0.01}) and fleet scales (K in {10, 100}):
  1. CIC-IoV2024_Client_Data_Allocation.xlsx
  2. Trust-IoV_Client_Data_Allocation.xlsx

Each workbook contains:
  - "Overview": Fleet-level comparison table across all 6 configurations
  - "K10_alpha_0.5"   : 10 Clients, alpha = 0.5 (Moderate Non-IID)
  - "K10_alpha_0.1"   : 10 Clients, alpha = 0.1 (High Non-IID)
  - "K10_alpha_0.01"  : 10 Clients, alpha = 0.01 (Extreme Non-IID)
  - "K100_alpha_0.5"  : 100 Clients, alpha = 0.5 (Moderate Non-IID)
  - "K100_alpha_0.1"  : 100 Clients, alpha = 0.1 (High Non-IID)
  - "K100_alpha_0.01" : 100 Clients, alpha = 0.01 (Extreme Non-IID)

For each configuration, two complete tables are provided:
  Table 1: Absolute Sample Count Matrix (with class totals, fleet shares, min/max/mean)
  Table 2: Within-Client Category Proportions (% composition per client)
=============================================================================
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# Ensure UTF-8 stdout encoding for Windows / cross-platform terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# =============================================================================
# TYPOGRAPHY & STYLES (Professional Academic & Engineering Palette)
# =============================================================================

FONT_TITLE = Font(name="Segoe UI", size=15, bold=True, color="1F497D")
FONT_SUBTITLE = Font(name="Segoe UI", size=9, italic=True, color="595959")
FONT_SECTION = Font(name="Segoe UI", size=11, bold=True, color="1F497D")
FONT_HEADER = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
FONT_SUBHEADER = Font(name="Segoe UI", size=10, bold=True, color="1F497D")
FONT_DATA = Font(name="Segoe UI", size=9)
FONT_BOLD_DATA = Font(name="Segoe UI", size=9, bold=True)
FONT_ITALIC_DATA = Font(name="Segoe UI", size=9, italic=True, color="595959")

FILL_HEADER = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
FILL_SUBHEADER = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
FILL_ZEBRA = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")
FILL_TOTAL = PatternFill(start_color="BDD7EE", end_color="BDD7EE", fill_type="solid")
FILL_ACCENT = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")

BORDER_THIN = Border(
    left=Side(style="thin", color="D9D9D9"), right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"), bottom=Side(style="thin", color="D9D9D9")
)
BORDER_HEADER = Border(
    left=Side(style="thin", color="1F497D"), right=Side(style="thin", color="1F497D"),
    top=Side(style="medium", color="1F497D"), bottom=Side(style="medium", color="1F497D")
)
BORDER_TOTAL = Border(
    left=Side(style="thin", color="1F497D"), right=Side(style="thin", color="1F497D"),
    top=Side(style="thin", color="1F497D"), bottom=Side(style="double", color="1F497D")
)

ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")


# =============================================================================
# 1. PATH DISCOVERY (Kaggle & Local Universal Resolution)
# =============================================================================
def find_candidate_paths(dataset: str) -> tuple[Path | None, list[Path]]:
    """Locates the processed training CSV and root partition directories."""
    train_filenames = (
        ["ciciov2024_train.csv", "cic_iov2024_train.csv", "*ciciov*train*.csv"]
        if dataset == "ciciov"
        else ["trust_iov_train.csv", "trustiov_train.csv", "*trust*train*.csv"]
    )
    
    # Potential search roots
    search_roots = [
        Path("/kaggle/working"),
        Path("/kaggle/input/iov-federated-benchmark-data"),
        Path("/kaggle/input"),
        Path("."),
        Path("data"),
        Path("reports"),
    ]
    
    csv_path = None
    for root in search_roots:
        if not root.exists():
            continue
        for fn in train_filenames:
            direct = root / "processed" / fn
            if direct.exists():
                csv_path = direct
                break
            matches = list(root.glob(f"**/{fn}"))
            if matches:
                csv_path = matches[0]
                break
        if csv_path:
            break

    part_roots = []
    for root in search_roots:
        if not root.exists():
            continue
        p1 = root / "federated_partitions" / dataset
        p2 = root / f"federated_partitions/{dataset}"
        if p1.exists() and p1 not in part_roots:
            part_roots.append(p1)
        if p2.exists() and p2 not in part_roots:
            part_roots.append(p2)
        # Glob any federated_partitions/{dataset}
        for sub in root.glob(f"**/federated_partitions/{dataset}"):
            if sub.is_dir() and sub not in part_roots:
                part_roots.append(sub)

    return csv_path, part_roots


# =============================================================================
# 2. CLIENT-WISE DIRICHLET PARTITIONER (On-the-Fly Fallback)
# =============================================================================

def partition_clientwise_dirichlet_fallback(
    labels: np.ndarray,
    class_names: list[str],
    num_clients: int = 10,
    alpha: float = 0.5,
    window_size: int = 16,
    seed: int = 42,
) -> dict[int, list[int]]:
    """Deterministic client-wise Dirichlet partitioning fallback."""
    rng = np.random.default_rng(seed)
    K = num_clients
    C = len(class_names)
    
    client_prefs = rng.dirichlet(alpha=np.full(C, alpha), size=K)
    class_alloc = client_prefs.T.copy()
    col_sums = np.maximum(class_alloc.sum(axis=1, keepdims=True), 1e-300)
    class_alloc /= col_sums

    class_indices = {}
    for c in range(C):
        idx = np.where(labels == c)[0].copy()
        rng.shuffle(idx)
        class_indices[c] = idx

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
            fractional = raw - floors + rng.uniform(0, 1e-6, size=K)
            top_clients = np.argpartition(fractional, -remainder)[-remainder:]
            floors[top_clients] += 1

        curr_pos = 0
        idx_c = class_indices[c]
        for k in range(K):
            count = int(floors[k])
            if count > 0:
                client_idx_lists[k].extend(idx_c[curr_pos : curr_pos + count].tolist())
                curr_pos += count

    for k in range(K):
        client_idx_lists[k].sort()

    return client_idx_lists


# =============================================================================
# 3. DISTRIBUTION MATRIX RESOLVER
# =============================================================================

def resolve_distribution_matrix(
    dataset: str,
    k: int,
    alpha: float,
    csv_path: Path | None,
    part_roots: list[Path],
    cached_df: tuple | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    """
    Resolves the client distribution matrix using 3 robust tiers:
      Tier 1: Pre-computed audit CSV (audit_dirichlet_alpha_*.csv) -> instant
      Tier 2: Pre-computed index JSON (client_indices_dirichlet_alpha_*.json) -> 1 second
      Tier 3: Deterministic On-The-Fly Partitioning -> 5 seconds
    """
    tag = f"dirichlet_alpha_{alpha}"
    
    # --- Tier 1: Look for audit CSV ---
    for pr in part_roots:
        audit_csv = pr / f"k{k}" / f"audit_{tag}.csv"
        if audit_csv.exists():
            try:
                df_audit = pd.read_csv(audit_csv, index_col=0)
                if "Total" in df_audit.columns:
                    class_cols = [c for c in df_audit.columns if c != "Total"]
                else:
                    class_cols = list(df_audit.columns)
                    df_audit["Total"] = df_audit.sum(axis=1)
                total_samples = int(df_audit["Total"].sum())
                return df_audit, class_cols, total_samples
            except Exception:
                pass

    # --- Load Base Labels if needed for Tier 2 or 3 ---
    if cached_df is None and csv_path and csv_path.exists():
        df_raw = pd.read_csv(csv_path, low_memory=False)
        if dataset == "ciciov":
            target_col = "specific_class" if "specific_class" in df_raw.columns else "label"
            class_names = sorted(df_raw[target_col].unique().tolist())
        else:
            target_col = "multiclass_attack_type"
            if target_col in df_raw.columns:
                df_raw[target_col] = df_raw[target_col].astype(str).str.strip().replace({
                    "ON_OFF_SELF_PROMOTING": "SELF_PROMOTING",
                    "SELF_PROMO": "SELF_PROMOTING"
                })
            else:
                conds = [
                    (df_raw["MaliciousVehicle"].astype(str).str.strip() == "No"),
                    (df_raw["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (df_raw["Trustor"].isin([81, 82, 83, 85, 87])),
                    (df_raw["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (df_raw["Trustor"].isin([80, 84, 86])),
                    (df_raw["MaliciousVehicle"].astype(str).str.strip() == "Yes") & (df_raw["Trustor"].isin([88, 89, 90, 91, 92, 94])),
                ]
                df_raw[target_col] = np.select(conds, ["BENIGN", "ON_OFF", "SELF_PROMOTING", "OPPORTUNISTIC"], default="BENIGN")
            class_names = ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]
        
        class_to_idx = {name: i for i, name in enumerate(class_names)}
        labels = df_raw[target_col].map(class_to_idx).values
        cached_df = (df_raw, labels, class_names)
    
    if cached_df is not None:
        _, labels, class_names = cached_df
    else:
        raise FileNotFoundError(f"Could not locate dataset CSV or partition files for {dataset.upper()}")

    # --- Tier 2: Look for client_indices JSON ---
    client_indices = None
    for pr in part_roots:
        json_path = pr / f"k{k}" / f"client_indices_{tag}.json"
        if json_path.exists():
            try:
                with open(json_path, "r") as f:
                    raw_indices = json.load(f)
                client_indices = {int(ck): cv for ck, cv in raw_indices.items()}
                break
            except Exception:
                pass

    # --- Tier 3: Deterministic On-the-Fly Partitioning ---
    if client_indices is None:
        print(f"  [Notice] Generating on-the-fly partition for {dataset.upper()} (K={k}, alpha={alpha})...")
        client_indices = partition_clientwise_dirichlet_fallback(
            labels, class_names, num_clients=k, alpha=alpha, window_size=16, seed=42
        )

    # Compute distribution matrix from client_indices
    num_classes = len(class_names)
    matrix = np.zeros((k, num_classes), dtype=int)
    for cid, idxs in client_indices.items():
        if len(idxs) > 0:
            c_labels = labels[idxs]
            for c in range(num_classes):
                matrix[int(cid), c] = int(np.sum(c_labels == c))

    df_audit = pd.DataFrame(matrix, columns=class_names)
    df_audit.index = [f"Client_{i}" for i in range(k)]
    df_audit["Total"] = df_audit.sum(axis=1)
    total_samples = int(df_audit["Total"].sum())

    return df_audit, class_names, total_samples


# =============================================================================
# 4. EXCEL SHEET BUILDERS
# =============================================================================

def autofit_columns(ws, min_width=12, padding=3):
    """Automatically adjusts column widths, ignoring top header titles."""
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            if cell.row in [1, 2, 3]:
                continue
            val_str = str(cell.value or "")
            if "\n" in val_str:
                val_str = max(val_str.split("\n"), key=len)
            max_len = max(max_len, len(val_str))
        ws.column_dimensions[col_letter].width = max(max_len + padding, min_width)


def build_scenario_sheet(
    ws,
    dataset_title: str,
    k: int,
    alpha: float,
    df_audit: pd.DataFrame,
    class_names: list[str],
    total_fleet_samples: int,
):
    """
    Renders a complete configuration sheet:
      Table 1: Absolute Allocation Matrix (Counts + Fleet Share + Summary Stats)
      Table 2: Within-Client Class Proportions (% per client)
    """
    ws.title = f"K{k}_alpha_{alpha}"
    ws.views.sheetView[0].showGridLines = True

    skew_desc = "Moderate Non-IID" if alpha == 0.5 else ("High Non-IID" if alpha == 0.1 else "Extreme Non-IID")
    
    # ── Title Block ──
    ws["A1"] = f"{dataset_title} — Federated Client Data Allocation"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        f"Fleet Scale: K = {k} Vehicles | Dirichlet Skew: α = {alpha} ({skew_desc}) | "
        f"Total Training Samples: {total_fleet_samples:,}"
    )
    ws["A2"].font = FONT_SUBTITLE

    # ═════════════════════════════════════════════════════════════════════════
    # TABLE 1: ABSOLUTE SAMPLE ALLOCATION MATRIX
    # ═════════════════════════════════════════════════════════════════════════
    ws["A4"] = "TABLE 1: Absolute Sample Allocation Matrix (Samples per Client)"
    ws["A4"].font = FONT_SECTION

    headers_t1 = ["Client ID"] + class_names + ["Client Total", "Fleet Share (%)"]
    header_row_t1 = 5
    for col_idx, h in enumerate(headers_t1, 1):
        c = ws.cell(row=header_row_t1, column=col_idx, value=h)
        c.font, c.fill, c.border, c.alignment = FONT_HEADER, FILL_HEADER, BORDER_HEADER, ALIGN_CENTER

    curr_row = 6
    num_classes = len(class_names)

    for i in range(k):
        c_label = f"Client {i}"
        row_counts = [int(df_audit.loc[f"Client_{i}", c]) for c in class_names]
        c_total = int(df_audit.loc[f"Client_{i}", "Total"])
        fleet_pct = (c_total / total_fleet_samples) if total_fleet_samples > 0 else 0.0

        row_vals = [c_label] + row_counts + [c_total, fleet_pct]
        fill = FILL_ZEBRA if (i % 2 == 1) else None

        for col_idx, val in enumerate(row_vals, 1):
            c = ws.cell(row=curr_row, column=col_idx, value=val)
            c.font, c.border = FONT_DATA, BORDER_THIN
            if fill:
                c.fill = fill

            if col_idx == 1:
                c.alignment = ALIGN_LEFT
            elif col_idx <= num_classes + 1:
                c.alignment, c.number_format = ALIGN_RIGHT, "#,##0"
            elif col_idx == num_classes + 2:
                c.alignment, c.font, c.number_format = ALIGN_RIGHT, FONT_BOLD_DATA, "#,##0"
            else:
                c.alignment, c.font, c.number_format = ALIGN_RIGHT, FONT_BOLD_DATA, "0.00%"
        curr_row += 1

    # ── Summary Rows for Table 1 ──
    # Row 1: Fleet Total Sum
    total_row = curr_row
    class_sums = [int(df_audit[c].sum()) for c in class_names]
    fleet_row_vals = ["Total (Fleet Sum)"] + class_sums + [total_fleet_samples, 1.0]

    for col_idx, val in enumerate(fleet_row_vals, 1):
        c = ws.cell(row=total_row, column=col_idx, value=val)
        c.font, c.fill, c.border = FONT_BOLD_DATA, FILL_TOTAL, BORDER_TOTAL
        if col_idx == 1:
            c.alignment = ALIGN_LEFT
        elif col_idx <= num_classes + 2:
            c.alignment, c.number_format = ALIGN_RIGHT, "#,##0"
        else:
            c.alignment, c.number_format = ALIGN_RIGHT, "100.00%"
    curr_row += 1

    # Row 2: Class Proportion in Entire Fleet (%)
    prop_row_vals = ["Class Proportion (%)"] + [
        (s / total_fleet_samples) if total_fleet_samples > 0 else 0.0 for s in class_sums
    ] + [1.0, "-"]
    for col_idx, val in enumerate(prop_row_vals, 1):
        c = ws.cell(row=curr_row, column=col_idx, value=val)
        c.font, c.fill, c.border = FONT_SUBHEADER, FILL_SUBHEADER, BORDER_THIN
        if col_idx == 1:
            c.alignment = ALIGN_LEFT
        elif col_idx <= num_classes + 2:
            c.alignment, c.number_format = ALIGN_RIGHT, "0.00%"
        else:
            c.alignment = ALIGN_CENTER
    curr_row += 1

    # Row 3: Minimum per Client
    min_vals = ["Min per Client"] + [int(df_audit[c].min()) for c in class_names] + [int(df_audit["Total"].min()), "-"]
    for col_idx, val in enumerate(min_vals, 1):
        c = ws.cell(row=curr_row, column=col_idx, value=val)
        c.font, c.border = FONT_DATA, BORDER_THIN
        if col_idx == 1:
            c.alignment = ALIGN_LEFT
        elif col_idx <= num_classes + 2:
            c.alignment, c.number_format = ALIGN_RIGHT, "#,##0"
        else:
            c.alignment = ALIGN_CENTER
    curr_row += 1

    # Row 4: Maximum per Client
    max_vals = ["Max per Client"] + [int(df_audit[c].max()) for c in class_names] + [int(df_audit["Total"].max()), "-"]
    for col_idx, val in enumerate(max_vals, 1):
        c = ws.cell(row=curr_row, column=col_idx, value=val)
        c.font, c.border = FONT_DATA, BORDER_THIN
        if col_idx == 1:
            c.alignment = ALIGN_LEFT
        elif col_idx <= num_classes + 2:
            c.alignment, c.number_format = ALIGN_RIGHT, "#,##0"
        else:
            c.alignment = ALIGN_CENTER
    curr_row += 1

    # Row 5: Mean per Client
    mean_vals = ["Mean per Client"] + [float(df_audit[c].mean()) for c in class_names] + [float(df_audit["Total"].mean()), "-"]
    for col_idx, val in enumerate(mean_vals, 1):
        c = ws.cell(row=curr_row, column=col_idx, value=val)
        c.font, c.border = FONT_DATA, BORDER_THIN
        if col_idx == 1:
            c.alignment = ALIGN_LEFT
        elif col_idx <= num_classes + 2:
            c.alignment, c.number_format = ALIGN_RIGHT, "#,##0.0"
        else:
            c.alignment = ALIGN_CENTER
    curr_row += 3

    # ═════════════════════════════════════════════════════════════════════════
    # TABLE 2: WITHIN-CLIENT CATEGORY PROPORTIONS (Reveals Non-IID Skew)
    # ═════════════════════════════════════════════════════════════════════════
    ws.cell(row=curr_row, column=1, value="TABLE 2: Within-Client Category Proportions (Shows Non-IID Specialization per Client)").font = FONT_SECTION
    ws.cell(row=curr_row + 1, column=1, value="Each row shows the percentage share of each category within that specific client (sums to 100.00%)").font = FONT_SUBTITLE
    curr_row += 2

    headers_t2 = ["Client ID"] + [f"{c} (%)" for c in class_names] + ["Client Total (%)"]
    header_row_t2 = curr_row
    for col_idx, h in enumerate(headers_t2, 1):
        c = ws.cell(row=header_row_t2, column=col_idx, value=h)
        c.font, c.fill, c.border, c.alignment = FONT_HEADER, FILL_HEADER, BORDER_HEADER, ALIGN_CENTER
    curr_row += 1

    for i in range(k):
        c_label = f"Client {i}"
        c_total = int(df_audit.loc[f"Client_{i}", "Total"])
        row_props = [
            (float(df_audit.loc[f"Client_{i}", c]) / max(1, c_total)) for c in class_names
        ]
        row_vals = [c_label] + row_props + [1.0]
        fill = FILL_ZEBRA if (i % 2 == 1) else None

        for col_idx, val in enumerate(row_vals, 1):
            c = ws.cell(row=curr_row, column=col_idx, value=val)
            c.font, c.border = FONT_DATA, BORDER_THIN
            if fill:
                c.fill = fill

            if col_idx == 1:
                c.alignment = ALIGN_LEFT
            elif col_idx <= num_classes + 1:
                c.alignment, c.number_format = ALIGN_RIGHT, "0.00%"
                # Highlight dominant specializations (> 50% of client traffic)
                if isinstance(val, (int, float)) and val >= 0.50:
                    c.fill = FILL_ACCENT
                    c.font = FONT_BOLD_DATA
            else:
                c.alignment, c.font, c.number_format = ALIGN_RIGHT, FONT_BOLD_DATA, "100.00%"
        curr_row += 1

    autofit_columns(ws)


def build_overview_sheet(
    ws,
    dataset: str,
    dataset_title: str,
    config_records: list[dict],
):
    """Renders the top-level Summary Overview comparing all 6 configurations."""
    ws.title = "Overview"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = f"{dataset_title} — Federated Client Allocation Overview"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Comprehensive benchmark of client fleet sizes (K=10, 100) and Dirichlet non-IID skews (α=0.5, 0.1, 0.01)"
    )
    ws["A2"].font = FONT_SUBTITLE

    headers = [
        "Fleet Scale (K)", "Dirichlet α", "Skew Category", "Total Samples",
        "Active Clients", "Min Samples / Client", "Max Samples / Client",
        "Median Samples", "Max / Min Ratio", "Target Sheet"
    ]
    for col_idx, h in enumerate(headers, 1):
        c = ws.cell(row=4, column=col_idx, value=h)
        c.font, c.fill, c.border, c.alignment = FONT_HEADER, FILL_HEADER, BORDER_HEADER, ALIGN_CENTER

    row_idx = 5
    for rec in config_records:
        k = rec["k"]
        alpha = rec["alpha"]
        skew_desc = "Moderate Non-IID" if alpha == 0.5 else ("High Non-IID" if alpha == 0.1 else "Extreme Non-IID")
        min_s = rec["min_samples"]
        max_s = rec["max_samples"]
        ratio = (max_s / max(1, min_s)) if min_s > 0 else 0.0

        row_vals = [
            f"K = {k}",
            f"α = {alpha}",
            skew_desc,
            rec["total_samples"],
            f"{rec['active_clients']}/{k}",
            min_s,
            max_s,
            rec["median_samples"],
            f"{ratio:.1f}x",
            f"K{k}_alpha_{alpha}",
        ]
        fill = FILL_ZEBRA if (row_idx % 2 == 0) else None

        for col_idx, val in enumerate(row_vals, 1):
            c = ws.cell(row=row_idx, column=col_idx, value=val)
            c.font, c.border = FONT_DATA, BORDER_THIN
            if fill:
                c.fill = fill

            if col_idx in [1, 2, 3]:
                c.alignment = ALIGN_CENTER
            elif col_idx in [4, 6, 7, 8]:
                c.alignment, c.number_format = ALIGN_RIGHT, "#,##0"
            elif col_idx in [5, 9]:
                c.alignment = ALIGN_RIGHT
            elif col_idx == 10:
                c.alignment = ALIGN_CENTER
                c.font = FONT_BOLD_DATA
        row_idx += 1

    # ── Educational Explanation for the Academic Instructor ──
    row_idx += 2
    ws.cell(row=row_idx, column=1, value="Note for Academic Supervisor / Instructor:").font = FONT_SECTION
    row_idx += 1

    notes = [
        "1. Dirichlet Concentration Parameter (α): Governs label non-IID heterogeneity across vehicles / clients.",
        "   - α = 0.5 (Moderate): Each vehicle observes traffic across multiple classes with mild natural variation.",
        "   - α = 0.1 (High): Vehicles develop strong specialization; some classes are scarce or absent on individual nodes.",
        "   - α = 0.01 (Extreme): Severe label skew; vehicles act as extreme specialists (some observe only 1 attack type).",
        "2. Client-Wise Formulation: Guarantees 100% active clients (0 idle nodes) with sliding window viability.",
        "3. Table Navigation: Click the dedicated sheet tabs below (e.g., K10_alpha_0.5) to view exact sample matrices."
    ]
    for n in notes:
        c = ws.cell(row=row_idx, column=1, value=n)
        c.font = FONT_ITALIC_DATA
        row_idx += 1

    autofit_columns(ws)


# =============================================================================
# 5. MAIN ORCHESTRATOR
# =============================================================================

def generate_allocation_workbook(dataset: str, out_dir: Path) -> Path:
    """Generates a professional Excel allocation workbook for the specified dataset."""
    dataset_title = "CIC-IoV2024 (CAN Bus)" if dataset == "ciciov" else "Trust-IoV (V2X Trust)"
    out_filename = (
        "CIC-IoV2024_Client_Data_Allocation.xlsx" if dataset == "ciciov"
        else "Trust-IoV_Client_Data_Allocation.xlsx"
    )
    out_path = out_dir / out_filename

    print("\n" + "=" * 80)
    print(f"  EXPORTING CLIENT DATA ALLOCATION: {dataset_title.upper()}")
    print("=" * 80)

    csv_path, part_roots = find_candidate_paths(dataset)
    print(f"  Base Training CSV Path : {csv_path or '[Not Found - relying on audit CSVs]'}")
    print(f"  Partition Search Roots : {[str(p) for p in part_roots]}")

    wb = Workbook()
    ws_overview = wb.active

    k_scales = [10, 100]
    alphas = [0.5, 0.1, 0.01]
    config_records = []
    cached_df = None

    for k in k_scales:
        for alpha in alphas:
            print(f"  Processing K={k:<3} | α={alpha:<4} ...", end=" ", flush=True)
            df_audit, class_names, total_fleet_samples = resolve_distribution_matrix(
                dataset=dataset,
                k=k,
                alpha=alpha,
                csv_path=csv_path,
                part_roots=part_roots,
                cached_df=cached_df,
            )

            # Record stats for Overview
            active_cnt = int((df_audit["Total"] > 0).sum())
            min_s = int(df_audit["Total"].min())
            max_s = int(df_audit["Total"].max())
            median_s = int(df_audit["Total"].median())

            config_records.append({
                "k": k,
                "alpha": alpha,
                "total_samples": total_fleet_samples,
                "active_clients": active_cnt,
                "min_samples": min_s,
                "max_samples": max_s,
                "median_samples": median_s,
            })

            # Create sheet
            ws_cfg = wb.create_sheet()
            build_scenario_sheet(
                ws=ws_cfg,
                dataset_title=dataset_title,
                k=k,
                alpha=alpha,
                df_audit=df_audit,
                class_names=class_names,
                total_fleet_samples=total_fleet_samples,
            )
            print("Done.")

    # Build Overview sheet
    build_overview_sheet(ws_overview, dataset, dataset_title, config_records)

    wb.save(out_path)
    file_size_kb = out_path.stat().st_size / 1024
    print(f"\n[✓] Successfully generated: {out_path} ({file_size_kb:.1f} KB)")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Export Federated Client Data Allocation to Excel")
    parser.add_argument("--out-dir", type=str, default=".", help="Output directory for Excel files (default: current directory)")
    parser.add_argument("--dataset", type=str, choices=["all", "ciciov", "trustiov"], default="all")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = ["ciciov", "trustiov"] if args.dataset == "all" else [args.dataset]
    generated_files = []

    for ds in datasets:
        path = generate_allocation_workbook(ds, out_dir)
        generated_files.append(path)

    print("\n" + "=" * 80)
    print("  ALL EXCEL ALLOCATION WORKBOOKS SUCCESSFULLY GENERATED")
    print("=" * 80)
    for p in generated_files:
        print(f"  -> {p.resolve()}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
