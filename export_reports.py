"""
=============================================================================
Task    : Automated Federated Learning Excel Report Generator
Project : Federated Continual Learning for IDS in IoV
Datasets: CIC-IoV2024 (CAN Bus) & Trust-IoV (V2X Trust)
=============================================================================
Output Workbooks:
    1. CIC-IoV2024_Federated_Report.xlsx
    2. Trust-IoV_Federated_Report.xlsx

Workbook Architecture:
    - 'Overall' Sheet:
        * Section 1: Master Final Round Benchmark Summary across all evaluated methods,
          fleet sizes (K=10, K=100), and Dirichlet skews (alpha=0.5, 0.1, 0.01).
        * Section 2: Comprehensive Per-Class Performance Breakdown across all models
          and Dirichlet skews (BENIGN, ON_OFF, OPPORTUNISTIC, SELF_PROMOTING).
        * Section 3: Peak vs. Final Round Convergence & Stability Comparison.
    - 'Confusion Matrix' Sheet (Dedicated Visual Dashboard):
        * Full-fidelity 4x4 (Trust-IoV) and 6x6 (CIC-IoV2024) empirical confusion matrices.
        * Styled with soft sage green for True Positives, pastel coral for misclassifications,
          and muted text for zero cells.
        * Accompanied by per-class precision, recall, F1, and support KPI badges.
    - Method-Specific Sheets:
        * 'StandardMLP_K10', 'Standard1DCNN_K10', 'StandardGRU_K10'
        * 'StandardMLP_K100', 'Standard1DCNN_K100', 'StandardGRU_K100'
        * Multi-round convergence trajectories (Rounds 1 to R).
=============================================================================
"""

import argparse
import glob
import json
import os
from pathlib import Path
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


# =============================================================================
# STYLING DEFINITIONS
# =============================================================================

FONT_TITLE = Font(name="Segoe UI", size=14, bold=True, color="1F497D")
FONT_SUBTITLE = Font(name="Segoe UI", size=10, italic=True, color="595959")
FONT_SECTION = Font(name="Segoe UI", size=11, bold=True, color="1F497D")
FONT_HEADER = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
FONT_SUBHEADER = Font(name="Segoe UI", size=10, bold=True, color="1F497D")
FONT_DATA = Font(name="Segoe UI", size=10)
FONT_BOLD_DATA = Font(name="Segoe UI", size=10, bold=True)
FONT_MUTED = Font(name="Segoe UI", size=9, italic=True, color="7F7F7F")

# Card & Matrix Styles
FONT_CARD_HEADER = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
FONT_BADGE = Font(name="Segoe UI", size=9.5, italic=True, bold=True, color="1F497D")
FONT_TP = Font(name="Segoe UI", size=10, bold=True, color="276A3C")
FONT_ERROR = Font(name="Segoe UI", size=10, bold=True, color="C00000")
FONT_ZERO = Font(name="Segoe UI", size=10, color="8C8C8C")

FILL_HEADER = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
FILL_SUBHEADER = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
FILL_ZEBRA = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")
FILL_CARD_HEADER = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
FILL_BADGE = PatternFill(start_color="EAEEF7", end_color="EAEEF7", fill_type="solid")
FILL_TP = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")       # Soft Sage Green
FILL_ERROR = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")    # Soft Peach / Coral
FILL_WHITE = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

BORDER_THIN = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)
BORDER_HEADER = Border(
    left=Side(style="thin", color="1F497D"),
    right=Side(style="thin", color="1F497D"),
    top=Side(style="medium", color="1F497D"),
    bottom=Side(style="medium", color="1F497D"),
)
BORDER_CARD = Border(
    left=Side(style="medium", color="1F497D"),
    right=Side(style="medium", color="1F497D"),
    top=Side(style="medium", color="1F497D"),
    bottom=Side(style="medium", color="1F497D"),
)

ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")


# =============================================================================
# DATA INGESTION & DISCOVERY
# =============================================================================

def discover_results(dataset: str, base_dirs: list[Path]) -> dict:
    """
    Scans candidate directories for benchmark JSON files:
    fedavg_benchmark_results_{model}_k{clients}.json
    Returns a nested dict: results[k_clients][model][mode] = data
    """
    structured_results = {}

    for base_dir in base_dirs:
        matches = list(base_dir.glob(f"**/*{dataset}*/**/fedavg_benchmark_results_*.json"))
        if not matches:
            matches = list(base_dir.glob("**/fedavg_benchmark_results_*.json"))

        for json_file in matches:
            try:
                with open(json_file, "r") as f:
                    content = json.load(f)

                for mode, mode_data in content.items():
                    if mode_data.get("dataset", "").lower() != dataset.lower():
                        continue

                    k_clients = mode_data.get("num_clients", 10)
                    model = mode_data.get("model", "Unknown")

                    if k_clients not in structured_results:
                        structured_results[k_clients] = {}
                    if model not in structured_results[k_clients]:
                        structured_results[k_clients][model] = {}

                    structured_results[k_clients][model][mode] = mode_data
            except Exception as e:
                print(f"  [Warning] Failed to parse {json_file}: {e}")

    return structured_results


# =============================================================================
# WORKSHEET BUILDERS
# =============================================================================

def autofit_columns(ws, min_width=10, padding=3):
    """Automatically adjusts column widths for optimal reading."""
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or "")
            if "\n" in val_str:
                val_str = max(val_str.split("\n"), key=len)
            max_len = max(max_len, len(val_str))
        ws.column_dimensions[col_letter].width = max(max_len + padding, min_width)


def build_overall_sheet(ws, dataset: str, structured_results: dict):
    """
    Builds the 'Overall' master summary worksheet reporting:
    1. Overall performance metrics across all models, fleet sizes, and alpha levels.
    2. Per-class performance breakdown for all classes across models and skews.
    3. Peak round vs. final round stability comparison.
    """
    ws.title = "Overall"
    ws.views.sheetView[0].showGridLines = True

    ds_name = "CIC-IoV2024 (In-Vehicle CAN Bus)" if dataset == "ciciov" else "Trust-IoV (Inter-Vehicle V2X)"
    test_samples = "281,558 Dense Test Windows (W=16)" if dataset == "ciciov" else "39,251 Dense Test Windows (W=16)"
    total_rounds = "10 Communication Rounds" if dataset == "ciciov" else "30 Communication Rounds"

    # Title Block
    ws["A1"] = f"{ds_name} — Federated Learning Master Benchmark Report"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = f"Evaluation Protocol: {total_rounds}, 1 Local Epoch/Round, {test_samples}, Canonical Class-Balanced Focal Loss"
    ws["A2"].font = FONT_SUBTITLE

    # -------------------------------------------------------------------------
    # Section 1: Final Round Performance Summary (Overall Assessment)
    # -------------------------------------------------------------------------
    ws["A4"] = "1. Final Round Performance Summary Across All Evaluated Methods (Overall Assessment)"
    ws["A4"].font = FONT_SECTION

    headers = [
        "Method / Model", "Fleet Size (K)", "Partition Skew", "Final Round",
        "Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score",
        "Micro F1-Score", "Weighted F1", "MCC", "Macro FPR", "Final Test Loss", "Final Train Loss"
    ]

    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=5, column=col_idx, value=h)
        cell.font = FONT_HEADER
        cell.fill = FILL_HEADER
        cell.border = BORDER_HEADER
        cell.alignment = ALIGN_CENTER

    row_idx = 6
    k_scales = sorted(structured_results.keys())
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU"]
    mode_order = ["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"]

    for k in k_scales:
        for model in model_order:
            if model not in structured_results[k]:
                continue
            for mode in mode_order:
                if mode not in structured_results[k][model]:
                    continue

                m_data = structured_results[k][model][mode]
                final_m = m_data.get("final_metrics") or m_data.get("best_metrics", {})
                alpha_str = mode.replace("dirichlet_alpha_", "Dirichlet α = ")

                row_vals = [
                    model,
                    f"K = {k}",
                    alpha_str,
                    final_m.get("round", "Final"),
                    final_m.get("accuracy", 0.0),
                    final_m.get("macro_precision", 0.0),
                    final_m.get("macro_recall", 0.0),
                    final_m.get("macro_f1", 0.0),
                    final_m.get("micro_f1", 0.0),
                    final_m.get("weighted_f1", 0.0),
                    final_m.get("mcc", 0.0),
                    final_m.get("macro_fpr", 0.0),
                    final_m.get("loss", 0.0),
                    final_m.get("train_loss", 0.0),
                ]

                fill_to_apply = FILL_ZEBRA if (row_idx % 2 == 0) else None

                for col_idx, val in enumerate(row_vals, start=1):
                    cell = ws.cell(row=row_idx, column=col_idx, value=val)
                    cell.font = FONT_DATA
                    cell.border = BORDER_THIN
                    if fill_to_apply:
                        cell.fill = fill_to_apply

                    if col_idx in [1, 2, 3]:
                        cell.alignment = ALIGN_LEFT
                    elif col_idx == 4:
                        cell.alignment = ALIGN_CENTER
                    elif col_idx == 5:
                        cell.alignment = ALIGN_RIGHT
                        cell.number_format = "0.00%"
                    elif col_idx in [6, 7, 8, 9, 10, 11, 12]:
                        cell.alignment = ALIGN_RIGHT
                        cell.number_format = "0.0000"
                    elif col_idx in [13, 14]:
                        cell.alignment = ALIGN_RIGHT
                        cell.number_format = "0.0000"

                row_idx += 1

    # -------------------------------------------------------------------------
    # Section 2: Comprehensive Per-Class Performance Breakdown
    # -------------------------------------------------------------------------
    row_idx += 2
    ws.cell(row=row_idx, column=1, value="2. Per-Class Benchmark Performance Breakdown Across Architectures & Non-IID Skews").font = FONT_SECTION
    row_idx += 1

    headers_pc = [
        "Method / Model", "Fleet Size (K)", "Partition Skew", "Class Name",
        "Precision", "Recall", "F1-Score", "False Alarm Rate (FPR)", "Miss Rate (FNR)", "Test Support"
    ]
    for col_idx, h in enumerate(headers_pc, start=1):
        cell = ws.cell(row=row_idx, column=col_idx, value=h)
        cell.font = FONT_HEADER
        cell.fill = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
        cell.border = BORDER_HEADER
        cell.alignment = ALIGN_CENTER
    row_idx += 1

    block_counter = 0
    for k in k_scales:
        for model in model_order:
            if model not in structured_results[k]:
                continue
            for mode in mode_order:
                if mode not in structured_results[k][model]:
                    continue

                m_data = structured_results[k][model][mode]
                final_m = m_data.get("final_metrics") or m_data.get("best_metrics", {})
                per_class = final_m.get("per_class", {})
                alpha_str = mode.replace("dirichlet_alpha_", "Dirichlet α = ")

                fill_block = FILL_ZEBRA if (block_counter % 2 == 1) else None
                block_counter += 1

                for c_name, c_metrics in per_class.items():
                    pc_row = [
                        model,
                        f"K = {k}",
                        alpha_str,
                        c_name,
                        c_metrics.get("precision", 0.0),
                        c_metrics.get("recall", 0.0),
                        c_metrics.get("f1-score", 0.0),
                        c_metrics.get("FPR", 0.0),
                        c_metrics.get("FNR", 0.0),
                        c_metrics.get("support", 0),
                    ]

                    for col_idx, val in enumerate(pc_row, start=1):
                        cell = ws.cell(row=row_idx, column=col_idx, value=val)
                        cell.font = FONT_DATA
                        cell.border = BORDER_THIN
                        if fill_block:
                            cell.fill = fill_block

                        if col_idx in [1, 2, 3]:
                            cell.alignment = ALIGN_LEFT
                        elif col_idx == 4:
                            cell.alignment = ALIGN_LEFT
                            cell.font = FONT_BOLD_DATA
                        elif col_idx in [5, 6, 7, 8, 9]:
                            cell.alignment = ALIGN_RIGHT
                            cell.number_format = "0.0000"
                        elif col_idx == 10:
                            cell.alignment = ALIGN_RIGHT
                            cell.number_format = "#,##0"

                    row_idx += 1

    # -------------------------------------------------------------------------
    # Section 3: Peak vs Final Round Convergence Audit
    # -------------------------------------------------------------------------
    row_idx += 2
    ws.cell(row=row_idx, column=1, value="3. Peak Round vs. Final Round Stability Comparison").font = FONT_SECTION
    row_idx += 1

    headers_comp = [
        "Method / Model", "Fleet (K)", "Partition Skew",
        "Peak Round", "Peak Macro-F1", "Final Round", "Final Macro-F1", "F1 Retention Δ (%)"
    ]
    for col_idx, h in enumerate(headers_comp, start=1):
        cell = ws.cell(row=row_idx, column=col_idx, value=h)
        cell.font = FONT_SUBHEADER
        cell.fill = FILL_SUBHEADER
        cell.border = BORDER_HEADER
        cell.alignment = ALIGN_CENTER

    row_idx += 1
    for k in k_scales:
        for model in model_order:
            if model not in structured_results[k]:
                continue
            for mode in mode_order:
                if mode not in structured_results[k][model]:
                    continue
                m_data = structured_results[k][model][mode]
                best_m = m_data.get("best_metrics", {})
                final_m = m_data.get("final_metrics") or best_m

                peak_f1 = best_m.get("macro_f1", 0.0)
                final_f1 = final_m.get("macro_f1", 0.0)
                delta_pct = (final_f1 / max(peak_f1, 1e-8)) * 100.0

                comp_vals = [
                    model, f"K = {k}", mode.replace("dirichlet_alpha_", "Dirichlet α = "),
                    f"Round {best_m.get('round', 1)}", peak_f1,
                    f"Round {final_m.get('round', 10)}", final_f1, delta_pct
                ]

                for col_idx, val in enumerate(comp_vals, start=1):
                    cell = ws.cell(row=row_idx, column=col_idx, value=val)
                    cell.font = FONT_DATA
                    cell.border = BORDER_THIN
                    if col_idx in [1, 2, 3]:
                        cell.alignment = ALIGN_LEFT
                    elif col_idx in [4, 6]:
                        cell.alignment = ALIGN_CENTER
                    elif col_idx in [5, 7]:
                        cell.alignment = ALIGN_RIGHT
                        cell.number_format = "0.0000"
                    elif col_idx == 8:
                        cell.alignment = ALIGN_RIGHT
                        cell.number_format = "0.00%"

                row_idx += 1

    autofit_columns(ws)


def build_confusion_matrix_sheet(ws, dataset: str, structured_results: dict):
    """
    Builds a dedicated, beautifully styled 'Confusion Matrix' worksheet.
    Renders empirical confusion matrices with:
    - Card banner with model, fleet size, alpha, and final round.
    - KPI metric callout badges (Accuracy, Macro-F1, Micro-F1, MCC, Macro-FPR).
    - Color-coded cells: Soft Sage Green for True Positives, Pastel Coral for errors,
      muted gray for zeroes.
    - Accompanying per-class metrics table side-by-side for direct cross-reference.
    """
    ws.title = "Confusion Matrix"
    ws.views.sheetView[0].showGridLines = True

    ds_name = "CIC-IoV2024 (In-Vehicle CAN Bus)" if dataset == "ciciov" else "Trust-IoV (Inter-Vehicle V2X)"
    cm_dim = "6 × 6" if dataset == "ciciov" else "4 × 4"

    # Title Block
    ws["A1"] = f"{ds_name} — Empirical Final Round Confusion Matrices ({cm_dim})"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = f"Empirical classification distributions and error matrices across models and Non-IID Dirichlet skews"
    ws["A2"].font = FONT_SUBTITLE

    curr_row = 4
    k_scales = sorted(structured_results.keys())
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU"]
    mode_order = [
        ("dirichlet_alpha_0.5", "Dirichlet Non-IID (α = 0.5 — Moderate Skew)"),
        ("dirichlet_alpha_0.1", "Dirichlet Non-IID (α = 0.1 — Severe Skew)"),
        ("dirichlet_alpha_0.01", "Dirichlet Non-IID (α = 0.01 — Extreme Pathological Skew)"),
    ]

    for k in k_scales:
        for model in model_order:
            if model not in structured_results[k]:
                continue
            for mode_key, mode_title in mode_order:
                if mode_key not in structured_results[k][model]:
                    continue

                m_data = structured_results[k][model][mode_key]
                final_m = m_data.get("final_metrics") or m_data.get("best_metrics", {})
                cm = final_m.get("confusion_matrix", [])
                per_class = final_m.get("per_class", {})

                if not cm or len(cm) == 0:
                    continue

                class_names = list(per_class.keys()) if per_class else [f"Class_{i}" for i in range(len(cm))]
                n_cls = len(class_names)
                round_num = final_m.get("round", "Final")

                # 1. Card Header Banner
                banner_text = f"  ■ {model.upper()} — Fleet K={k}  |  {mode_title}  (Round {round_num})"
                cell_banner = ws.cell(row=curr_row, column=1, value=banner_text)
                cell_banner.font = FONT_CARD_HEADER
                cell_banner.fill = FILL_CARD_HEADER
                cell_banner.alignment = ALIGN_LEFT

                # Span banner across matrix columns
                total_cols_span = n_cls + 1
                for c_idx in range(2, total_cols_span + 1):
                    ws.cell(row=curr_row, column=c_idx).fill = FILL_CARD_HEADER
                curr_row += 1

                # 2. Metric KPI Badges row
                acc = final_m.get("accuracy", 0.0)
                mf1 = final_m.get("macro_f1", 0.0)
                uf1 = final_m.get("micro_f1", 0.0)
                mcc = final_m.get("mcc", 0.0)
                mfpr = final_m.get("macro_fpr", 0.0)
                badge_text = f"  Metrics: Accuracy = {acc:.2%}  |  Macro-F1 = {mf1:.4f}  |  Micro-F1 = {uf1:.4f}  |  MCC = {mcc:.4f}  |  Macro-FPR = {mfpr:.4f}"

                cell_badge = ws.cell(row=curr_row, column=1, value=badge_text)
                cell_badge.font = FONT_BADGE
                cell_badge.fill = FILL_BADGE
                cell_badge.alignment = ALIGN_LEFT
                for c_idx in range(2, total_cols_span + 1):
                    ws.cell(row=curr_row, column=c_idx).fill = FILL_BADGE
                curr_row += 1

                # 3. Confusion Matrix Table Header (Predicted Labels)
                matrix_start_row = curr_row
                ws.cell(row=curr_row, column=1, value="Actual \\ Predicted").font = FONT_SUBHEADER
                ws.cell(row=curr_row, column=1).fill = FILL_SUBHEADER
                ws.cell(row=curr_row, column=1).border = BORDER_HEADER
                ws.cell(row=curr_row, column=1).alignment = ALIGN_CENTER

                for j, c_name in enumerate(class_names, start=2):
                    cell = ws.cell(row=curr_row, column=j, value=c_name)
                    cell.font = FONT_SUBHEADER
                    cell.fill = FILL_SUBHEADER
                    cell.border = BORDER_HEADER
                    cell.alignment = ALIGN_CENTER

                curr_row += 1

                # 4. Confusion Matrix Rows
                for i, row_data in enumerate(cm):
                    c_lbl = class_names[i] if i < len(class_names) else f"C{i}"
                    cell_lbl = ws.cell(row=curr_row, column=1, value=c_lbl)
                    cell_lbl.font = FONT_SUBHEADER
                    cell_lbl.fill = FILL_SUBHEADER
                    cell_lbl.border = BORDER_HEADER
                    cell_lbl.alignment = ALIGN_LEFT

                    for j, val in enumerate(row_data, start=2):
                        int_val = int(val)
                        cell = ws.cell(row=curr_row, column=j, value=int_val)
                        cell.border = BORDER_THIN
                        cell.alignment = ALIGN_RIGHT
                        cell.number_format = "#,##0"

                        if i == (j - 2):
                            # True Positive (Diagonal)
                            cell.fill = FILL_TP
                            cell.font = FONT_TP
                        elif int_val > 0:
                            # Confusion / False Alarm / Miss (Off-diagonal > 0)
                            cell.fill = FILL_ERROR
                            cell.font = FONT_ERROR
                        else:
                            # Clean zero
                            cell.fill = FILL_WHITE
                            cell.font = FONT_ZERO

                    curr_row += 1

                # 5. Side-by-Side Per-Class Table for this Matrix
                side_start_col = n_cls + 3
                ws.cell(row=matrix_start_row, column=side_start_col, value="Class Name").font = FONT_HEADER
                ws.cell(row=matrix_start_row, column=side_start_col).fill = PatternFill(start_color="333F48", end_color="333F48", fill_type="solid")
                ws.cell(row=matrix_start_row, column=side_start_col).alignment = ALIGN_CENTER

                side_headers = ["Precision", "Recall", "F1-Score", "False Alarm (FPR)", "Support"]
                for sh_idx, sh_name in enumerate(side_headers, start=side_start_col + 1):
                    cell = ws.cell(row=matrix_start_row, column=sh_idx, value=sh_name)
                    cell.font = FONT_HEADER
                    cell.fill = PatternFill(start_color="333F48", end_color="333F48", fill_type="solid")
                    cell.alignment = ALIGN_CENTER

                side_row = matrix_start_row + 1
                for c_name in class_names:
                    c_m = per_class.get(c_name, {})
                    ws.cell(row=side_row, column=side_start_col, value=c_name).font = FONT_BOLD_DATA
                    ws.cell(row=side_row, column=side_start_col).border = BORDER_THIN
                    ws.cell(row=side_row, column=side_start_col).alignment = ALIGN_LEFT

                    vals = [
                        c_m.get("precision", 0.0),
                        c_m.get("recall", 0.0),
                        c_m.get("f1-score", 0.0),
                        c_m.get("FPR", 0.0),
                        c_m.get("support", 0),
                    ]
                    for v_idx, v in enumerate(vals, start=side_start_col + 1):
                        cell = ws.cell(row=side_row, column=v_idx, value=v)
                        cell.font = FONT_DATA
                        cell.border = BORDER_THIN
                        cell.alignment = ALIGN_RIGHT
                        if v_idx == side_start_col + 5:
                            cell.number_format = "#,##0"
                        else:
                            cell.number_format = "0.0000"

                    side_row += 1

                # Spacing between cards
                curr_row = max(curr_row, side_row) + 2

    autofit_columns(ws)


def build_method_sheet(ws, method_name: str, k_clients: int, method_data_by_mode: dict, dataset: str):
    """
    Builds a method-specific worksheet:
    Multi-round performance trajectory across all communication rounds (1 to R) for each alpha.
    """
    ws.title = f"{method_name}_K{k_clients}"[:31]
    ws.views.sheetView[0].showGridLines = True

    ds_label = "CIC-IoV2024" if dataset == "ciciov" else "Trust-IoV"

    # Title Block
    ws["A1"] = f"{method_name} — Detailed Multi-Round Trajectory ({ds_label}, K={k_clients})"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = "Tracks communication round convergence, test loss, class-balanced metrics, and validation progression"
    ws["A2"].font = FONT_SUBTITLE

    curr_row = 4
    alpha_modes = [
        ("dirichlet_alpha_0.5", "Dirichlet Non-IID (alpha = 0.5 — Moderate Skew)"),
        ("dirichlet_alpha_0.1", "Dirichlet Non-IID (alpha = 0.1 — Severe Skew)"),
        ("dirichlet_alpha_0.01", "Dirichlet Non-IID (alpha = 0.01 — Extreme Pathological Skew)"),
    ]

    for mode_key, mode_title in alpha_modes:
        if mode_key not in method_data_by_mode:
            continue

        mode_data = method_data_by_mode[mode_key]
        round_history = mode_data.get("round_history", [])

        # Section: Round-by-Round Evolution
        ws.cell(row=curr_row, column=1, value=f"• Multi-Round Trajectory: {mode_title}").font = FONT_SECTION
        curr_row += 1

        headers = [
            "Round", "Train Loss", "Test Loss", "Accuracy", "Macro Precision",
            "Macro Recall", "Macro F1-Score", "Micro F1-Score", "Weighted F1", "MCC", "Macro FPR", "Elapsed (s)"
        ]
        for col_idx, h in enumerate(headers, start=1):
            cell = ws.cell(row=curr_row, column=col_idx, value=h)
            cell.font = FONT_HEADER
            cell.fill = FILL_HEADER
            cell.border = BORDER_HEADER
            cell.alignment = ALIGN_CENTER

        curr_row += 1

        for r_entry in round_history:
            r_vals = [
                r_entry.get("round", 1),
                r_entry.get("train_loss", 0.0),
                r_entry.get("loss", 0.0),
                r_entry.get("accuracy", 0.0),
                r_entry.get("macro_precision", 0.0),
                r_entry.get("macro_recall", 0.0),
                r_entry.get("macro_f1", 0.0),
                r_entry.get("micro_f1", 0.0),
                r_entry.get("weighted_f1", 0.0),
                r_entry.get("mcc", 0.0),
                r_entry.get("macro_fpr", 0.0),
                r_entry.get("elapsed_s", 0.0),
            ]

            fill_row = FILL_ZEBRA if (r_entry.get("round", 1) % 2 == 0) else None
            for col_idx, val in enumerate(r_vals, start=1):
                cell = ws.cell(row=curr_row, column=col_idx, value=val)
                cell.font = FONT_DATA
                cell.border = BORDER_THIN
                if fill_row:
                    cell.fill = fill_row

                if col_idx == 1:
                    cell.alignment = ALIGN_CENTER
                elif col_idx in [2, 3]:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = "0.0000"
                elif col_idx == 4:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = "0.00%"
                elif col_idx in [5, 6, 7, 8, 9, 10, 11]:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = "0.0000"
                elif col_idx == 12:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = "0.00"

            curr_row += 1

        curr_row += 2  # Spacing between alpha blocks

    autofit_columns(ws)


# =============================================================================
# WORKBOOK GENERATION ORCHESTRATOR
# =============================================================================

def generate_excel_report(dataset: str, structured_results: dict, output_filepath: str):
    """Creates a publication-quality Excel workbook for the specified dataset."""
    wb = openpyxl.Workbook()

    # 1. Overall Master Summary Sheet
    ws_overall = wb.active
    build_overall_sheet(ws_overall, dataset=dataset, structured_results=structured_results)

    # 2. Dedicated Confusion Matrix Visual Dashboard Sheet
    ws_cm = wb.create_sheet()
    build_confusion_matrix_sheet(ws_cm, dataset=dataset, structured_results=structured_results)

    # 3. Method-Specific Sheets
    k_scales = sorted(structured_results.keys())
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU"]

    for k in k_scales:
        for model in model_order:
            if model in structured_results[k]:
                ws_method = wb.create_sheet()
                build_method_sheet(
                    ws=ws_method,
                    method_name=model,
                    k_clients=k,
                    method_data_by_mode=structured_results[k][model],
                    dataset=dataset
                )

    Path(output_filepath).parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_filepath)
    print(f"  [SUCCESS] Generated Excel Report -> {output_filepath}")
    print(f"            Included Worksheets: {wb.sheetnames}")


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Federated Learning Excel Report Generator")
    parser.add_argument(
        "--results_dir", type=str, default=None,
        help="Path to results directory containing fedavg_benchmark_results_*.json"
    )
    parser.add_argument(
        "--output_dir", type=str, default="/kaggle/working/excel_reports/",
        help="Target directory to write output Excel workbooks"
    )
    args = parser.parse_args()

    # Candidate search paths
    candidate_dirs = [
        Path("/kaggle/working/federated_results/"),
        Path("/kaggle/working/"),
        Path("reports/federated_results/"),
        Path("data/processed/"),
    ]
    if args.results_dir:
        candidate_dirs.insert(0, Path(args.results_dir))

    out_dir = Path(args.output_dir) if Path("/kaggle/working/").exists() else Path("reports/excel_reports/")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  AUTOMATED FEDERATED LEARNING EXCEL REPORT GENERATOR")
    print("=" * 80)
    print(f"  Searching candidate paths: {[str(p) for p in candidate_dirs]}")
    print(f"  Target Output Directory  : {out_dir}")
    print("=" * 80 + "\n")

    for ds in ["ciciov", "trustiov"]:
        ds_name = "CIC-IoV2024" if ds == "ciciov" else "Trust-IoV"
        print(f"\n>>> Processing Dataset: {ds_name} ...")
        res = discover_results(dataset=ds, base_dirs=candidate_dirs)

        if not res:
            print(f"  [Notice] No JSON result files found yet for {ds_name}.")
            print("  Please ensure 'fedavg.py' has completed execution.")
            continue

        total_entries = sum(len(modes) for k in res.values() for modes in k.values())
        print(f"  Found {total_entries} evaluated method configurations for {ds_name}.")

        excel_filename = out_dir / f"{ds_name}_Federated_Report.xlsx"
        generate_excel_report(dataset=ds, structured_results=res, output_filepath=str(excel_filename))

    print("\n" + "=" * 80)
    print("  ALL REQUESTED EXCEL BENCHMARK REPORTS GENERATED SUCCESSFULLY")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
