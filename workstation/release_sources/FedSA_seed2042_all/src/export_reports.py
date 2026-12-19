"""
Automated Multi-Method Federated Learning Excel Reporter (FedAvg, FedProto, FedSA)
Evaluation Metrics (plus micro precision, recall, F1 and MCC):
  1. Accuracy
  2. Macro Precision
  3. Macro Recall
  4. Macro F1-Score
  5. Weighted Precision
  6. Weighted Recall
  7. Weighted F1-Score
"""
import glob
import json
import os
from pathlib import Path
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# Typography & Palette
FONT_TITLE = Font(name="Segoe UI", size=13, bold=True, color="1F497D")
FONT_SUBTITLE = Font(name="Segoe UI", size=9, italic=True, color="595959")
FONT_SECTION = Font(name="Segoe UI", size=11, bold=True, color="1F497D")
FONT_HEADER = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
FONT_SUBHEADER = Font(name="Segoe UI", size=10, bold=True, color="1F497D")
FONT_DATA = Font(name="Segoe UI", size=10)
FONT_BOLD_DATA = Font(name="Segoe UI", size=10, bold=True)

FILL_HEADER = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
FILL_SUBHEADER = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
FILL_ZEBRA = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")
FILL_HIGHLIGHT = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

BORDER_THIN = Border(
    left=Side(style="thin", color="D9D9D9"), right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"), bottom=Side(style="thin", color="D9D9D9")
)
BORDER_HEADER = Border(
    left=Side(style="thin", color="1F497D"), right=Side(style="thin", color="1F497D"),
    top=Side(style="medium", color="1F497D"), bottom=Side(style="medium", color="1F497D")
)

ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")


def discover_results(dataset: str) -> dict:
    """Discovers all benchmark JSONs and groups by method: structured[method][k][model][mode] = data"""
    structured = {}
    base_dirs = [
        Path(f"/kaggle/working/federated_results/{dataset}/"),
        Path("/kaggle/working/federated_results/"),
        Path("/kaggle/input/"),
        Path(f"reports/federated_results/{dataset}/"),
        Path("reports/federated_results/"),
    ]
    json_files = []
    for b in base_dirs:
        if b.exists():
            json_files.extend(list(b.glob("**/*_benchmark_results_*.json")))

    for jf in sorted(set(json_files)):
        try:
            with open(jf, "r") as f:
                content = json.load(f)
            for mode, m_data in content.items():
                if m_data.get("dataset", "").lower() != dataset.lower():
                    continue
                inferred_method = "FedSA" if "fedsa" in jf.name else ("FedProto" if "fedproto" in jf.name else "FedAvg")
                method = m_data.get("method", inferred_method)
                k = m_data.get("num_clients", 10)
                model = m_data.get("model", "Unknown")
                
                if method not in structured: structured[method] = {}
                if k not in structured[method]: structured[method][k] = {}
                if model not in structured[method][k]: structured[method][k][model] = {}
                structured[method][k][model][mode] = m_data
        except Exception as e:
            print(f"  [Warning] Failed to parse {jf}: {e}")
    return structured


def autofit_columns(ws, min_width=12, padding=3):
    """Automatically adjusts column widths, ignoring the title row so Column A stays compact."""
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


# =============================================================================
# 1. OVERALL SHEET (Final Round Summary)
# =============================================================================
def build_overall_sheet(ws, dataset: str, structured: dict):
    ws.title = "Overall"
    ws.views.sheetView[0].showGridLines = True
    ds_name = "CIC-IoV2024 (CAN Bus)" if dataset == "ciciov" else "Trust-IoV (V2X Trust)"

    ws["A1"] = f"{ds_name} - Federated Learning Benchmark (Final Round Summary)"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = "Accuracy, Micro/Macro/Weighted Precision, Recall and F1, and MCC"
    ws["A2"].font = FONT_SUBTITLE

    headers = [
        "Method", "Model", "Fleet (K)", "Dirichlet alpha", "Final Round",
        "Accuracy", "Macro Precision", "Macro Recall", "Macro-F1",
        "Weighted Precision", "Weighted Recall", "Weighted-F1", "Test Loss",
        "Micro Precision", "Micro Recall", "Micro F1", "MCC"
    ]
    for col_idx, h in enumerate(headers, 1):
        c = ws.cell(row=4, column=col_idx, value=h)
        c.font, c.fill, c.border, c.alignment = FONT_HEADER, FILL_HEADER, BORDER_HEADER, ALIGN_CENTER

    row_idx = 5
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"]
    mode_order = ["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"]

    for method in sorted(structured.keys()):
        for k in sorted(structured[method].keys()):
            for model in model_order:
                if model not in structured[method][k]: continue
                for mode in mode_order:
                    if mode not in structured[method][k][model]: continue
                    m_data = structured[method][k][model][mode]
                    final_m = m_data.get("final_metrics", {})
                    
                    row_vals = [
                        method,
                        model,
                        f"K = {k}",
                        mode.replace("dirichlet_alpha_", "alpha = "),
                        final_m.get("round", "Final"),
                        final_m.get("accuracy", 0.0),
                        final_m.get("macro_precision", 0.0),
                        final_m.get("macro_recall", 0.0),
                        final_m.get("macro_f1", 0.0),
                        final_m.get("weighted_precision", 0.0),
                        final_m.get("weighted_recall", 0.0),
                        final_m.get("weighted_f1", 0.0),
                        final_m.get("loss", 0.0),
                        final_m.get("micro_precision", final_m.get("accuracy", 0.0)),
                        final_m.get("micro_recall", final_m.get("accuracy", 0.0)),
                        final_m.get("micro_f1", final_m.get("accuracy", 0.0)),
                        final_m.get("mcc", 0.0)
                    ]
                    fill = FILL_ZEBRA if (row_idx % 2 == 0) else None
                    for col_idx, val in enumerate(row_vals, 1):
                        c = ws.cell(row=row_idx, column=col_idx, value=val)
                        c.font, c.border = FONT_DATA, BORDER_THIN
                        if fill: c.fill = fill
                        if col_idx in [1, 2, 3, 4]: c.alignment = ALIGN_LEFT
                        elif col_idx == 5: c.alignment = ALIGN_CENTER
                        elif col_idx == 6: c.alignment, c.number_format = ALIGN_RIGHT, "0.00%"
                        else: c.alignment, c.number_format = ALIGN_RIGHT, "0.0000"
                    row_idx += 1
    autofit_columns(ws)


# =============================================================================
# 2. METHOD SHEETS (Round-by-Round Trajectory)
# =============================================================================
def build_method_sheet(ws, method: str, method_dict: dict, dataset: str):
    ws.title = method[:31]
    ws.views.sheetView[0].showGridLines = True
    ds_name = "CIC-IoV2024" if dataset == "ciciov" else "Trust-IoV"

    ws["A1"] = f"{method} - Round-by-Round Trajectory ({ds_name})"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = "Tracks convergence over communication rounds across all models, fleet scales, and Dirichlet skews"
    ws["A2"].font = FONT_SUBTITLE

    headers = [
        "Model", "Fleet (K)", "Dirichlet alpha", "Round", "Train Loss", "Test Loss",
        "Accuracy", "Macro Precision", "Macro Recall", "Macro-F1",
        "Weighted Precision", "Weighted Recall", "Weighted-F1", "Time (s)",
        "Micro Precision", "Micro Recall", "Micro F1", "MCC"
    ]
    for col_idx, h in enumerate(headers, 1):
        c = ws.cell(row=4, column=col_idx, value=h)
        c.font, c.fill, c.border, c.alignment = FONT_HEADER, FILL_HEADER, BORDER_HEADER, ALIGN_CENTER

    row_idx = 5
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"]
    mode_order = ["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"]

    for k in sorted(method_dict.keys()):
        for model in model_order:
            if model not in method_dict[k]: continue
            for mode in mode_order:
                if mode not in method_dict[k][model]: continue
                m_data = method_dict[k][model][mode]
                history = m_data.get("round_history", [])

                for r_entry in history:
                    r_vals = [
                        model,
                        f"K = {k}",
                        mode.replace("dirichlet_alpha_", "alpha = "),
                        r_entry.get("round", 1),
                        r_entry.get("train_loss", 0.0),
                        r_entry.get("loss", 0.0),
                        r_entry.get("accuracy", 0.0),
                        r_entry.get("macro_precision", 0.0),
                        r_entry.get("macro_recall", 0.0),
                        r_entry.get("macro_f1", 0.0),
                        r_entry.get("weighted_precision", 0.0),
                        r_entry.get("weighted_recall", 0.0),
                        r_entry.get("weighted_f1", 0.0),
                        r_entry.get("elapsed_s", 0.0),
                        r_entry.get("micro_precision", r_entry.get("accuracy", 0.0)),
                        r_entry.get("micro_recall", r_entry.get("accuracy", 0.0)),
                        r_entry.get("micro_f1", r_entry.get("accuracy", 0.0)),
                        r_entry.get("mcc", 0.0)
                    ]
                    fill = FILL_ZEBRA if (r_entry.get("round", 1) % 2 == 0) else None
                    for col_idx, val in enumerate(r_vals, 1):
                        c = ws.cell(row=row_idx, column=col_idx, value=val)
                        c.font, c.border = FONT_DATA, BORDER_THIN
                        if fill: c.fill = fill
                        if col_idx in [1, 2, 3]: c.alignment = ALIGN_LEFT
                        elif col_idx == 4: c.alignment = ALIGN_CENTER
                        elif col_idx in [5, 6]: c.alignment, c.number_format = ALIGN_RIGHT, "0.0000"
                        elif col_idx == 7: c.alignment, c.number_format = ALIGN_RIGHT, "0.00%"
                        elif col_idx in [8, 9, 10, 11, 12, 13]: c.alignment, c.number_format = ALIGN_RIGHT, "0.0000"
                        elif col_idx == 14: c.alignment, c.number_format = ALIGN_RIGHT, "0.00"
                        else: c.alignment, c.number_format = ALIGN_RIGHT, "0.0000"
                    row_idx += 1
    autofit_columns(ws)


# =============================================================================
# 3. CONFUSION MATRIX SHEET (Final Round Diagnostics)
# =============================================================================
def build_confusion_matrix_sheet(ws, dataset: str, structured: dict):
    ws.title = "Confusion Matrix"
    ws.views.sheetView[0].showGridLines = True
    ds_name = "CIC-IoV2024" if dataset == "ciciov" else "Trust-IoV"

    ws["A1"] = f"{ds_name} - Final Round Confusion Matrices & Per-Class Diagnostics"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = "Consolidated final round performance across all methods, models, and Dirichlet skews"
    ws["A2"].font = FONT_SUBTITLE

    curr_row = 4
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"]
    mode_order = ["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"]

    for method in sorted(structured.keys()):
        for k in sorted(structured[method].keys()):
            for model in model_order:
                if model not in structured[method][k]: continue
                for mode in mode_order:
                    if mode not in structured[method][k][model]: continue
                    m_data = structured[method][k][model][mode]
                    final_m = m_data.get("final_metrics", {})
                    cm = final_m.get("confusion_matrix", [])
                    per_class = final_m.get("per_class", {})
                    c_names = list(per_class.keys()) if per_class else [f"Class_{i}" for i in range(len(cm))]
                    
                    alpha_lbl = mode.replace("dirichlet_alpha_", "alpha = ")
                    title = f"* {method} | {model} | K={k} | {alpha_lbl} (Final Round {final_m.get('round', 'Final')})"
                    ws.cell(row=curr_row, column=1, value=title).font = FONT_SECTION
                    curr_row += 1

                    if cm and len(cm) > 0:
                        ws.cell(row=curr_row, column=1, value="Actual vs Predicted").font = FONT_SUBHEADER
                        ws.cell(row=curr_row, column=1).fill = FILL_SUBHEADER
                        for col_idx, name in enumerate(c_names, 2):
                            c = ws.cell(row=curr_row, column=col_idx, value=name)
                            c.font, c.fill, c.border, c.alignment = FONT_SUBHEADER, FILL_SUBHEADER, BORDER_HEADER, ALIGN_CENTER
                        curr_row += 1

                        for row_i, r_data in enumerate(cm):
                            lbl = c_names[row_i] if row_i < len(c_names) else f"Class_{row_i}"
                            c_lbl = ws.cell(row=curr_row, column=1, value=lbl)
                            c_lbl.font, c_lbl.fill, c_lbl.border = FONT_SUBHEADER, FILL_SUBHEADER, BORDER_HEADER
                            for col_j, val in enumerate(r_data, 2):
                                c = ws.cell(row=curr_row, column=col_j, value=float(val))
                                c.font = FONT_BOLD_DATA if (row_i == col_j - 2) else FONT_DATA
                                c.border, c.alignment, c.number_format = BORDER_THIN, ALIGN_RIGHT, "#,##0.####"
                                if row_i == col_j - 2: c.fill = FILL_HIGHLIGHT
                            curr_row += 1

                    if per_class:
                        curr_row += 1
                        pc_headers = ["Class", "Precision", "Recall", "F1-Score", "False Positive Rate (FPR)", "False Negative Rate (FNR)", "Support"]
                        for col_idx, h in enumerate(pc_headers, 1):
                            c = ws.cell(row=curr_row, column=col_idx, value=h)
                            c.font, c.fill, c.border, c.alignment = FONT_HEADER, PatternFill(start_color="333f48", end_color="333f48", fill_type="solid"), BORDER_HEADER, ALIGN_CENTER
                        curr_row += 1

                        for class_index, (c_name, c_metrics) in enumerate(per_class.items()):
                            # Shared test-set support is an integer despite float fleet averages.
                            support_value = (int(round(sum(cm[class_index])))
                                             if method == "FedSA" and cm and class_index < len(cm)
                                             else c_metrics.get("support", 0))
                            f1_val = c_metrics.get("f1_score", c_metrics.get("f1-score", 0.0))
                            fpr_val = c_metrics.get("fpr", c_metrics.get("FPR", 0.0))
                            fnr_val = c_metrics.get("fnr", c_metrics.get("FNR", 0.0))
                            pc_vals = [
                                c_name, c_metrics.get("precision", 0.0), c_metrics.get("recall", 0.0),
                                f1_val, fpr_val, fnr_val, support_value
                            ]
                            for col_idx, val in enumerate(pc_vals, 1):
                                c = ws.cell(row=curr_row, column=col_idx, value=val)
                                c.font, c.border = FONT_DATA, BORDER_THIN
                                if col_idx == 1: c.alignment = ALIGN_LEFT
                                elif col_idx in [2, 3, 4, 5, 6]: c.alignment, c.number_format = ALIGN_RIGHT, "0.0000"
                                elif col_idx == 7: c.alignment, c.number_format = ALIGN_RIGHT, "#,##0"
                            curr_row += 1
                    curr_row += 2
    autofit_columns(ws)


# =============================================================================
# MAIN EXPORT DISPATCHER
# =============================================================================
def export_reports():
    for ds in ["ciciov", "trustiov"]:
        results = discover_results(ds)
        if not results:
            print(f"  [Notice] No results found yet for {ds.upper()}")
            continue

        wb = openpyxl.Workbook()
        ws_overall = wb.active
        build_overall_sheet(ws_overall, ds, results)
        
        for method in sorted(results.keys()):
            ws_m = wb.create_sheet()
            build_method_sheet(ws_m, method, results[method], ds)
        
        ws_cm = wb.create_sheet()
        build_confusion_matrix_sheet(ws_cm, ds, results)

        ds_title = "CIC-IoV2024" if ds == "ciciov" else "Trust-IoV"
        out_path = f"/kaggle/working/{ds_title}_Federated_Report.xlsx"
        wb.save(out_path)
        print(f"  [SUCCESS] Generated Excel Report: {out_path}")
        print(f"            Worksheets: {wb.sheetnames}")


if __name__ == "__main__":
    export_reports()
