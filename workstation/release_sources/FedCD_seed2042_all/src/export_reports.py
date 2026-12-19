"""
Seed-scoped FedCD Excel Reporter
Accuracy, micro/macro/weighted precision, recall and F1, MCC, and loss.
For these single-label benchmarks, micro precision, recall and F1 equal
accuracy when the results include all classes.
"""
import argparse
import json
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


def discover_results(dataset: str, seed: int, results_dir: Path) -> dict:
    """Group FedCD result JSON from the selected seed directory."""
    structured = {}
    for jf in sorted((results_dir / dataset).rglob("fedcd_benchmark_results_*.json")):
        try:
            with open(jf, "r") as f:
                content = json.load(f)
            for mode, m_data in content.items():
                if m_data.get("dataset", "").lower() != dataset or m_data.get("method") != "FedCD":
                    continue
                if m_data.get("seed") != seed:
                    print(f"  [Warning] Skipping {jf}: {mode} has seed {m_data.get('seed')!r}, expected {seed}")
                    continue

                method = m_data["method"]
                k = m_data.get("num_clients", 10)
                model = m_data.get("model", "Unknown")
                if model == "DAGSNet" and m_data.get("classifier_extension", {}).get("configuration_id") != "dagsnet_compact_native16_v2":
                    model = "DAGSNet-previous"  # Preserve earlier results as a separate variant.
                
                if method not in structured: structured[method] = {}
                if k not in structured[method]: structured[method][k] = {}
                if model not in structured[method][k]: structured[method][k][model] = {}
                structured[method][k][model][mode] = m_data
        except Exception as e:
            print(f"  [Warning] Failed parsing {jf.name}: {e}")
    return structured


def autofit_columns(ws, max_len_cap=35):
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            if cell.value is not None:
                lines = str(cell.value).split("\n")
                for line in lines:
                    max_len = max(max_len, len(line))
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), max_len_cap)


# =============================================================================
# 1. OVERALL SHEET (Final Round Summary)
# =============================================================================
def build_overall_sheet(ws, dataset: str, structured: dict):
    ws.title = "Overall"
    ws.views.sheetView[0].showGridLines = True
    ds_title = "CIC-IoV2024 (In-Vehicle CAN Bus)" if dataset == "ciciov" else "Trust-IoV (Inter-Vehicle V2X)"
    ws["A1"] = f"FEDERATED LEARNING BENCHMARK REPORT \u2014 {ds_title.upper()}"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = "Executive Comparison Across Standardized Fleet Scales (K=10, K=100) and Dirichlet Skews (\u03b1 \u2208 {0.5, 0.1, 0.01})"
    ws["A2"].font = FONT_SUBTITLE

    headers = [
        "Method", "Model", "Fleet Scale", "Dirichlet Skew", "Round",
        "Accuracy", "Macro Precision", "Macro Recall", "Macro F1",
        "Weighted Prec", "Weighted Rec", "Weighted F1", "Loss",
        "Micro Precision", "Micro Recall", "Micro F1", "MCC"
    ]
    for col_idx, h in enumerate(headers, 1):
        c = ws.cell(row=4, column=col_idx, value=h)
        c.font, c.fill, c.border, c.alignment = FONT_HEADER, FILL_HEADER, BORDER_HEADER, ALIGN_CENTER

    row_idx = 5
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet", "DAGSNet-previous"]
    mode_order = ["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"]

    for method in sorted(structured.keys()):
        for k in sorted(structured[method].keys()):
            for model in model_order:
                if model not in structured[method][k]: continue
                for mode in mode_order:
                    if mode not in structured[method][k][model]: continue
                    m_data = structured[method][k][model][mode]
                    final_m = m_data.get("final_metrics", {})
                    
                    round_val = final_m.get("round")
                    if not round_val or round_val == "Final":
                        round_val = m_data.get("round_history", [{}])[-1].get("round", 10 if dataset == "ciciov" else 30)
                    
                    row_vals = [
                        method,
                        model,
                        f"K = {k}",
                        mode.replace("dirichlet_alpha_", "\u03b1 = "),
                        round_val,
                        final_m.get("accuracy", 0.0),
                        final_m.get("macro_precision", 0.0),
                        final_m.get("macro_recall", 0.0),
                        final_m.get("macro_f1", 0.0),
                        final_m.get("weighted_precision", 0.0),
                        final_m.get("weighted_recall", 0.0),
                        final_m.get("weighted_f1", 0.0),
                        final_m.get("loss", 0.0),
                        final_m.get("micro_precision", final_m.get("accuracy")),
                        final_m.get("micro_recall", final_m.get("accuracy")),
                        final_m.get("micro_f1", final_m.get("accuracy")),
                        final_m.get("mcc")
                    ]
                    fill = FILL_ZEBRA if (row_idx % 2 == 0) else None
                    for col_idx, val in enumerate(row_vals, 1):
                        c = ws.cell(row=row_idx, column=col_idx, value=val)
                        c.font, c.border = FONT_DATA, BORDER_THIN
                        if fill: c.fill = fill
                        if col_idx in [1, 2, 3]: c.alignment = ALIGN_LEFT
                        elif col_idx in [4, 5]: c.alignment = ALIGN_CENTER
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
    ds_title = "CIC-IoV2024 (CAN Bus)" if dataset == "ciciov" else "Trust-IoV (V2X Trust)"
    ws["A1"] = f"{method.upper()} \u2014 ROUND-BY-ROUND METRIC TRAJECTORY ({ds_title})"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = "Accuracy, Micro/Macro/Weighted Precision, Recall and F1, MCC, Loss and Duration by Round"
    ws["A2"].font = FONT_SUBTITLE

    headers = [
        "Model", "Fleet Scale", "Dirichlet Skew", "Round", "Train Loss", "Test Loss",
        "Accuracy", "Macro Precision", "Macro Recall", "Macro F1",
        "Weighted Prec", "Weighted Rec", "Weighted F1", "Duration (s)",
        "Micro Precision", "Micro Recall", "Micro F1", "MCC"
    ]
    for col_idx, h in enumerate(headers, 1):
        c = ws.cell(row=4, column=col_idx, value=h)
        c.font, c.fill, c.border, c.alignment = FONT_HEADER, FILL_HEADER, BORDER_HEADER, ALIGN_CENTER

    row_idx = 5
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet", "DAGSNet-previous"]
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
                        mode.replace("dirichlet_alpha_", "\u03b1 = "),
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
                        r_entry.get("micro_precision", r_entry.get("accuracy")),
                        r_entry.get("micro_recall", r_entry.get("accuracy")),
                        r_entry.get("micro_f1", r_entry.get("accuracy")),
                        r_entry.get("mcc")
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
    ds_title = "CIC-IoV2024" if dataset == "ciciov" else "Trust-IoV"
    ws["A1"] = f"{ds_title.upper()} \u2014 EVALUATION CONFUSION MATRICES & PER-CLASS BREAKDOWN"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = "Normalized and Raw Multi-Class Prediction Alignments"
    ws["A2"].font = FONT_SUBTITLE

    curr_row = 3
    model_order = ["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet", "DAGSNet-previous"]
    mode_order = ["dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "dirichlet_alpha_0.01"]

    for method in sorted(structured.keys()):
        for k in sorted(structured[method].keys()):
            for model in model_order:
                if model not in structured[method][k]: continue
                for mode in mode_order:
                    if mode not in structured[method][k][model]: continue
                    m_data = structured[method][k][model][mode]
                    final_m = m_data.get("final_metrics", {})
                    cm = final_m.get("confusion_matrix")
                    per_class = final_m.get("per_class", {})
                    classes = list(per_class.keys())
                    if not cm or not classes: continue

                    alpha_str = mode.replace("dirichlet_alpha_", "\u03b1 = ")
                    ws.cell(row=curr_row, column=1, value=f"[{method}] {model} | K={k} | {alpha_str}").font = FONT_SECTION
                    curr_row += 1

                    # Confusion Matrix Header
                    ws.cell(row=curr_row, column=1, value="Pred ->").font = FONT_BOLD_DATA
                    for idx, c_name in enumerate(classes, 2):
                        c = ws.cell(row=curr_row, column=idx, value=c_name)
                        c.font, c.fill, c.alignment = FONT_HEADER, FILL_HEADER, ALIGN_CENTER
                    curr_row += 1

                    # Confusion Matrix Rows
                    for r_idx, true_name in enumerate(classes):
                        c_true = ws.cell(row=curr_row, column=1, value=true_name)
                        c_true.font, c_true.fill, c_true.alignment = FONT_BOLD_DATA, FILL_SUBHEADER, ALIGN_LEFT
                        for c_idx in range(len(classes)):
                            val = cm[r_idx][c_idx] if r_idx < len(cm) and c_idx < len(cm[r_idx]) else 0
                            c = ws.cell(row=curr_row, column=c_idx + 2, value=val)
                            c.font, c.border, c.alignment = FONT_DATA, BORDER_THIN, ALIGN_RIGHT
                            c.number_format = "#,##0"
                        curr_row += 1

                    curr_row += 1
                    # Per-Class Metrics Header
                    pc_headers = ["Class", "Precision", "Recall", "F1-Score", "FPR", "FNR", "Support"]
                    for col_idx, h in enumerate(pc_headers, 1):
                        c = ws.cell(row=curr_row, column=col_idx, value=h)
                        c.font, c.fill, c.alignment = FONT_HEADER, FILL_HEADER, ALIGN_CENTER
                    curr_row += 1

                    for c_name in classes:
                        info = per_class[c_name]
                        r_vals = [
                            c_name, info.get("precision", 0.0), info.get("recall", 0.0),
                            info.get("f1-score", 0.0), info.get("FPR", 0.0), info.get("FNR", 0.0),
                            info.get("support", 0)
                        ]
                        for col_idx, val in enumerate(r_vals, 1):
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
def export_reports(seed: int):
    results_root = (
        Path("/kaggle/working/federated_results")
        if Path("/kaggle/input").exists()
        else Path("reports/federated_results")
    )
    results_dir = results_root / f"seed_{seed}"
    for ds in ["ciciov", "trustiov"]:
        results = discover_results(ds, seed, results_dir)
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
        for sheet in wb.worksheets:
            sheet["A2"] = f'{sheet["A2"].value} | Seed {seed}'
        out_path = results_dir / f"{ds_title}_Federated_Report.xlsx"
        wb.save(out_path)
        print(f"  [SUCCESS] Generated Excel Report: {out_path}")
        print(f"            Worksheets: {wb.sheetnames}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export seeded FedCD benchmark reports")
    parser.add_argument("--seed", type=int, required=True)
    export_reports(parser.parse_args().seed)
