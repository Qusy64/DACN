import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

def create_benchmark_excel(output_filename="Centralized_Baseline_Benchmark_Results.xlsx"):
    wb = openpyxl.Workbook()
    
    # Styles
    title_font = Font(name="Calibri", size=14, bold=True, color="1F497D")
    section_font = Font(name="Calibri", size=11, bold=True, color="1F497D")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
    sub_header_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    data_font = Font(name="Calibri", size=10)
    bold_data_font = Font(name="Calibri", size=10, bold=True)
    
    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9")
    )
    center_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")
    right_align = Alignment(horizontal="right", vertical="center")

    # =========================================================================
    # SHEET 1: CIC-IoV2024
    # =========================================================================
    ws1 = wb.active
    ws1.title = "CIC-IoV2024"
    ws1.views.sheetView[0].showGridLines = True

    # Title
    ws1["A1"] = "CIC-IoV2024 Centralized Baseline Benchmark (Window Size = 1, Bufferless)"
    ws1["A1"].font = title_font
    ws1["A2"] = "Evaluation on 281,647 Test Samples (80/20 Chronological Split)"
    ws1["A2"].font = Font(name="Calibri", size=10, italic=True, color="595959")

    # Table 1: Overall Summary
    ws1["A4"] = "1. Overall Performance Summary (scikit-learn Standard Metrics)"
    ws1["A4"].font = section_font

    headers_cic = [
        "Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score",
        "Micro Precision", "Micro Recall", "Micro F1-Score", "MCC", "Macro FPR",
        "Parameters", "Mean Latency (µs)", "CAN Real-Time Deadline (≤ 1.0 ms)"
    ]

    for col_idx, h in enumerate(headers_cic, start=1):
        cell = ws1.cell(row=5, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    rows_cic = [
        ["StandardMLP",   0.9468, 0.8269, 0.6818, 0.6911, 0.9468, 0.9468, 0.9468, 0.7601, 0.0481, 44742,  470.38, "PASSED"],
        ["Standard1DCNN", 0.9468, 0.8269, 0.6818, 0.6911, 0.9468, 0.9468, 0.9468, 0.7601, 0.0481, 76486,  638.99, "PASSED"],
        ["StandardGRU",   0.9468, 0.8269, 0.6818, 0.6911, 0.9468, 0.9468, 0.9468, 0.7601, 0.0481, 160710, 407.18, "PASSED"],
    ]

    for row_idx, r in enumerate(rows_cic, start=6):
        for col_idx, val in enumerate(r, start=1):
            cell = ws1.cell(row=row_idx, column=col_idx, value=val)
            cell.font = data_font
            cell.border = thin_border
            if col_idx == 1:
                cell.alignment = left_align
            elif col_idx in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
                cell.alignment = right_align
                cell.number_format = "0.0000" if col_idx != 2 else "0.00%"
            elif col_idx in [11, 12]:
                cell.alignment = right_align
                cell.number_format = "#,##0" if col_idx == 11 else "0.00"
            else:
                cell.alignment = center_align

    # Table 2: Per-Class Breakdown
    ws1["A10"] = "2. Per-Class Classification Report (Consistent across MLP, 1D-CNN, GRU)"
    ws1["A10"].font = section_font

    headers_perclass = ["Attack Class", "Test Support (Samples)", "Precision", "Recall", "F1-Score"]
    for col_idx, h in enumerate(headers_perclass, start=1):
        cell = ws1.cell(row=11, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    rows_perclass_cic = [
        ["BENIGN",         244748, 0.9608, 1.0000, 0.9800],
        ["DoS",             14933, 1.0000, 0.9999, 1.0000],
        ["GAS",              1999, 1.0000, 1.0000, 1.0000],
        ["RPM",             10980, 1.0000, 0.0906, 0.1662],
        ["SPEED",            4991, 0.0004, 0.0004, 0.0004],
        ["STEERING_WHEEL",   3996, 1.0000, 0.9997, 0.9999],
    ]

    for row_idx, r in enumerate(rows_perclass_cic, start=12):
        for col_idx, val in enumerate(r, start=1):
            cell = ws1.cell(row=row_idx, column=col_idx, value=val)
            cell.font = data_font
            cell.border = thin_border
            if col_idx == 1:
                cell.alignment = left_align
            elif col_idx == 2:
                cell.alignment = right_align
                cell.number_format = "#,##0"
            else:
                cell.alignment = right_align
                cell.number_format = "0.0000"

    # Table 3: Confusion Matrix
    ws1["A19"] = "3. Confusion Matrix (Row: True Class, Column: Predicted Class)"
    ws1["A19"].font = section_font

    cm_classes_cic = ["BENIGN", "DoS", "GAS", "RPM", "SPEED", "STEERING_WHEEL"]
    ws1.cell(row=20, column=1, value="True \\ Pred").font = Font(name="Calibri", size=9, bold=True)
    ws1.cell(row=20, column=1).fill = sub_header_fill
    ws1.cell(row=20, column=1).alignment = center_align
    ws1.cell(row=20, column=1).border = thin_border

    for col_idx, c_name in enumerate(cm_classes_cic, start=2):
        cell = ws1.cell(row=20, column=col_idx, value=c_name)
        cell.font = Font(name="Calibri", size=9, bold=True)
        cell.fill = sub_header_fill
        cell.alignment = center_align
        cell.border = thin_border

    cm_matrix_cic = [
        [244748, 0, 0, 0, 0, 0],
        [2, 14931, 0, 0, 0, 0],
        [0, 0, 1999, 0, 0, 0],
        [9985, 0, 0, 995, 0, 0],
        [4989, 0, 0, 0, 2, 0],
        [1, 0, 0, 0, 0, 3995],
    ]

    for row_idx, (c_name, r_vals) in enumerate(zip(cm_classes_cic, cm_matrix_cic), start=21):
        lbl_cell = ws1.cell(row=row_idx, column=1, value=c_name)
        lbl_cell.font = Font(name="Calibri", size=9, bold=True)
        lbl_cell.fill = sub_header_fill
        lbl_cell.alignment = left_align
        lbl_cell.border = thin_border
        for col_idx, val in enumerate(r_vals, start=2):
            cell = ws1.cell(row=row_idx, column=col_idx, value=val)
            cell.font = data_font
            cell.border = thin_border
            cell.alignment = right_align
            cell.number_format = "#,##0"
            if row_idx - 21 == col_idx - 2:  # Diagonal (TP)
                cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

    # Auto-adjust column widths for Sheet 1
    for col in ws1.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws1.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # =========================================================================
    # SHEET 2: Trust-IoV
    # =========================================================================
    ws2 = wb.create_sheet(title="Trust-IoV")
    ws2.views.sheetView[0].showGridLines = True

    # Title
    ws2["A1"] = "Trust-IoV Centralized Baseline Benchmark (Window Size = 1, Bufferless)"
    ws2["A1"].font = title_font
    ws2["A2"] = "Evaluation on 39,266 Test Samples (80/20 Chronological Split)"
    ws2["A2"].font = Font(name="Calibri", size=10, italic=True, color="595959")

    # Table 1: Overall Summary
    ws2["A4"] = "1. Overall Performance Summary (scikit-learn Standard Metrics)"
    ws2["A4"].font = section_font

    headers_trust = [
        "Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score",
        "Micro Precision", "Micro Recall", "Micro F1-Score", "MCC", "Macro FPR",
        "Parameters", "Mean Latency (µs)", "CAN Real-Time Deadline (≤ 1.0 ms)"
    ]

    for col_idx, h in enumerate(headers_trust, start=1):
        cell = ws2.cell(row=5, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    rows_trust = [
        ["StandardMLP",   0.9899, 0.9417, 0.9412, 0.9399, 0.9899, 0.9899, 0.9899, 0.9450, 0.0026, 44356,  553.52, "EXCEEDED"],
        ["Standard1DCNN", 0.9968, 0.9809, 0.9805, 0.9807, 0.9968, 0.9968, 0.9968, 0.9823, 0.0008, 76164,  659.59, "PASSED"],
        ["StandardGRU",   0.9889, 0.9215, 0.9347, 0.9264, 0.9889, 0.9889, 0.9889, 0.9394, 0.0029, 160196, 414.55, "PASSED"],
    ]

    for row_idx, r in enumerate(rows_trust, start=6):
        for col_idx, val in enumerate(r, start=1):
            cell = ws2.cell(row=row_idx, column=col_idx, value=val)
            cell.font = data_font
            cell.border = thin_border
            if col_idx == 1:
                cell.alignment = left_align
            elif col_idx in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
                cell.alignment = right_align
                cell.number_format = "0.0000" if col_idx != 2 else "0.00%"
            elif col_idx in [11, 12]:
                cell.alignment = right_align
                cell.number_format = "#,##0" if col_idx == 11 else "0.00"
            else:
                cell.alignment = center_align

    # Table 2: Per-Class F1 Breakdown Comparison
    ws2["A10"] = "2. Per-Class F1-Score Breakdown Across Architectures"
    ws2["A10"].font = section_font

    headers_trust_classes = ["Attack Class", "Test Support", "StandardMLP F1", "Standard1DCNN F1", "StandardGRU F1"]
    for col_idx, h in enumerate(headers_trust_classes, start=1):
        cell = ws2.cell(row=11, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align

    rows_trust_perclass = [
        ["BENIGN",                35413, 1.0000, 1.0000, 1.0000],
        ["ON_OFF",                 1567, 0.8812, 0.9592, 0.8670],
        ["ON_OFF_SELF_PROMOTING",  1726, 0.8783, 0.9635, 0.8815],
        ["OPPORTUNISTIC",           560, 1.0000, 1.0000, 0.9573],
        ["Macro Average",         39266, 0.9399, 0.9807, 0.9264],
    ]

    for row_idx, r in enumerate(rows_trust_perclass, start=12):
        for col_idx, val in enumerate(r, start=1):
            cell = ws2.cell(row=row_idx, column=col_idx, value=val)
            cell.font = bold_data_font if row_idx == 16 else data_font
            cell.border = thin_border
            if col_idx == 1:
                cell.alignment = left_align
            elif col_idx == 2:
                cell.alignment = right_align
                cell.number_format = "#,##0"
            else:
                cell.alignment = right_align
                cell.number_format = "0.0000"

    # Table 3: Confusion Matrix (Standard1DCNN - Best Model)
    ws2["A18"] = "3. Confusion Matrix - Standard1DCNN (Best Performing Model)"
    ws2["A18"].font = section_font

    cm_classes_trust = ["BENIGN", "ON_OFF", "SELF_PROMO", "OPPORTUNISTIC"]
    ws2.cell(row=19, column=1, value="True \\ Pred").font = Font(name="Calibri", size=9, bold=True)
    ws2.cell(row=19, column=1).fill = sub_header_fill
    ws2.cell(row=19, column=1).alignment = center_align
    ws2.cell(row=19, column=1).border = thin_border

    for col_idx, c_name in enumerate(cm_classes_trust, start=2):
        cell = ws2.cell(row=19, column=col_idx, value=c_name)
        cell.font = Font(name="Calibri", size=9, bold=True)
        cell.fill = sub_header_fill
        cell.alignment = center_align
        cell.border = thin_border

    cm_matrix_trust_cnn = [
        [35413, 0, 0, 0],
        [0, 1491, 76, 0],
        [0, 51, 1675, 0],
        [0, 0, 0, 560],
    ]

    for row_idx, (c_name, r_vals) in enumerate(zip(cm_classes_trust, cm_matrix_trust_cnn), start=20):
        lbl_cell = ws2.cell(row=row_idx, column=1, value=c_name)
        lbl_cell.font = Font(name="Calibri", size=9, bold=True)
        lbl_cell.fill = sub_header_fill
        lbl_cell.alignment = left_align
        lbl_cell.border = thin_border
        for col_idx, val in enumerate(r_vals, start=2):
            cell = ws2.cell(row=row_idx, column=col_idx, value=val)
            cell.font = data_font
            cell.border = thin_border
            cell.alignment = right_align
            cell.number_format = "#,##0"
            if row_idx - 20 == col_idx - 2:  # Diagonal (TP)
                cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

    # Auto-adjust column widths for Sheet 2
    for col in ws2.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws2.column_dimensions[col_letter].width = max(max_len + 3, 14)

    wb.save(output_filename)
    print(f"\n[Success] Created Excel workbook: {output_filename}")

if __name__ == "__main__":
    create_benchmark_excel()
