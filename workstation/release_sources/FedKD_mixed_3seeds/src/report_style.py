"""Unchanged styles from the workstation Excel exporter."""
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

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
