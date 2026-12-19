"""Three-sheet benchmark workbooks for a completed or partially completed suite."""
from pathlib import Path
from statistics import mean, stdev

from openpyxl import Workbook
from openpyxl.utils import get_column_letter

from .hcfediov_v4 import METRICS
from .report_style import (ALIGN_CENTER, ALIGN_RIGHT, BORDER_HEADER, BORDER_THIN, FILL_HEADER,
                           FILL_HIGHLIGHT, FILL_SUBHEADER, FILL_ZEBRA, FONT_BOLD_DATA, FONT_DATA,
                           FONT_HEADER, FONT_SECTION, FONT_SUBHEADER, FONT_SUBTITLE, FONT_TITLE)

DATASETS = {'ciciov': 'CIC-IoV2024', 'trustiov': 'Trust-IoV'}
METRIC_LABELS = ('Accuracy', 'Macro Precision', 'Macro Recall', 'Macro-F1', 'Weighted Precision',
                 'Weighted Recall', 'Weighted F1', 'Micro Precision', 'Micro Recall', 'Micro F1', 'MCC')


def table_header(sheet, values):
    sheet.append(values)
    for cell in sheet[sheet.max_row]:
        cell.font, cell.fill, cell.alignment = FONT_HEADER, FILL_HEADER, ALIGN_CENTER


def table_row(sheet, values, metric_start):
    sheet.append(values)
    for cell in sheet[sheet.max_row]:
        cell.font = FONT_DATA
        if cell.row % 2 == 0:
            cell.fill = FILL_ZEBRA
        if metric_start <= cell.column < metric_start + len(METRICS):
            cell.number_format = '0.00%' if cell.column == metric_start else '0.0000'


def groups(record):
    return {'Fleet': record['fleet'], **record['backbones']}


def metric_values(metrics):
    return [metrics[key] for key in METRICS]


def write_overview(sheet, cases, seeds):
    table_header(sheet, ('Dirichlet alpha', 'Seed', 'Scope', 'Statistic', 'Final Round', 'Clients', *METRIC_LABELS))
    finals = {}
    for case in cases:
        config, final = case['config'], case['round_history'][-1]
        for scope, values in groups(final).items():
            table_row(sheet, [float(config['alpha']), config['seed'], scope, 'Seed', final['round'],
                              values['client_count'], *metric_values(values)], 7)
            key = (config['alpha'], scope, final['round'], values['client_count'])
            finals.setdefault(key, {})[config['seed']] = values
    for (alpha, scope, number, client_count), values in finals.items():
        if set(values) != set(seeds):
            continue
        for label, stat in (('Mean', mean), ('Sample SD', stdev)):
            table_row(sheet, [float(alpha), 'All 3', scope, label, number, client_count,
                              *(stat(values[seed][key] for seed in seeds) for key in METRICS)], 7)


def write_trajectory(sheet, cases):
    table_header(sheet, ('Dirichlet alpha', 'Seed', 'Scope', 'Round', 'Clients', *METRIC_LABELS,
                         'Fleet Train Loss', 'Round Time (s)', 'Server Aggregation (s)', 'Server Calibration (s)',
                         'Mean Client Compute (s)', 'Mean Client Training (s)', 'Mean Client Prototype Pass (s)',
                         'Anchor-Head Macro-F1', 'Mean Upload (MB)', 'Mean Download (MB)'))
    for case in cases:
        config = case['config']
        for record in case['round_history']:
            for scope, values in groups(record).items():
                anchor = record['diagnostic_anchor_head']
                anchor = anchor['fleet'] if scope == 'Fleet' else anchor['backbones'][scope]
                timing = ([record['train_loss'], record['elapsed_s'], record['server_aggregation_s'],
                           record['server_calibration_s'], record['client_train_s_mean'],
                           record['client_local_training_s_mean'], record['client_prototype_pass_s_mean'],
                           anchor['macro_f1'], record['upload_bytes_mean'] / 1e6,
                           record['download_bytes_mean'] / 1e6] if scope == 'Fleet' else [None] * 7 + [anchor['macro_f1'], None, None])
                table_row(sheet, [float(config['alpha']), config['seed'], scope, record['round'],
                                  values['client_count'], *metric_values(values), *timing], 6)


def write_matrices(sheet, cases):
    sheet.column_dimensions['A'].width = 28
    for column in 'BCDEFG':
        sheet.column_dimensions[column].width = 21
    for case in cases:
        final, config, names = case['round_history'][-1], case['config'], case['class_names']
        for scope, values in groups(final).items():
            sheet.append([f'HC-FedIoV V4 | {scope} | K=100 | alpha = {config["alpha"]} | '
                          f'Seed {config["seed"]} (Final Round {final["round"]})'])
            sheet.cell(sheet.max_row, 1).font = FONT_SECTION
            sheet.append(['Actual vs Predicted', *names])
            for cell in sheet[sheet.max_row][:len(names) + 1]:
                cell.font, cell.fill, cell.border = FONT_SUBHEADER, FILL_SUBHEADER, BORDER_HEADER
                cell.alignment = ALIGN_CENTER
            for index, counts in enumerate(values['confusion_matrix']):
                sheet.append([names[index], *counts])
                row = sheet[sheet.max_row]
                row[0].font, row[0].fill, row[0].border = FONT_SUBHEADER, FILL_SUBHEADER, BORDER_HEADER
                for j, cell in enumerate(row[1:len(names) + 1]):
                    cell.font = FONT_BOLD_DATA if j == index else FONT_DATA
                    if j == index:
                        cell.fill = FILL_HIGHLIGHT
                    cell.border, cell.alignment, cell.number_format = BORDER_THIN, ALIGN_RIGHT, '#,##0'
            sheet.append([None])
            table_header(sheet, ('Class', 'Precision', 'Recall', 'F1-Score', 'FPR', 'FNR', 'Support'))
            for label in names:
                row = values['per_class'][label]
                sheet.append([label, *(row[key] for key in ('precision', 'recall', 'f1-score', 'FPR', 'FNR', 'support'))])
                for cell in sheet[sheet.max_row]:
                    cell.font = FONT_DATA
                    if cell.column > 1:
                        cell.number_format = '#,##0' if cell.column == 7 else '0.0000'
            sheet.append([None])


def export_reports(directory, completed, seeds):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    for dataset, display_name in DATASETS.items():
        cases = [case for case in completed if case['config']['dataset'] == dataset]
        if not cases:
            continue
        workbook = Workbook()
        overview = workbook.active
        overview.title = 'Overview'
        trajectory = workbook.create_sheet('Round-by-Round')
        matrices = workbook.create_sheet('Confusion Matrix')
        pilot = ' | LOCAL PILOT' if cases[0]['pilot'] else ''
        for sheet in workbook:
            config = cases[0]['config']
            sheet.append([f'{display_name} | HC-FedIoV V4 | {config["fleet"].title()} fleet | '
                          f'{config["arm"].title()}{pilot}'])
            sheet['A1'].font = FONT_TITLE
            sheet.sheet_view.showGridLines = False
        prediction = ('Architecture-group and shared auxiliary models are fused'
                      if cases[0]['config']['fleet'] == 'mixed' else 'The shared architecture model is used')
        overview.append([f'{prediction} with calibrated heads. Fleet metrics average the client scores.'])
        trajectory.append(['Each row identifies the partition, seed, prediction scope, and communication round. '
                           'Anchor-Head Macro-F1 is the same global models on the shared anchors (no calibration). '
                           'Fleet rows add timings and the compressed bytes per client.'])
        matrices.append(['Average prediction counts per client. Actual classes are rows.'])
        for sheet in workbook:
            sheet['A2'].font = FONT_SUBTITLE
        write_overview(overview, cases, seeds)
        write_trajectory(trajectory, cases)
        write_matrices(matrices, cases)
        for sheet in (overview, trajectory):
            sheet.freeze_panes = 'D4'
            sheet.auto_filter.ref = f'A3:{get_column_letter(sheet.max_column)}{sheet.max_row}'
            for cell in sheet[3]:
                sheet.column_dimensions[cell.column_letter].width = max(16, len(cell.value) + 3)
            sheet.column_dimensions['C'].width = 24
        path = directory / f'{display_name}_Federated_Report.xlsx'
        temp = path.with_name(f'.{path.name}.tmp')
        workbook.save(temp)
        temp.replace(path)
