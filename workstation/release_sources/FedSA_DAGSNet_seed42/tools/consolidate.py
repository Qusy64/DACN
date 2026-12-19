"""Build two seed42 Excel workbooks from the 12 verified production backups."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.manage import digest, read_json, verify, write_json
from run_case import load


def consolidate(backups_root, output, overwrite=False):
    import openpyxl
    expected = {(d, k, f'dirichlet_alpha_{a}') for d in ['ciciov', 'trustiov'] for k in [10, 100] for a in ['0.5', '0.1', '0.01']}
    records = {}
    provenance = []
    for manifest in sorted(Path(backups_root).glob('*/BACKUP_MANIFEST.json')):
        job = manifest.parent
        status_path = job / 'status.json'
        if not status_path.exists():
            continue
        status = read_json(status_path)
        if status['state'] != 'COMPLETE' or status.get('benchmark_eligible') is not True:
            continue
        verify(job)
        if status.get('method') != 'FedSA' or status.get('model') != 'DAGSNet' or status.get('seed') != 42:
            raise ValueError(f'Unexpected method/classifier/seed: {job}')
        matches = list(job.glob('results/dagsnet_compact_v2/fedsa_benchmark_results_*.json'))
        if len(matches) != 1:
            raise ValueError(f'Expected one result file: {job}')
        data = read_json(matches[0])
        if set(data) != {status['mode']}:
            raise ValueError(f'Result split differs from run metadata: {job}')
        record = data[status['mode']]
        key = (status['dataset'], status['clients'], status['mode'])
        rounds = 10 if key[0] == 'ciciov' else 30
        if key not in expected or key in records:
            raise ValueError(f'Duplicate/unexpected configuration: {key}; supply a directory with one selected completed attempt per case')
        expected_settings = dict(dataset=key[0], model='DAGSNet', clients=key[1], seed=42,
             rounds=rounds, local_epochs=1, batch_size=64, lr=0.001, lambda_1=0.1,
             lambda_2=0.01, lambda_3=1.0, alpha_ema=0.9, window_size=16, test_stride=1, device='cuda')
        if any(record['classifier_run'].get(k) != v for k, v in expected_settings.items()):
            raise ValueError(f'Configuration settings differ from the frozen campaign: {job}')
        if read_json(job / 'configuration.json')['source_sha256'] != digest(ROOT / 'src/fedsa.py'):
            raise ValueError(f'Simulator release differs from this package: {job}')
        if ([r['round'] for r in record['round_history']] != list(range(1, rounds + 1))
                or record['final_metrics'] != record['round_history'][-1]
                or record['classifier_run']['seed'] != 42):
            raise ValueError(f'Incomplete production history: {job}')
        records[key] = record
        provenance.append(dict(run_id=job.name, dataset=key[0], clients=key[1], mode=key[2]))
    missing = sorted(expected - records.keys())
    if missing:
        raise ValueError(f'Seed42 suite is incomplete ({len(records)}/12); missing: {missing}. Individual job Excel reports remain usable.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        for label in ['CIC-IoV2024', 'Trust-IoV']:
            if (output / f'{label}_Federated_Report.xlsx').exists():
                raise FileExistsError('Output reports exist; choose another directory or pass --overwrite')
    exporter = load(ROOT / 'src/export_reports.py', 'consolidated_fedsa_exporter')
    paths = []
    for ds, label in [('ciciov', 'CIC-IoV2024'), ('trustiov', 'Trust-IoV')]:
        structured = {'FedSA': {k: {'DAGSNet': {m: records[(ds, k, m)] for d, kk, m in sorted(expected) if d == ds and kk == k}} for k in [10, 100]}}
        path = output / f'{label}_Federated_Report.xlsx'
        if path.exists() and not overwrite:
            raise FileExistsError(f'{path}; choose a new output directory or pass --overwrite')
        book = openpyxl.Workbook()
        exporter.build_overall_sheet(book.active, ds, structured)
        exporter.build_method_sheet(book.create_sheet(), 'FedSA', structured['FedSA'], ds)
        exporter.build_confusion_matrix_sheet(book.create_sheet(), ds, structured)
        book.save(path)
        reopened = openpyxl.load_workbook(path, read_only=True)
        if reopened['Overall'].max_row != 10 or reopened['FedSA'].max_row != 4 + 6 * (10 if ds == 'ciciov' else 30):
            raise ValueError('Consolidated reporting coverage failed')
        reopened.close()
        paths.append(str(path))
    write_json(output / 'coverage_seed42.json', dict(seed=42, configurations=provenance, completed=12))
    return paths


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backups-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    print(json.dumps(consolidate(a.backups_root, a.output, a.overwrite), indent=2))
