"""Build the separate FedTGP + DAGSNet campaign from the verified project sources."""
import ast
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from hpc.build import ROOT, build, sha

PACKAGE = ROOT / 'workstation/FedTGP_DAGSNet_seed42'
BASE = ROOT / 'workstation/FedSA_LightweightBERT_seed42'
NOTEBOOK = ROOT / 'federated_train_src/Src/FedTGP.ipynb'
CLASSIFIER = ROOT / 'federated_train_src/models/dagsnet.py'


def replace(source, before, after, count=1):
    if source.count(before) != count:
        raise ValueError(f'Expected {count} occurrences of {before!r}')
    return source.replace(before, after)


def write(name, source):
    path = PACKAGE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8', newline='\n')


def prepare():
    with tempfile.TemporaryDirectory() as scratch:
        generated = build('FedTGP', destination=Path(scratch))
        source = (generated / 'simulator.py').read_text(encoding='utf-8')
        exporter = (generated / 'export_reports.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    remove = {'StandardMLP', 'Standard1DCNN', 'StandardGRU', 'LightweightBERT',
              'EXLSTMCell', 'EXLSTMBidirectionalLayer', 'EXLSTM'}
    lines = source.splitlines(keepends=True)
    for node in reversed(tree.body):
        if getattr(node, 'name', '') in remove:
            del lines[node.lineno - 1:node.end_lineno]
        elif getattr(node, 'name', '') == 'build_model':
            lines[node.lineno - 1:node.end_lineno] = [
                'def build_model(model_name, window_size, n_features, n_classes):\n',
                '    if model_name != "DAGSNet":\n',
                '        raise ValueError(f"Unknown model name: {model_name}")\n',
                '    model = DAGSNet(window_size=window_size, n_features=n_features, n_classes=n_classes)\n',
                '    return model, model.latent_dim\n']
    selected = replace(''.join(lines), 'import torch.nn.functional as F',
                       'import torch.nn.functional as F\nfrom dagsnet import DAGSNet')
    selected = replace(selected,
                       'default="Standard1DCNN", choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM"]',
                       'default="DAGSNet", choices=["DAGSNet"]')
    selected = replace(selected, 'standalone Kaggle IoV benchmark', 'standalone workstation IoV benchmark')
    selected = replace(selected,
                       '- Canonical StandardMLP/Standard1DCNN/StandardGRU, latent_dim=128.\n'
                       '- Existing centralized LightweightBERT: 4 layers,256 dim,4 heads,FF1024,CLS.\n'
                       '- Established EXLSTM recurrent-attention reconstruction, ordinary head and raw128.\n',
                       '- Existing compact DAGSNet reconstruction, ordinary head and raw128.\n')
    selected = replace(selected, 'lr=.01,E=1,S=100,tau=100.',
                       'E=1,S=100,tau=100. The workstation runner records the dataset-specific local rate.')
    write('src/fedtgp.py', selected)
    write('src/export_reports.py', replace(exporter, '"LightweightBERT", "EXLSTM"]',
                                           '"LightweightBERT", "EXLSTM", "DAGSNet"]', 3))
    shutil.copyfile(CLASSIFIER, PACKAGE / 'src/dagsnet.py')

    common = ['tools/manage.py', 'tools/audit_inputs.py', 'check_environment.py',
              'requirements.txt', 'requirements-torch.txt', 'provenance/environment_versions.json',
              'private.env.sh']
    for name in common:
        write(name, (BASE / name).read_text(encoding='utf-8'))
    for file in (BASE / 'data').rglob('*'):
        if file.is_file():
            dest = PACKAGE / 'data' / file.relative_to(BASE / 'data')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or sha(file) != sha(dest):
                shutil.copyfile(file, dest)
    scenarios = json.loads((BASE / 'scenarios.json').read_text())
    scenarios['method'] = 'FedTGP'
    for case in scenarios['scenarios']:
        case.update(model='DAGSNet', batch_size=64, local_lr=1e-6 if case['dataset'] == 'ciciov' else 0.01)
    write('scenarios.json', json.dumps(scenarios, indent=2) + '\n')

    runner = (BASE / 'run_case.py').read_text(encoding='utf-8')
    runner = (runner.replace('FedSA', 'FedTGP').replace('LightweightBERT', 'DAGSNet')
              .replace('fedsa', 'fedtgp').replace('lightweightbert', 'dagsnet').replace('512', '64'))
    runner = replace(runner, "local_epochs=1,lr=0.001,lambda_1=0.1,lambda_2=0.01,lambda_3=1.0,alpha_ema=0.9,",
                     "local_epochs=1,lr=1e-6 if a.dataset=='ciciov' else 0.01,\n"
                     "        proto_weight=10.0,server_epochs=100,server_lr=0.01,\n"
                     "        server_batch_size=10,margin_threshold=100.0,")
    runner = replace(runner, """'--rounds',str(rounds),'--batch_size','64','--local_epochs','1','--lr','0.001','--lambda_1','0.1',
            '--lambda_2','0.01','--lambda_3','1.0','--alpha_ema','0.9','--window_size','16','--test_stride','1',""",
                     """'--rounds',str(rounds),'--batch_size','64','--local_epochs','1','--lr',str(config['lr']),
            '--proto_weight','10.0','--server_epochs','100','--server_lr','0.01','--server_batch_size','10',
            '--margin_threshold','100.0','--window_size','16','--test_stride','1',""")
    runner = replace(runner,
                     "evaluation_scope='mean_client_confusion_matrix',checkpoint_scope='client0_and_anchors_not_full_fleet_resume'",
                     "evaluation_scope='mean_client_metrics_and_separate_mean_confusion_matrix',\n"
                     "            checkpoint_scope='server_each_round_latest_private_fleet'")
    runner = replace(runner, "['src/fedtgp.py','src/export_reports.py'", "['src/fedtgp.py','src/dagsnet.py','src/export_reports.py'")
    runner = replace(runner, "sys.path.insert(0,str(ROOT/'tools'))",
                     "sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'src')]")
    start = runner.index('        if state[\'round\']')
    end = runner.index('\n\ndef main():', start)
    runner = runner[:start] + '''        if state['round'] != r or state['eval_metrics'] != metrics:
            raise ValueError('Checkpoint/metric mismatch')
        if state['state_representation'] != 'server_prototype_generator':
            raise ValueError('Unexpected server checkpoint representation')
        if not state['model_state_dict'] or not all(torch.isfinite(t).all() for t in state['model_state_dict'].values()):
            raise ValueError('Invalid prototype generator')
        prototypes = state['global_prototypes']
        if set(prototypes) != set(range(n)) or not all(
                t.shape == (128,) and torch.isfinite(t).all() for t in prototypes.values()):
            raise ValueError('Invalid global prototypes')
        for key in ('seed', 'lr', 'server_epochs', 'server_lr', 'server_batch_size', 'proto_weight',
                    'margin_threshold', 'window_size', 'train_stride', 'local_epochs'):
            if state['method_config'][key] != config[key]:
                raise ValueError(f'Checkpoint configuration differs: {key}')

    fleet = torch.load(directory / 'client_models_latest.pt', map_location='cpu', weights_only=False)
    if fleet['round'] != config['rounds'] or fleet['class_names'] != state['class_names']:
        raise ValueError('Private fleet does not match the final server round')
    clients = fleet['client_model_state_dicts']
    if set(clients) != set(range(config['clients'])) or any(
            not model or not all(torch.isfinite(t).all() for t in model.values()) for model in clients.values()):
        raise ValueError('Missing or nonfinite private client model')
''' + runner[end:]
    write('run_case.py', runner)

    for name in ['jobs/run.sbatch', 'submit.sh', 'suite_seed42.py', 'backup_to_laptop.sh']:
        code = (BASE / name).read_text(encoding='utf-8')
        code = (code.replace('FedSA_LightweightBERT_seed42', PACKAGE.name)
                    .replace('FedSA', 'FedTGP').replace('LightweightBERT', 'DAGSNet')
                    .replace('fedsa_bert_s42', 'fedtgp_dags_s42')
                    .replace('fedsa_benchmark_results_lightweightbert', 'fedtgp_benchmark_results_dagsnet')
                    .replace('512', '64'))
        if name == 'suite_seed42.py':
            code = replace(code, "legacy = root.parent / 'FedTGP_DAGSNet_seed42/control/last_submission.json'",
                           "legacy = root.parent / 'FedSA_DAGSNet_seed42/control/last_submission.json'")
            code = code.replace('earlier FedTGP submission', 'earlier FedSA submission')
            code = replace(code, "pilot=False, benchmark_eligible=True)",
                           "pilot=False, benchmark_eligible=True, lr=c['local_lr'])")
        write(name, code)
    write('provenance/source_build.json', json.dumps({
        'notebook_sha256': sha(NOTEBOOK), 'classifier_sha256': sha(CLASSIFIER),
        'simulator_sha256': sha(PACKAGE / 'src/fedtgp.py'),
        'changes': 'Explicit paths and DAGSNet-only selector; FedTGP computations and checkpoints retained.'
    }, indent=2) + '\n')
    for name in ['FedTGP_notebook_implementation.md', 'FedTGP_method_source_review.md']:
        write('provenance/' + name, (ROOT / 'reports/audits' / name).read_text(encoding='utf-8'))


def seal():
    files = [p for p in sorted(PACKAGE.rglob('*')) if p.is_file()
             and '__pycache__' not in p.parts and p.name not in {'PACKAGE_MANIFEST.json', 'private.env.sh'}
             and p.relative_to(PACKAGE).parts[0] not in {'runs', 'receipts', 'control'}]
    entries = [dict(path=p.relative_to(PACKAGE).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in files]
    write('PACKAGE_MANIFEST.json', json.dumps(dict(campaign=PACKAGE.name, files=entries), indent=2) + '\n')
    path = PACKAGE.parent / 'releases' / f'{PACKAGE.name}.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for file in files + [PACKAGE / 'PACKAGE_MANIFEST.json', PACKAGE / 'private.env.sh']:
            archive.write(file, f'{PACKAGE.name}/{file.relative_to(PACKAGE).as_posix()}')
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt release ZIP')
    path.with_suffix('.zip.sha256').write_text(f'{sha(path)}  {path.name}\n', encoding='ascii', newline='\n')
    print(path, path.stat().st_size, len(entries))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal-only', action='store_true')
    if parser.parse_args().seal_only:
        seal()
    else:
        prepare()
