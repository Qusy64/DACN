"""Build the self-contained Trust-IoV Kaggle notebook from the frozen V4Gen release."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / 'federated_train_src/Src'
RELEASE = PROJECT / 'workstation/HCFedIoV_V4Gen_3seeds'
RUNNER = 'hcfediov_v4gen_trustiov.py'
NOTEBOOK = SRC / 'HCFedIoV_V4Gen_TrustIoV.ipynb'
AUDIT_SETTINGS = """# Select one benchmark case before running the notebook.
FLEET = "homogeneous"  # "homogeneous" or "mixed"
CLIENTS = 100  # Trust-IoV uses 100 clients
BACKBONE = "StandardMLP"  # homogeneous: StandardMLP; use None for a mixed fleet
ALPHA = "0.01"  # "0.01", "0.1", "0.5"
SEED = 42  # 42, 1042, 2042
ARM = "generator"  # "control" or "generator"
STOP_AFTER_ROUND = 1  # absolute end round of this session; the benchmark still ends at 30
RESUME_FROM = None  # set the exact prior completed segment directory under /kaggle/input/
EXECUTE = False  # set True after checking the case, inputs, and available GPU time
"""
LAUNCH = f"""import json
import subprocess
import sys

runner = Path("/kaggle/working/{RUNNER}")
output = Path("/kaggle/working/hcfediov_v4gen_trustiov")
arguments = ["--fleet", FLEET, "--clients", str(CLIENTS), "--alpha", ALPHA,
             "--seed", str(SEED), "--arm", ARM, "--output", str(output)]
if BACKBONE is not None:
    arguments.extend(["--backbone", BACKBONE])
base = [sys.executable, "-B", "-u", str(runner)]
subprocess.run([*base, "audit", *arguments], check=True)
if EXECUTE:
    arguments.extend(["--stop-after", str(STOP_AFTER_ROUND)])
    if RESUME_FROM is not None:
        source = Path(RESUME_FROM).resolve(strict=True)
        if not source.is_relative_to(Path("/kaggle/input")):
            raise ValueError("Attach the verified previous output and select its exact case directory")
        arguments.extend(["--resume-from", str(source)])
    subprocess.run([*base, "run", *arguments], check=True)
else:
    print("Inputs checked. Set EXECUTE = True to run the selected case.")
"""
CHECKPOINT = """import torch

if EXECUTE:
    label = FLEET + "_k" + str(CLIENTS)
    if BACKBONE is not None:
        label += "_" + BACKBONE.lower()
    case_id = f"trustiov_{label}_alpha_{ALPHA}_seed{SEED}_{ARM}"
    case_path = output / "runs" / case_id
    status = json.loads((case_path / "status.json").read_text(encoding="utf-8"))
    if status["state"] == "PAUSED":
        print(f"Paused after round {status['completed_round']}. Final-round evaluation is pending.")
    else:
        checkpoint = case_path / "checkpoints" / "round_30.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["round"] == 30 and state["server_states"]
        assert all(isinstance(model, dict) and model for model in state["server_states"].values())
        print(f"Loaded final checkpoint: {checkpoint}")
        print(f"Final Macro-F1: {state['eval_metrics']['macro_f1']:.4f}")
"""


def file_digest(path):
    with path.open('rb') as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f'Frozen source no longer has a unique match: {original}')
    return source.replace(original, replacement)


def function_source(code, name):
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(code, node)
    raise ValueError(f'Missing canonical function: {name}')


def source_files():
    paths = ('suite.json', 'src/backbones.py', 'src/benchmark.py', 'src/hcfediov_v4.py',
             'src/window_generator.py', 'src/report_style.py', 'src/export_reports.py',
             'tools/manage.py', 'paired_reports.py', 'data/processed/trust_iov_train.csv',
             'data/processed/trust_iov_test.csv')
    manifest = json.loads((RELEASE / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    recorded = {record['path']: record['sha256'] for record in manifest['files']}
    for name in paths:
        if file_digest(RELEASE / name) != recorded[name]:
            raise ValueError(f'Frozen package checksum mismatch: {name}')
    files = {name: (RELEASE / name).read_text(encoding='utf-8') for name in paths if not name.startswith('data/')}
    files['CRITERIA.md'] = (HERE / 'CRITERIA.md').read_text(encoding='utf-8')
    return files, recorded


def input_manifest(recorded):
    # The episode window maps exist only in the frozen release, which records every checksum.
    data = RELEASE / 'data'
    csv = {split: recorded[f'data/processed/trust_iov_{split}.csv'] for split in ('train', 'test')}
    for split, expected in csv.items():
        path = data / f'processed/trust_iov_{split}.csv'
        if file_digest(path) != expected:
            raise ValueError(f'The local Trust-IoV input differs from the frozen package: {path}')
    partitions = {}
    for clients in (100,):
        partitions[str(clients)] = {}
        for alpha in ('0.01', '0.1', '0.5'):
            name = f'federated_partitions/trustiov/k{clients}/client_windows_dirichlet_alpha_{alpha}.json'
            path = data / name
            actual = file_digest(path)
            if actual != recorded[f'data/{name}']:
                raise ValueError(f'The local episode map differs from the frozen package: {path}')
            partitions[str(clients)][alpha] = actual
    return dict(csv=csv, partitions=partitions)


def adapt_core(code):
    edits = (
        ('def load_datasets(root, config, pilot):',
         'def load_datasets(root, config, pilot, input_paths=None):'),
        ("""    train, test = (pd.read_csv(root / f'data/processed/{prefix}_{split}.csv', low_memory=False)
                   for split in ('train', 'test'))""",
         """    if input_paths is None:
        input_paths = {split: root / f'data/processed/{prefix}_{split}.csv' for split in ('train', 'test')}
    train, test = (pd.read_csv(input_paths[split], low_memory=False) for split in ('train', 'test'))"""),
        ('''    width = config["window_size"]''',
         '''    width = config["window_size"]
    num_clients = len(config['assignment'])'''),
        ('''        partition = root / f'data/federated_partitions/{dataset}/k100/client_indices_dirichlet_alpha_{config["alpha"]}.json'
        indices = json.loads(partition.read_text(encoding='utf-8'))
        if set(indices) != {str(client_id) for client_id in range(100)}:
            raise ValueError('Expected exactly client IDs 0 through 99')''',
         '''        partition = input_paths.get('partition')
        if partition is None:
            folder = root / f'data/federated_partitions/{dataset}/k{num_clients}'
            partition = folder / f'client_indices_dirichlet_alpha_{config["alpha"]}.json'
        indices = json.loads(partition.read_text(encoding='utf-8'))
        if set(indices) != {str(client_id) for client_id in range(num_clients)}:
            raise ValueError(f'Expected exactly client IDs 0 through {num_clients - 1}')'''),
        ('    for client_id in range(100):', '    for client_id in range(num_clients):'),
        ('def run_case(root, directory, config, device, pilot, rounds):',
         'def run_case(root, directory, config, device, pilot, rounds, input_paths=None, stop_after=None):'),
        ('load_datasets(root, config, pilot)\n', 'load_datasets(root, config, pilot, input_paths)\n'),
        ('    for round_number in range(len(history) + 1, rounds + 1):',
         '    session_end = rounds if stop_after is None else stop_after\n'
         '    for round_number in range(len(history) + 1, session_end + 1):'),
        ('''    atomic_json(directory / 'results.json',''',
         '''    if session_end < rounds:
        return
    atomic_json(directory / 'results.json','''),
    )
    edits += (
        ('''            root / f'data/federated_partitions/{dataset}/k100/client_windows_dirichlet_alpha_{config["alpha"]}.json',
            full, 100, class_names, config['train_stride'])''',
         '''            input_paths['partition'] if input_paths is not None else
            root / f'data/federated_partitions/{dataset}/k100/client_windows_dirichlet_alpha_{config["alpha"]}.json',
            full, num_clients, class_names, config['train_stride'])'''),
    )
    for original, replacement in edits:
        code = replace_once(code, original, replacement)
    return code


def notebook_sources():
    files, recorded = source_files()
    inputs = input_manifest(recorded)
    files['INPUTS.json'] = json.dumps(inputs, indent=2) + '\n'
    files['src/hcfediov_v4.py'] = adapt_core(files['src/hcfediov_v4.py'])
    exporter = files.pop('src/export_reports.py')
    exporter = exporter.replace('from .', 'from src.')
    exporter = replace_once(exporter, 'K=100', 'K={len(config["assignment"])}')
    files['paired_reports.py'] = replace_once(files['paired_reports.py'], 'from src.export_reports import',
                                              'from export_reports import')
    notebook = json.loads((SRC / 'FedNH.ipynb').read_text(encoding='utf-8'))
    resolver = function_source(''.join(notebook['cells'][2]['source']).split('\n', 1)[1], 'resolve_paths')
    runner = (HERE / 'runner.py').read_text(encoding='utf-8')
    partition_file = function_source(runner, 'partition_file')

    # These verified, readable sources are embedded so the notebook needs only data attachments.
    bundle = ''.join(f'    {ascii(name)}: {ascii(content)},\n' for name, content in sorted(files.items()))
    support = (
        'FILES = {\n' + bundle + '}\n'
        'if not SUPPORT.exists():\n'
        '    with TemporaryDirectory(dir=ROOT) as temporary:\n'
        '        staging = Path(temporary) / "sources"\n'
        '        for name, source in FILES.items():\n'
        '            path = staging / name\n'
        '            path.parent.mkdir(parents=True, exist_ok=True)\n'
        '            path.write_text(source, encoding="utf-8", newline="\\n")\n'
        '        try:\n'
        '            staging.rename(SUPPORT)\n'
        '        except OSError:\n'
        '            if not SUPPORT.is_dir():\n'
        '                raise\n'
        'for name, source in FILES.items():\n'
        '    if (SUPPORT / name).read_text(encoding="utf-8") != source:\n'
        '        raise ValueError(f"Staged source differs: {name}. Use a fresh notebook working directory.")\n'
        'sys.path.insert(0, str(SUPPORT))\n\n'
    )
    runner = replace_once(runner, '# EMBEDDED_FILES', support.rstrip())
    runner = replace_once(runner, '# CANONICAL_RESOLVER', resolver)

    audit = AUDIT_SETTINGS + '\nfrom pathlib import Path\nfrom hashlib import sha256\n\n\n'
    audit += resolver + '\n\n\n' + partition_file + '\n\n'
    audit += 'INPUTS = ' + repr(inputs) + '\n'
    audit += """
print("#" * 80)
train, test, partitions, _ = resolve_paths("trustiov", CLIENTS)
partition = partition_file(partitions, ALPHA)
expected = dict(INPUTS["csv"], partition=INPUTS["partitions"][str(CLIENTS)][ALPHA])
for name, path in {"train": train, "test": test, "partition": partition}.items():
    with path.open("rb") as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
        actual = checksum.hexdigest()
    if actual != expected[name]:
        raise ValueError(f"Unexpected {name} content: {path}")
    print(f"  {name}: {path}")
"""
    return [
        audit,
        '%%writefile /kaggle/working/export_reports.py\n' + exporter,
        f'%%writefile /kaggle/working/{RUNNER}\n' + runner,
        LAUNCH,
        CHECKPOINT,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, help='Extract the two executable cells for CPU tests or local collection')
    args = parser.parse_args()
    sources = notebook_sources()
    cells = []
    for index, code in enumerate(sources):
        code.encode('ascii')
        if 'best_' in code:
            raise ValueError('Peak-model tracking is forbidden')
        body = code.split('\n', 1)[1] if index in (1, 2) else code
        compile(body, f'cell-{index}', 'exec')
        cells.append(dict(cell_type='code', execution_count=None, id=f'v4gen-{index}', metadata={},
                          outputs=[], source=code.splitlines(keepends=True)))
    if args.stage:
        args.stage.mkdir(parents=True, exist_ok=True)
        for index, filename in ((1, 'export_reports.py'), (2, RUNNER)):
            (args.stage / filename).write_text(sources[index].split('\n', 1)[1], encoding='ascii', newline='\n')
        print(args.stage.resolve())
    else:
        notebook = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3',
                        'language': 'python', 'name': 'python3'}}, nbformat=4, nbformat_minor=5)
        NOTEBOOK.write_text(json.dumps(notebook, indent=1) + '\n', encoding='ascii', newline='\n')
        print(NOTEBOOK)


if __name__ == '__main__':
    main()
