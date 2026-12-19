"""Generate standalone scripts; never maintain another training implementation."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ['dirichlet_alpha_0.5', 'dirichlet_alpha_0.1', 'dirichlet_alpha_0.01']
PORTABLE_ARGS = '''    parser.add_argument("--train_csv", type=str)
    parser.add_argument("--test_csv", type=str)
    parser.add_argument("--partition_dir", type=str)
    parser.add_argument("--output_dir", type=str)
'''
HELPER = '''
def _portable_paths(args):
    from pathlib import Path
    values = [args.train_csv, args.test_csv, args.partition_dir, args.output_dir]
    if not any(values):
        return resolve_paths(args.dataset, num_clients=args.clients)
    if not all(values):
        raise ValueError("Explicit paths require --train_csv, --test_csv, --partition_dir and --output_dir")
    paths = tuple(Path(x).expanduser().resolve() for x in values)
    if not paths[0].is_file() or not paths[1].is_file() or not paths[2].is_dir():
        raise FileNotFoundError("Missing explicit CSV or partition directory")
    return paths

'''


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_notebook(path):
    n = json.loads(Path(path).read_text(encoding='utf-8'))
    if len(n['cells']) != 5 or any(c['cell_type'] != 'code' for c in n['cells']):
        raise ValueError(f'Expected five code cells: {path}')
    sources = [''.join(c['source']) for c in n['cells']]
    if not sources[1].startswith('%%writefile /kaggle/working/export_reports.py\n'):
        raise ValueError('Unexpected exporter header')
    if not sources[2].startswith('%%writefile /kaggle/working/'):
        raise ValueError('Unexpected simulator header')
    return sources


def build(method, source_root=ROOT, destination=None):
    path = Path(source_root) / 'federated_train_src/Src' / f'{method}.ipynb'
    sources = read_notebook(path)
    script = sources[2].split('\n', 1)[1]
    tree = ast.parse(script)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    parse = next(n for n in main.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                 and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'parse_args')
    resolves = [n for n in ast.walk(main) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'resolve_paths']
    if len(resolves) != 1:
        raise ValueError(f'Expected exactly one resolver call in {method}.main')
    call = resolves[0]
    lines = script.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    edits = [(offsets[parse.lineno - 1], offsets[parse.lineno - 1], PORTABLE_ARGS),
             (offsets[call.lineno - 1] + call.col_offset, offsets[call.end_lineno - 1] + call.end_col_offset, '_portable_paths(args)'),
             (offsets[main.lineno - 1], offsets[main.lineno - 1], HELPER)]
    generated = script
    for start, end, replacement in sorted(edits, reverse=True):
        generated = generated[:start] + replacement + generated[end:]
    compile(generated, f'{method}.py', 'exec')
    # Check every original definition except the CLI dispatcher byte-for-byte.
    changed = {n.name: n for n in ast.parse(generated).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name != 'main':
            assert ast.get_source_segment(script, node) == ast.get_source_segment(generated, changed[node.name]), node.name
    models = []
    for node in ast.walk(main):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
            if any(isinstance(a, ast.Constant) and a.value == '--model' for a in node.args):
                models = ast.literal_eval(next(k.value for k in node.keywords if k.arg == 'choices'))
    destination = Path(destination or Path(source_root) / 'hpc/build') / method
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'simulator.py').write_text(generated, encoding='utf-8', newline='\n')
    exporter = sources[1].split('\n', 1)[1]
    compile(exporter, f'{method}_exporter.py', 'exec')
    (destination / 'export_reports.py').write_text(exporter, encoding='utf-8', newline='\n')
    metadata = dict(method=method, notebook_sha256=sha(path), simulator_source_sha256=hashlib.sha256(script.encode()).hexdigest(),
                    generated_sha256=sha(destination / 'simulator.py'), exporter_sha256=sha(destination / 'export_reports.py'), models=models,
                    generation='verbatim definitions; CLI path arguments and adapter only')
    (destination / 'build.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return destination


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods', nargs='+', required=True)
    p.add_argument('--destination', type=Path, default=ROOT / 'hpc/build')
    args = p.parse_args()
    for method in args.methods:
        print(build(method, destination=args.destination))


if __name__ == '__main__':
    main()
