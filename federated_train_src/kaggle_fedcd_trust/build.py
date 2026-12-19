"""Build the FedCD Trust-IoV episode runner, its Kaggle notebook and the input dataset folder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FROZEN = PROJECT / 'federated_train_src/Src/FedCD.ipynb'
RELEASE_DATA = PROJECT / 'workstation/HCFedIoV_V4Gen_3seeds/data/processed'
NOTEBOOK = PROJECT / 'federated_train_src/Src/FedCD_TrustIoV_Episode.ipynb'
RUNNER = HERE / 'fedcd_trustiov.py'
INPUTS = HERE / 'INPUTS.json'
UPLOAD = PROJECT / 'kaggle_upload/fedcd-trustiov-inputs'
CUT = '# =============================================================================\n# 8. FULL SIMULATION TRIAL ORCHESTRATOR\n'
OUTPUT = 'fedcd_trustiov'
SETTINGS = """# Select one benchmark case before running the notebook.
MODEL = "StandardMLP"  # StandardMLP, Standard1DCNN, StandardGRU, LightweightBERT, EXLSTM, DAGSNet
CLIENTS = 100  # 10 or 100
ALPHA = "0.01"  # "0.01", "0.1", "0.5"
SEED = 42  # 42, 1042, 2042
STOP_AFTER_ROUND = 1  # absolute end round of this session; the benchmark still ends at 30
RESUME_FROM = None  # set the exact prior completed segment directory under /kaggle/input/
EXECUTE = False  # set True after checking the case, inputs, and available GPU time
from pathlib import Path
"""
LAUNCH = f"""import json
import subprocess
import sys

runner = Path("/kaggle/working/fedcd_trustiov.py")
output = Path("/kaggle/working/{OUTPUT}")
arguments = ["--model", MODEL, "--clients", str(CLIENTS), "--alpha", ALPHA, "--seed", str(SEED),
             "--inputs-manifest", "/kaggle/working/FEDCD_INPUTS.json", "--output", str(output)]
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
    case_id = f"fedcd_trustiov_k{CLIENTS}_{MODEL.lower()}_alpha_{ALPHA}_seed{SEED}"
    case_path = output / "runs" / case_id
    status = json.loads((case_path / "status.json").read_text(encoding="utf-8"))
    if status["state"] == "PAUSED":
        print(f"Paused after round {status['completed_round']}. Final-round evaluation is pending.")
    else:
        checkpoint = case_path / "checkpoints" / "round_30.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["round"] == 30 and state["model_state_dict"]
        print(f"Loaded final checkpoint: {checkpoint}")
        print(f"Final Macro-F1: {state['eval_metrics']['macro_f1']:.4f}")
"""


def digest(path):
    with path.open('rb') as stream:
        value = sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
        return value.hexdigest()


def frozen_prefix():
    cells = json.loads(FROZEN.read_text(encoding='utf-8'))['cells']
    source = ''.join(cells[2]['source'])
    header, body = source.split('\n', 1)
    if header != '%%writefile /kaggle/working/fedcd.py' or body.count(CUT) != 1:
        raise ValueError('Frozen FedCD notebook layout changed')
    return body.split(CUT)[0]


def input_files():
    files = {f'processed/{name}': RELEASE_DATA / name for name in ('trust_iov_train.csv', 'trust_iov_test.csv')}
    for path in sorted((HERE / 'data').rglob('*.json')):
        files[path.relative_to(HERE / 'data').as_posix()] = path
    if len(files) != 14:
        raise ValueError(f'Expected 2 CSV files and 12 maps, found {len(files)} files')
    return files


def build_runner():
    prefix = frozen_prefix()
    RUNNER.write_text(prefix + (HERE / 'episode_core.py').read_text(encoding='utf-8'), encoding='utf-8')
    if not RUNNER.read_text(encoding='utf-8').startswith(prefix):
        raise ValueError('Runner does not start with the frozen method code')
    return prefix


def build_inputs():
    files = input_files()
    manifest = {name: digest(path) for name, path in files.items()}
    INPUTS.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    if UPLOAD.exists():
        shutil.rmtree(UPLOAD)
    for name, path in files.items():
        target = UPLOAD / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    if {name: digest(UPLOAD / name) for name in files} != manifest:
        raise ValueError('Upload folder differs from the manifest')
    return manifest


def cell(source):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                source=source.splitlines(keepends=True))


def build_notebook():
    embedded = {'fedcd_trustiov.py': RUNNER.read_text(encoding='utf-8'),
                'FEDCD_INPUTS.json': INPUTS.read_text(encoding='utf-8'),
                'CRITERIA.md': (HERE / 'CRITERIA.md').read_text(encoding='utf-8')}
    writer = 'from pathlib import Path\n\nFILES = ' + repr(embedded) + (
        '\nfor name, text in FILES.items():\n'
        '    Path("/kaggle/working", name).write_text(text, encoding="utf-8")\n'
        'print("Wrote", ", ".join(FILES))\n')
    notebook = dict(cells=[cell(SETTINGS), cell(writer), cell(LAUNCH), cell(CHECKPOINT)],
                    metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                  language_info=dict(name='python')),
                    nbformat=4, nbformat_minor=5)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prefix = build_runner()
    manifest = build_inputs()
    build_notebook()
    print(f'Runner {RUNNER.name}: frozen method code {len(prefix.splitlines())} lines, sha256 {digest(RUNNER)}')
    print(f'Inputs: {len(manifest)} files copied to {UPLOAD}')
    print(f'Notebook {NOTEBOOK.relative_to(PROJECT)}: sha256 {digest(NOTEBOOK)}')


if __name__ == '__main__':
    main()
