"""Build the five-cell browser notebook and its exact FedCD episode input bundle."""
import ast
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import build

NOTEBOOK = build.NOTEBOOK.with_name('FedCD_TrustIoV_Episode_Browser.ipynb')
ARCHIVE = build.UPLOAD.with_name('fedcd-trustiov-browser-inputs.zip')
AUDIT = """
from hashlib import file_digest
from pathlib import Path
import platform
from zipfile import ZipFile

DATA_ROOT = Path("/kaggle/input")
archives = list(DATA_ROOT.rglob("fedcd-trustiov-browser-inputs.zip"))
if archives:
    if len(archives) != 1:
        raise ValueError("Attach exactly one FedCD input bundle")
    DATA_ROOT = Path("/kaggle/temp/fedcd_trustiov_inputs")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with ZipFile(archives[0]) as archive:
        for name in INPUTS:
            target = DATA_ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))

print("#" * 80)
print(f"  FedCD | Trust-IoV episode | Python {platform.python_version()}")
for name, expected in INPUTS.items():
    matches = [p for p in DATA_ROOT.rglob(Path(name).name) if p.as_posix().endswith("/" + name)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one FedCD input: {name}")
    with matches[0].open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Input checksum differs: {name}")
    print(f"  [PASS] {name}")
"""
LAUNCH = """
# Trust-IoV episode partition, homogeneous fleets.
# Uncomment the models and client counts for the current Kaggle session.
experiments = [
    {"dataset": "trustiov", "clients": 10, "rounds": 30, "model": "StandardMLP"},
    {"dataset": "trustiov", "clients": 10, "rounds": 30, "model": "Standard1DCNN"},
    {"dataset": "trustiov", "clients": 10, "rounds": 30, "model": "StandardGRU"},
    #{"dataset": "trustiov", "clients": 10, "rounds": 30, "model": "LightweightBERT"},
    #{"dataset": "trustiov", "clients": 10, "rounds": 30, "model": "EXLSTM"},
    #{"dataset": "trustiov", "clients": 10, "rounds": 30, "model": "DAGSNet"},
    {"dataset": "trustiov", "clients": 100, "rounds": 30, "model": "StandardMLP"},
    {"dataset": "trustiov", "clients": 100, "rounds": 30, "model": "Standard1DCNN"},
    {"dataset": "trustiov", "clients": 100, "rounds": 30, "model": "StandardGRU"},
    #{"dataset": "trustiov", "clients": 100, "rounds": 30, "model": "LightweightBERT"},
    #{"dataset": "trustiov", "clients": 100, "rounds": 30, "model": "EXLSTM"},
    #{"dataset": "trustiov", "clients": 100, "rounds": 30, "model": "DAGSNet"},
]
ALPHAS = ("0.01", "0.1", "0.5")
SEEDS = (42, 1042, 2042)
STOP_AFTER_ROUND = 30  # Run all rounds of each selected configuration.
RESUME_FROM = {}  # case ID -> exact directory of its prior PAUSED output
EXECUTE = True

import json
from itertools import product
from shlex import join

ALL_MODELS = ("StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet")
if any((exp["dataset"], exp["rounds"]) != ("trustiov", 30) for exp in experiments):
    raise ValueError("This benchmark uses Trust-IoV and final round 30")
cases = [(exp["model"], exp["clients"], alpha, seed) for exp in experiments
         for alpha, seed in product(ALPHAS, SEEDS)]
if not cases or len(set(cases)) != len(cases) or any(
    m not in ALL_MODELS or k not in (10, 100) or a not in ("0.01", "0.1", "0.5") or s not in (42, 1042, 2042)
    for m, k, a, s in cases
):
    raise ValueError("Select unique FedCD benchmark cases")

working = Path("/kaggle/working")
output = working / "fedcd_trustiov"
manifest = working / "FEDCD_INPUTS.json"
manifest.write_text(json.dumps(INPUTS), encoding="utf-8")
case_paths = []

def case_id(model, clients, alpha, seed):
    return f"fedcd_trustiov_k{clients}_{model.lower()}_alpha_{alpha}_seed{seed}"

if set(RESUME_FROM) - {case_id(*case) for case in cases}:
    raise ValueError("RESUME_FROM contains a case outside the selection")
print(f"  FedCD | Trust-IoV episode | {len(cases)} selected cases")
if EXECUTE:
    for index, (model, clients, alpha, seed) in enumerate(cases, 1):
        identifier = case_id(model, clients, alpha, seed)
        print()
        print("#" * 80, flush=True)
        print(f"  STARTING TRIAL [{index}/{len(cases)}]: TRUSTIOV | {model} | "
              f"K={clients} | alpha={alpha} | Seed: {seed} | Rounds: 30", flush=True)
        print("#" * 80, flush=True)
        print()
        args = ["--model", model, "--clients", str(clients), "--alpha", alpha, "--seed", str(seed),
                "--data-root", str(DATA_ROOT), "--inputs-manifest", str(manifest), "--output", str(output),
                "--stop-after", str(STOP_AFTER_ROUND)]
        if identifier in RESUME_FROM:
            source = Path(RESUME_FROM[identifier]).resolve(strict=True)
            if not source.is_relative_to(Path("/kaggle/input")):
                raise ValueError("Attach the prior output under /kaggle/input")
            args.extend(["--resume-from", str(source)])
        !python -u /kaggle/working/fedcd_trustiov.py run {join(args)}
        if get_ipython().user_ns.get("_exit_code") != 0:
            raise RuntimeError(f"FedCD did not finish {identifier}")
        case_paths.append(output / "runs" / identifier)
    !python -u /kaggle/working/export_reports.py
    if get_ipython().user_ns.get("_exit_code") != 0:
        raise RuntimeError("FedCD report export failed")
else:
    print("Inputs checked. Set EXECUTE = True to train.")
"""
CHECKPOINT = """
import torch

for case_path in case_paths:
    status = json.loads((case_path / "status.json").read_text(encoding="utf-8"))
    if status["state"] == "PAUSED":
        print(f"  [PAUSED] {case_path.name} | round {status['completed_round']}/30")
        continue
    path = case_path / "checkpoints" / "round_30.pt"
    assert path.is_file(), f"Missing final checkpoint: {path}"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["round"] == 30 and isinstance(checkpoint["model_state_dict"], dict)
    assert checkpoint["model_state_dict"]
    print(f"  [PASS] {case_path.name} | Round: 30 | Macro-F1: {checkpoint['eval_metrics']['macro_f1']:.4f}")
"""
EXPORT = """
from statistics import mean, stdev

def export(root):
    groups, metrics = {}, {}
    for path in sorted((root / "runs").glob("*/results.json")):
        status = json.loads(path.with_name("status.json").read_text(encoding="utf-8"))
        result = json.loads(path.read_text(encoding="utf-8"))
        config = result["config"]
        if status["state"] != "COMPLETE" or status["completed_round"] != 30 or result["pilot"]:
            continue
        seed, clients, model, alpha = (config[key] for key in ("seed", "clients", "model", "alpha"))
        if result["final_metrics"]["round"] != 30 or status["case_id"] != config["id"]:
            raise ValueError(f"Unexpected final round or configuration: {path}")
        groups.setdefault(seed, {}).setdefault("FedCD", {}).setdefault(clients, {}).setdefault(
            model, {})[f"dirichlet_alpha_{alpha}"] = result
        metrics.setdefault((model, clients, alpha), {})[seed] = result["final_macro_f1"]
    for seed, structured in sorted(groups.items()):
        workbook = openpyxl.Workbook()
        build_overall_sheet(workbook.active, "trustiov", structured)
        build_method_sheet(workbook.create_sheet(), "FedCD", structured["FedCD"], "trustiov")
        build_confusion_matrix_sheet(workbook.create_sheet(), "trustiov", structured)
        for sheet in workbook:
            sheet["A2"] = f'{sheet["A2"].value} | Episode | Seed {seed}'
        workbook.save(root / f"Trust-IoV_FedCD_seed_{seed}.xlsx")
    if metrics:
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Round 30 Macro-F1"
        sheet.append(["Model", "Clients", "Alpha", "Seed 42", "Seed 1042", "Seed 2042", "Mean", "Sample SD"])
        for key, scores in sorted(metrics.items()):
            values = [scores.get(seed) for seed in (42, 1042, 2042)]
            summary = [mean(values), stdev(values)] if None not in values else [None, None]
            sheet.append([*key, *values, *summary])
        autofit_columns(sheet)
        workbook.save(root / "Trust-IoV_FedCD_Across_Seeds.xlsx")
    print(f"FedCD reports: {len(groups)} seed workbooks; round 30 only.")

if __name__ == "__main__":
    export(Path("/kaggle/working/fedcd_trustiov"))
"""


def main():
    runner = build.RUNNER.read_text(encoding='utf-8')
    assert runner == build.frozen_prefix() + (build.HERE / 'episode_core.py').read_text(encoding='utf-8')
    inputs = json.loads(build.INPUTS.read_text(encoding='utf-8'))
    original = json.loads(build.FROZEN.read_text(encoding='utf-8'))['cells']
    exporter = ''.join(original[1]['source']).split('\n', 1)[1]
    exporter = (exporter.split('def discover_results(', 1)[0]
                + 'def autofit_columns(' + exporter.split('def autofit_columns(', 1)[1].split('def export_reports(', 1)[0]
                + EXPORT)
    sources = ['INPUTS = ' + repr(inputs) + '\n' + AUDIT,
               '%%writefile /kaggle/working/export_reports.py\n' + exporter,
               '%%writefile /kaggle/working/fedcd_trustiov.py\n' + runner, LAUNCH, CHECKPOINT]
    for index, source in enumerate(sources):
        assert source.isascii() and 'best_' not in source
        if index != 3:
            ast.parse(source.split('\n', 1)[1] if index in (1, 2) else source)
    notebook = dict(cells=[dict(build.cell(source), id=f'fedcd-browser-{i}') for i, source in enumerate(sources)],
                    metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
                    nbformat=4, nbformat_minor=5)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1) + '\n', encoding='ascii')
    with ZipFile(ARCHIVE, 'w', compression=ZIP_DEFLATED) as archive:
        for name, expected in inputs.items():
            path = build.UPLOAD / name
            if build.digest(path) != expected:
                raise ValueError(f'Input differs from frozen manifest: {name}')
            archive.write(path, arcname=name)
    print(NOTEBOOK)
    print(ARCHIVE)


if __name__ == '__main__':
    main()
