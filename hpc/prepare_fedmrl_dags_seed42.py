"""Build the standalone FedMRL/DAGSNet seed-42 workstation release."""

import ast
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from hpc.build import ROOT, build, sha


PACKAGE = ROOT / "workstation/FedMRL_DAGSNet_seed42"
TEMPLATE = ROOT / "workstation/FedTGP_DAGSNet_seed42"
NOTEBOOK = ROOT / "federated_train_src/Src/FedMRL.ipynb"
CLASSIFIER = ROOT / "federated_train_src/models/dagsnet.py"


def replace(source, before, after, count=1):
    if source.count(before) != count:
        raise ValueError(f"Expected {count} occurrences of {before!r}")
    return source.replace(before, after)


def write(name, source):
    target = PACKAGE / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8", newline="\n")


def template(name):
    return (TEMPLATE / name).read_text(encoding="utf-8")


def method_source():
    with tempfile.TemporaryDirectory() as temporary:
        generated = build("FedMRL", destination=temporary)
        source = (generated / "simulator.py").read_text(encoding="utf-8")
        exporter = (generated / "export_reports.py").read_text(encoding="utf-8")

    # StandardMLP remains because the shared auxiliary inherits from it.
    unused = {"Standard1DCNN", "StandardGRU", "LightweightBERT",
              "EXLSTMCell", "EXLSTMBidirectionalLayer", "EXLSTM"}
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if getattr(node, "name", "") in unused:
            del lines[node.lineno - 1:node.end_lineno]
        elif getattr(node, "name", "") == "build_model":
            lines[node.lineno - 1:node.end_lineno] = [
                "def build_model(model_name: str, window_size: int, n_features: int, n_classes: int):\n",
                '    if model_name != "DAGSNet":\n',
                '        raise ValueError(f"Unknown model name: {model_name}")\n',
                "    model = DAGSNet(window_size=window_size, n_features=n_features, n_classes=n_classes)\n",
                "    return model, model.latent_dim\n",
            ]
    selected = replace("".join(lines),
                       'default="Standard1DCNN", choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"]',
                       'default="DAGSNet", choices=["DAGSNet"]')
    selected = replace(selected, '"round": r, "method": "FedMRL",',
                       '"round": r, "seed": seed, "method": "FedMRL",')
    selected = replace(selected, '"round": rounds, "method": "FedMRL",',
                       '"round": rounds, "seed": seed, "method": "FedMRL",')
    selected = replace(selected, '"num_clients": args.clients,\n',
                       '"num_clients": args.clients,\n                    "seed": args.seed,\n')
    classifier = CLASSIFIER.read_text(encoding="utf-8")
    if classifier[classifier.index("DAGSNET_CONFIG = "):].rstrip() not in selected:
        raise ValueError("FedMRL's embedded DAGSNet differs from the shared classifier")
    compile(selected, "fedmrl.py", "exec")
    write("src/fedmrl.py", selected)
    write("src/export_reports.py", exporter)


def prepare_data():
    source = ROOT / "Data_Clients"
    for prefix in ("ciciov2024", "trust_iov"):
        for split in ("train", "test"):
            copy_input(source, Path(f"processed/{prefix}_{split}.csv"))
    scenarios = json.loads(template("scenarios.json"))
    scenarios["method"] = "FedMRL"
    for case in scenarios["scenarios"]:
        case["local_lr"] = 0.01
        relative = (Path("federated_partitions") / case["dataset"] / f"k{case['clients']}"
                    / f"client_indices_dirichlet_alpha_{case['alpha']}.json")
        copy_input(source, relative)
    write("scenarios.json", json.dumps(scenarios, indent=2) + "\n")


def copy_input(source, relative):
    destination = PACKAGE / "data" / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / relative, destination)


def case_runner():
    runner = template("run_case.py").replace("FedTGP", "FedMRL").replace("fedtgp", "fedmrl")
    runner = replace(runner, "['src/fedmrl.py','src/dagsnet.py','src/export_reports.py'",
                     "['src/fedmrl.py','src/export_reports.py'")
    runner = replace(runner, '''local_epochs=1,lr=1e-6 if a.dataset=='ciciov' else 0.01,
        proto_weight=10.0,server_epochs=100,server_lr=0.01,
        server_batch_size=10,margin_threshold=100.0,''',
                     '''local_epochs=1, lr=0.01, small_dim=100, private_dim=128,
        momentum=0.9, weight_decay=0.001, grad_clip=50.0,''')
    runner = replace(runner, ''''--proto_weight','10.0','--server_epochs','100','--server_lr','0.01','--server_batch_size','10',
            '--margin_threshold','100.0','--window_size','16','--test_stride','1',''',
                     ''''--small_dim','100','--momentum','0.9','--weight_decay','0.001','--grad_clip','50.0',
            '--window_size','16','--test_stride','1',''')
    runner = replace(runner, "checkpoint_scope='server_each_round_latest_private_fleet'",
                     "checkpoint_scope='shared_auxiliary_each_round_latest_full_fleet_and_final_int8_fleet'")
    runner = replace(runner, "records=read_json(output/f'fedmrl_benchmark_results_",
                     "output = output / 'dagsnet_compact_v2'\n        records=read_json(output/f'fedmrl_benchmark_results_")
    runner = replace(runner, "num_clients=config['clients']).items()", "num_clients=config['clients'], seed=config['seed']).items()")
    runner = replace(runner, "peak_reserved_bytes=torch.cuda.max_memory_reserved()))",
                     "peak_reserved_bytes=torch.cuda.max_memory_reserved(),\n                       total_bytes=torch.cuda.get_device_properties(0).total_memory))")

    start = runner.index("    directory=output/'checkpoints/DAGSNet'")
    end = runner.index("\n\ndef main():", start)
    validation = '''    directory = output / "checkpoints/DAGSNet" / f"{config['mode']}_k{config['clients']}"
    identifiers = dict(method="FedMRL", model_name="DAGSNet", dataset=config["dataset"],
                       mode=config["mode"], num_clients=config["clients"])
    for r, metrics in enumerate(history, 1):
        state = torch.load(directory / f"round_{r:02d}.pt", map_location="cpu", weights_only=True)
        if state["round"] != r or state["eval_metrics"] != metrics:
            raise ValueError("Checkpoint/metric mismatch")
        if state["state_representation"] != "shared_auxiliary_model":
            raise ValueError("Unexpected server checkpoint representation")
        if any(state[k] != v for k, v in identifiers.items()):
            raise ValueError("Server checkpoint identifies a different case")
        if not state["model_state_dict"] or not all(
                torch.isfinite(t).all() for t in state["model_state_dict"].values()):
            raise ValueError("Invalid shared auxiliary model")
        for key in ("seed", "lr", "small_dim", "private_dim", "momentum", "weight_decay",
                    "grad_clip", "window_size", "train_stride", "local_epochs"):
            if state["method_config"][key] != config[key]:
                raise ValueError(f"Checkpoint configuration differs: {key}")

    clients = set(range(config["clients"]))
    for name in ("client_models_latest.pt", "final_dagsnet_int8.pt"):
        fleet = torch.load(directory / name, map_location="cpu", weights_only=True)
        if (fleet["round"] != config["rounds"] or fleet["seed"] != config["seed"]
                or fleet["class_names"] != state["class_names"]
                or any(fleet[k] != v for k, v in identifiers.items())):
            raise ValueError(f"{name} does not match the final server checkpoint")
        for branch in ("private_model_state_dicts", "local_small_state_dicts", "projector_state_dicts"):
            models = fleet[branch]
            if set(models) != clients or any(not model for model in models.values()):
                raise ValueError(f"Missing client states: {name}/{branch}")
            for model in models.values():
                state_dict = model["model_state_dict"] if "configuration" in model else model
                for value in state_dict.values():
                    tensors = value.values() if isinstance(value, dict) else (value,)
                    if not all(torch.isfinite(t).all() for t in tensors):
                        raise ValueError(f"Nonfinite client state: {name}/{branch}")
        if name == "final_dagsnet_int8.pt" and (
                fleet["eval_metrics"] != history[-1] or set(fleet["client_num_samples"]) != clients
                or any(count < 0 for count in fleet["client_num_samples"].values())
                or fleet["eval_metrics"]["confusion_matrix"] != state["eval_metrics"]["confusion_matrix"]):
            raise ValueError("Final INT8 fleet summary differs from the run")
'''
    runner = runner[:start] + validation + runner[end:]
    write("run_case.py", runner)


def orchestration():
    for name in ("jobs/run.sbatch", "submit.sh", "suite_seed42.py", "backup_to_laptop.sh"):
        code = (template(name).replace(TEMPLATE.name, PACKAGE.name)
                .replace("FedTGP", "FedMRL").replace("fedtgp", "fedmrl")
                .replace("2g.35gb", "1g.18gb"))
        if name != "backup_to_laptop.sh":
            code = (code.replace("normal", "small").replace("36:00:00", "72:00:00")
                    .replace("max36h", "max72h").replace("max_hours=36", "max_hours=72")
                    .replace("36h maximum", "72h maximum"))
        if name == "suite_seed42.py":
            code = replace(code, "/ 'results'\n", "/ 'results' / 'dagsnet_compact_v2'\n")
            code = replace(code, "c['seed'], c['model'], c['batch_size'], c['rounds']",
                           "c['seed'], c['model'], c['batch_size'], c['local_lr'], c['rounds']")
            code = replace(code, "42, 'DAGSNet', 64, 10 if", "42, 'DAGSNet', 64, 0.01, 10 if")
            code = replace(code, "if set(records) != {mode}:",
                           "if set(records) != {mode} or records[mode].get('seed') != 42:")
        write(name, code)


def prepare():
    method_source()
    prepare_data()
    for name in ("tools/manage.py", "tools/audit_inputs.py", "check_environment.py",
                 "requirements.txt", "requirements-torch.txt", "provenance/environment_versions.json",
                 "private.env.sh"):
        write(name, template(name))
    case_runner()
    orchestration()
    write("provenance/source_build.json", json.dumps({
        "method": "FedMRL", "classifier": "DAGSNet", "seed": 42,
        "notebook_sha256": sha(NOTEBOOK), "classifier_sha256": sha(CLASSIFIER),
        "simulator_sha256": sha(PACKAGE / "src/fedmrl.py"),
        "exporter_sha256": sha(PACKAGE / "src/export_reports.py"),
        "changes": "Explicit paths, DAGSNet-only CLI, and seed metadata on result artifacts. Training and evaluation are preserved."
    }, indent=2) + "\n")
    name = "FedMRL_DAGSNet_implementation.md"
    write("provenance/" + name, (ROOT / "reports/audits" / name).read_text(encoding="utf-8"))


def seal():
    files = [
        path for path in sorted(PACKAGE.rglob("*")) if path.is_file()
        and "__pycache__" not in path.parts
        and path.name not in {"PACKAGE_MANIFEST.json", "private.env.sh"}
        and path.relative_to(PACKAGE).parts[0] not in {"runs", "receipts", "control"}
    ]
    entries = [dict(path=p.relative_to(PACKAGE).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in files]
    write("PACKAGE_MANIFEST.json", json.dumps(dict(campaign=PACKAGE.name, files=entries), indent=2) + "\n")
    archive_path = PACKAGE.parent / "releases" / f"{PACKAGE.name}.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for p in files + [PACKAGE / "PACKAGE_MANIFEST.json", PACKAGE / "private.env.sh"]:
            archive.write(p, f"{PACKAGE.name}/{p.relative_to(PACKAGE).as_posix()}")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt release ZIP")
    archive_path.with_suffix(".zip.sha256").write_text(f"{sha(archive_path)}  {archive_path.name}\n",
                                                      encoding="ascii", newline="\n")
    print(archive_path, archive_path.stat().st_size, len(entries))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal-only", action="store_true")
    if parser.parse_args().seal_only:
        seal()
    else:
        prepare()
