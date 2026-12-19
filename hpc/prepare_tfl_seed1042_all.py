"""Build the standalone TFL seed-1042 workstation release."""
import hashlib
import json
import zipfile

from hpc.build import HELPER, PORTABLE_ARGS, ROOT, read_notebook, sha
from hpc.prepare_fedtgp_seed1042_all import replace_once

NAME = "TFL_seed1042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASES = PACKAGE.parent / "releases"
INFRASTRUCTURE = RELEASES / "FedMRL_seed1042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/TFL.ipynb"


def simulator(source):
    result = replace_once(source, "    args = parser.parse_args()\n", PORTABLE_ARGS + "    args = parser.parse_args()\n")
    result = replace_once(result, "def main():\n", HELPER + "def main():\n")
    result = replace_once(result, " = resolve_paths(args.dataset, num_clients=args.clients)\n", " = _portable_paths(args)\n")
    result = replace_once(result, '            "round": rounds, "method": "TFL", "model_name": model_name,',
                          '            "round": rounds, "seed": seed, "method": "TFL", "model_name": model_name,')
    result = replace_once(result, '            "round": r,\n            "method": "TFL",',
                          '            "round": r,\n            "seed": seed,\n            "method": "TFL",')
    return replace_once(result, '"num_clients": args.clients,\n',
                        '"num_clients": args.clients,\n                "seed": args.seed,\n')


def runner(source):
    result = source.replace("FedMRL", "TFL").replace("fedmrl", "tfl_cnn")
    start = result.index("    clients = set(range")
    end = result.index("\n\ndef main():", start)
    result = result[:start] + '''    if config["model"] == "DAGSNet":
        packed = torch.load(directory / "final_dagsnet_int8.pt", map_location="cpu", weights_only=True)
        if (packed["round"] != config["rounds"] or any(packed[k] != v for k, v in identifiers.items())
                or packed["class_names"] != state["class_names"] or packed["eval_metrics"] != history[-1]
                or packed["method_config"] != method_config or packed["context_sha256"] != context_hash
                or not packed["packed_model_state"]["model_state_dict"]):
            raise ValueError("Final INT8 checkpoint differs from the run")
''' + result[end:]
    start = result.index("    for r, metrics in enumerate(history, 1):")
    end = result.index('    if config["model"] == "DAGSNet":', start)
    result = result[:start] + '''    method_config = read_json(directory / "method_config.json")
    archive = ROOT / "provenance" / f"TFL_CNN_context_k{config['clients']}.json"
    context_hash = digest(directory / "context_manifest.json")
    if (context_hash != digest(archive) or method_config["context_sha256"] != context_hash
            or method_config["selected_configuration_sha256"] != digest(
                ROOT / "provenance/TFL_CNN_selected_configuration.json")):
        raise ValueError("TFL context or reconstruction specification differs from the package")
    effective = method_config["effective_run"]
    expected_run = {"model": config["model"], "num_clients": config["clients"]}
    for key in ("dataset", "mode", "rounds", "local_epochs", "batch_size", "lr",
                "window_size", "train_stride", "test_stride", "seed"):
        expected_run[key] = config[key]
    if any(effective[k] != v for k, v in expected_run.items()):
        raise ValueError("Effective TFL settings differ from the case")
    diagnostics = read_json(directory / "aggregation_diagnostics.json")
    if (diagnostics["context_sha256"] != context_hash
            or [entry["round"] for entry in diagnostics["rounds"]] != list(range(1, config["rounds"] + 1))):
        raise ValueError("Incomplete TFL aggregation diagnostics")

    for r, metrics in enumerate(history, 1):
        state = torch.load(directory / f"round_{r:02d}.pt", map_location="cpu", weights_only=True)
        if (state["round"] != r or state["eval_metrics"] != metrics
                or any(state[k] != v for k, v in identifiers.items())
                or state["context_sha256"] != context_hash or state["method_config"] != method_config):
            raise ValueError("Checkpoint metadata or metrics differ from the case")
        if not state["model_state_dict"] or not all(
                torch.isfinite(t).all() for t in state["model_state_dict"].values()):
            raise ValueError("Invalid TFL global model")

''' + result[end:]
    result = replace_once(result, """local_epochs=1, lr=0.01, small_dim=100, private_dim=128,
        momentum=0.9, weight_decay=0.001, grad_clip=50.0,""",
                          "local_epochs=1, lr=0.005,")
    result = replace_once(result, "            '--small_dim','100','--momentum','0.9','--weight_decay','0.001','--grad_clip','50.0',\n", "")
    result = replace_once(result, """evaluation_scope='mean_client_metrics_and_separate_mean_confusion_matrix',
            checkpoint_scope=('shared_auxiliary_each_round_latest_full_fleet_and_final_int8_fleet'
                              if a.model == 'DAGSNet' else 'shared_auxiliary_each_round_latest_full_fleet')""",
                          """evaluation_scope='shared_global_model',
            checkpoint_scope=('global_model_each_round_and_final_int8_model'
                              if a.model == 'DAGSNet' else 'global_model_each_round')""")
    return result


def coordinator(source):
    result = source.replace("FedMRL", "TFL").replace("fedmrl_benchmark_results_", "tfl_cnn_benchmark_results_")
    result = replace_once(result, "benchmark_eligible=True, lr=0.01)", "benchmark_eligible=True, lr=0.005)")
    return replace_once(result, "return selected, 72", "return selected, 48")


def main():
    if sha(INFRASTRUCTURE) != INFRASTRUCTURE.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Infrastructure archive checksum differs")
    with zipfile.ZipFile(INFRASTRUCTURE) as previous:
        common = ("tools/manage.py", "tools/audit_inputs.py", "private.env.sh", "requirements.txt",
                  "requirements-torch.txt", "check_environment.py", "submit.sh", "suite_seed1042.py",
                  "jobs/run.sbatch", "scenarios.json", "provenance/environment_versions.json",
                  "backup_to_laptop.sh", "run_case.py")
        members = {name: previous.read(f"FedMRL_seed1042_all/{name}") for name in common}
        for path in previous.namelist():
            name = path.split("/", 1)[1]
            if name.startswith("data/"):
                content = previous.read(path)
                if hashlib.sha256(content).hexdigest() != sha(ROOT / "Data_Clients" / name[5:]):
                    raise ValueError(f"Canonical data differ: {name}")
                members[name] = content

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/tfl_cnn.py"] = simulator(original).encode()
    members["src/export_reports.py"] = cells[1].split("\n", 1)[1].encode()
    members["run_case.py"] = runner(members["run_case.py"].decode()).encode()
    scenarios = json.loads(members["scenarios.json"])
    scenarios["method"] = "TFL"
    members["scenarios.json"] = (json.dumps(scenarios, indent=2) + "\n").encode()
    members["suite_seed1042.py"] = coordinator(members["suite_seed1042.py"].decode()).encode()
    for name in ("submit.sh", "jobs/run.sbatch", "backup_to_laptop.sh"):
        members[name] = members[name].decode().replace("FedMRL", "TFL").replace("fedmrl_s1042", "tfl_s1042").encode()
    members["submit.sh"] = replace_once(members["submit.sh"].decode(), "max 72h", "max 48h").encode()
    members["provenance/source_build.json"] = (json.dumps({
        "method": "TFL", "seed": 1042, "context_seed": 4242, "notebook_sha256": sha(NOTEBOOK),
        "original_simulator_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "simulator_sha256": hashlib.sha256(members["src/tfl_cnn.py"]).hexdigest(),
        "changes": ["Portable paths", "Explicit seed provenance", "Separate seed-1042 suite directory"],
    }, indent=2) + "\n").encode()
    for name in ("TFL_CNN_selected_configuration.json", "TFL_CNN_context_k10.json", "TFL_CNN_context_k100.json",
                 "TFL_CNN_notebook_implementation.md", "TFL_DAGSNet_implementation.md"):
        members[f"provenance/{name}"] = (ROOT / "reports/audits" / name).read_bytes()
    members["README.md"] = (PACKAGE / "README.md").read_bytes()

    for name, body in members.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    entries = [dict(path=name, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
               for name, body in sorted(members.items()) if name != "private.env.sh"]
    members["PACKAGE_MANIFEST.json"] = (json.dumps(dict(campaign=NAME, files=entries), indent=2) + "\n").encode()
    release = RELEASES / f"{NAME}.zip"
    with zipfile.ZipFile(release, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, body in sorted(members.items()):
            file = PACKAGE / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(body)
            archive.writestr(f"{NAME}/{name}", body)
    with zipfile.ZipFile(release) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt release ZIP")
    release.with_suffix(".zip.sha256").write_text(f"{sha(release)}  {release.name}\n", encoding="ascii", newline="\n")
    print(release, len(entries))


if __name__ == "__main__":
    main()
