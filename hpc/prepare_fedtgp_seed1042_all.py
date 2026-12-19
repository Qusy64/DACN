"""Build the FedTGP seed-1042 workstation archive from validated project sources."""
import hashlib
import json
import zipfile

from hpc.build import HELPER, PORTABLE_ARGS, ROOT, read_notebook, sha

NAME = "FedTGP_seed1042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASES = PACKAGE.parent / "releases"
INFRASTRUCTURE = RELEASES / "FedPLVM_seed1042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/FedTGP.ipynb"
DAGSNET = ROOT / "workstation/FedTGP_DAGSNet_seed42/src/dagsnet.py"


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before!r}")
    return source.replace(before, after)


def simulator(source):
    result = replace_once(source, "import torch.nn.functional as F",
                          "import torch.nn.functional as F\nfrom dagsnet import DAGSNet")
    result = replace_once(result,
                          '    else:\n        raise ValueError(f"Unknown model name: {model_name}")',
                          '    elif model_name == "DAGSNet":\n'
                          '        model = DAGSNet(window_size=window_size, n_features=n_features, n_classes=n_classes)\n'
                          '    else:\n        raise ValueError(f"Unknown model name: {model_name}")')
    result = replace_once(result, 'choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM"]',
                          'choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"]')
    result = replace_once(result, "    args = parser.parse_args()\n", PORTABLE_ARGS + "    args = parser.parse_args()\n")
    result = replace_once(result, "def main():\n", HELPER + "def main():\n")
    result = replace_once(result, " = resolve_paths(args.dataset, num_clients=args.clients)\n",
                          " = _portable_paths(args)\n")
    result = replace_once(result, '"num_clients": args.clients,\n',
                          '"num_clients": args.clients,\n                    "seed": args.seed,\n')
    result = replace_once(result, '            "round": r, "method": "FedTGP", "model_name": model_name,',
                          '            "round": r, "method": "FedTGP", "model_name": model_name, "seed": seed,')
    return replace_once(result, '            "round": r,\n            "method": "FedTGP",',
                        '            "round": r,\n            "seed": seed,\n            "method": "FedTGP",')


def runner(source):
    result = source.replace("FedTGP/DAGSNet seed42", "FedTGP seed1042")
    result = replace_once(result, "def export(records,dataset,destination):", "def export(records,dataset,destination,model):")
    result = replace_once(result, "{'DAGSNet':records}", "{model:records}")
    result = replace_once(result, "model='DAGSNet',num_clients=config['clients']",
                          "model=config['model'],num_clients=config['clients'],seed=config['seed']")
    result = replace_once(result, "directory=output/'checkpoints/DAGSNet'/",
                          "directory=output/'checkpoints'/config['model']/")
    result = replace_once(result, "    for r,metrics in enumerate(history,1):",
                          """    identifiers = dict(method='FedTGP', model_name=config['model'], dataset=config['dataset'],
                       mode=config['mode'], num_clients=config['clients'], seed=config['seed'])
    for r,metrics in enumerate(history,1):""")
    result = replace_once(result, "if state['round'] != r or state['eval_metrics'] != metrics:",
                          """if (state['round'] != r or state['eval_metrics'] != metrics
                or any(state[k] != v for k, v in identifiers.items())
                or len(state['class_names']) != n):""")
    result = replace_once(result, "if fleet['round'] != config['rounds'] or fleet['class_names'] != state['class_names']:",
                          """if (fleet['round'] != config['rounds'] or fleet['class_names'] != state['class_names']
            or any(fleet[k] != v for k, v in identifiers.items())):""")
    result = result.replace("weights_only=False", "weights_only=True")
    result = replace_once(result, "    p.add_argument('--clients'",
                          "    scenarios = read_json(ROOT/'scenarios.json')\n"
                          "    p.add_argument('--model',choices=scenarios['wall_hours'],required=True)\n"
                          "    p.add_argument('--clients'")
    result = replace_once(result, "    a=p.parse_args()\n",
                          """    a=p.parse_args()
    scenario, = (case for case in scenarios['scenarios']
                 if (case['model'], case['dataset'], case['clients'], case['alpha']) ==
                    (a.model, a.dataset, a.clients, a.alpha))
""")
    result = replace_once(result, "config=dict(method='FedTGP',model='DAGSNet',dataset=a.dataset,",
                          "config=dict(method='FedTGP',model=a.model,dataset=a.dataset,")
    result = replace_once(result, "rounds=rounds,batch_size=64,seed=42,device=a.device,",
                          "rounds=rounds,batch_size=scenario['batch_size'],seed=scenario['seed'],device=a.device,")
    result = replace_once(result, "lr=1e-6 if a.dataset=='ciciov' else 0.01,", "lr=scenario['local_lr'],")
    result = replace_once(result, "'--model','DAGSNet'", "'--model',a.model")
    result = replace_once(result, "'--batch_size','64'", "'--batch_size',str(config['batch_size'])")
    result = replace_once(result, "'--seed','42'", "'--seed',str(config['seed'])")
    result = replace_once(result, "f'fedtgp_benchmark_results_dagsnet_k{a.clients}.json'",
                          "f'fedtgp_benchmark_results_{a.model.lower()}_k{a.clients}.json'")
    result = replace_once(result, "export(records,a.dataset,reports)", "export(records,a.dataset,reports,a.model)")
    return replace_once(result, "peak_reserved_bytes=torch.cuda.max_memory_reserved()))",
                        "peak_reserved_bytes=torch.cuda.max_memory_reserved(),\n"
                        "                       total_bytes=torch.cuda.get_device_properties(0).total_memory))")


def coordinator(source):
    result = source.replace("FedPLVM", "FedTGP").replace("fedplvm", "fedtgp")
    result = replace_once(result, """            if c["model"] == "DAGSNet":
                output = output / "dagsnet_compact_v2"
""", "")
    return replace_once(result, "benchmark_eligible=True, lr=0.001)",
                        "benchmark_eligible=True, lr=c['local_lr'])")


def main():
    if sha(INFRASTRUCTURE) != INFRASTRUCTURE.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Infrastructure archive checksum differs")
    with zipfile.ZipFile(INFRASTRUCTURE) as previous:
        common = ("tools/manage.py", "tools/audit_inputs.py", "private.env.sh", "requirements.txt",
                  "requirements-torch.txt", "check_environment.py", "submit.sh", "suite_seed1042.py",
                  "jobs/run.sbatch", "scenarios.json", "provenance/environment_versions.json")
        members = {name: previous.read(f"FedPLVM_seed1042_all/{name}") for name in common}
        for path in previous.namelist():
            name = path.split("/", 1)[1]
            if name.startswith("data/"):
                content = previous.read(path)
                if hashlib.sha256(content).hexdigest() != sha(ROOT / "Data_Clients" / name[5:]):
                    raise ValueError(f"Canonical data differ: {name}")
                members[name] = content

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/fedtgp.py"] = simulator(original).encode()
    members["src/dagsnet.py"] = DAGSNET.read_bytes()
    classifier_reference = ROOT / "federated_train_src/models/dagsnet.py"
    if sha(DAGSNET) != sha(classifier_reference):
        raise ValueError("Seed-42 DAGSNet differs from the canonical classifier")
    exporter = cells[1].split("\n", 1)[1]
    old_order = '"LightweightBERT", "EXLSTM"]'
    if exporter.count(old_order) != 3:
        raise ValueError("Unexpected canonical report ordering")
    members["src/export_reports.py"] = exporter.replace(old_order, '"LightweightBERT", "EXLSTM", "DAGSNet"]').encode()
    prior_runner = ROOT / "workstation/FedTGP_DAGSNet_seed42/run_case.py"
    case_source = runner(prior_runner.read_text(encoding="utf-8"))
    members["run_case.py"] = case_source.encode()

    scenarios = json.loads(members["scenarios.json"])
    scenarios["method"] = "FedTGP"
    ciciov_local_rates = {"EXLSTM": 1e-10, "DAGSNet": 1e-6}
    for c in scenarios["scenarios"]:
        rates = ciciov_local_rates if c["dataset"] == "ciciov" else {}
        c["local_lr"] = rates.get(c["model"], 0.01)
    members["scenarios.json"] = (json.dumps(scenarios, indent=2) + "\n").encode()
    members["suite_seed1042.py"] = coordinator(members["suite_seed1042.py"].decode()).encode()
    for name in ("submit.sh", "jobs/run.sbatch"):
        source = members[name].decode().replace("FedPLVM", "FedTGP").replace("fedplvm", "fedtgp")
        if name == "jobs/run.sbatch":
            source = replace_once(source, "#SBATCH --mem=32G", "#SBATCH --mem=16G").replace("32G RAM", "16G RAM")
        members[name] = source.encode()
    members["provenance/source_build.json"] = (json.dumps({
        "method": "FedTGP", "seed": 1042, "notebook_sha256": sha(NOTEBOOK),
        "original_simulator_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "simulator_sha256": hashlib.sha256(members["src/fedtgp.py"]).hexdigest(),
        "classifier_sha256": sha(DAGSNET),
        "changes": ["Portable paths", "Explicit seed provenance", "Existing DAGSNet registration"],
    }, indent=2) + "\n").encode()
    for name in ("FedTGP_method_source_review.md", "FedTGP_notebook_implementation.md", "FedTGP_EXLSTM_implementation.md"):
        members[f"provenance/{name}"] = (ROOT / "reports/audits" / name).read_bytes()
    for name in ("README.md", "backup_to_laptop.sh"):
        members[name] = (PACKAGE / name).read_bytes()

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
