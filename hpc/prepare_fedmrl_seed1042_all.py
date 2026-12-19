"""Build the standalone FedMRL seed-1042 release from the canonical notebook."""
import hashlib
import json
import zipfile

from hpc.build import HELPER, PORTABLE_ARGS, ROOT, read_notebook, sha
from hpc.prepare_fedtgp_seed1042_all import replace_once

NAME = "FedMRL_seed1042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASES = PACKAGE.parent / "releases"
INFRASTRUCTURE = RELEASES / "FedSA_seed1042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/FedMRL.ipynb"


def simulator(source):
    result = replace_once(source, "    args = parser.parse_args()\n", PORTABLE_ARGS + "    args = parser.parse_args()\n")
    result = replace_once(result, "def main():\n", HELPER + "def main():\n")
    result = replace_once(result, " = resolve_paths(args.dataset, num_clients=args.clients)\n", " = _portable_paths(args)\n")
    for round_value in ("r", "rounds"):
        marker = f'"round": {round_value}, "method": "FedMRL",'
        result = replace_once(result, marker, f'"round": {round_value}, "seed": seed, "method": "FedMRL",')
    result = replace_once(result, '            "round": r,\n            "method": "FedMRL",',
                          '            "round": r,\n            "seed": seed,\n            "method": "FedMRL",')
    return replace_once(result, '"num_clients": args.clients,\n',
                        '"num_clients": args.clients,\n                    "seed": args.seed,\n')


def runner(source):
    result = source.replace("FedMRL/DAGSNet seed42", "FedMRL seed1042")
    result = replace_once(result, "def export(records,dataset,destination):", "def export(records,dataset,destination,model):")
    result = replace_once(result, "{'DAGSNet':records}", "{model:records}")
    result = replace_once(result, "model='DAGSNet',num_clients=config['clients']",
                          "model=config['model'],num_clients=config['clients']")
    result = replace_once(result, 'output / "checkpoints/DAGSNet" /',
                          'output / "checkpoints" / config["model"] /')
    result = replace_once(result, 'model_name="DAGSNet", dataset=config["dataset"]',
                          'model_name=config["model"], dataset=config["dataset"]')
    result = replace_once(result, 'mode=config["mode"], num_clients=config["clients"])',
                          'mode=config["mode"], num_clients=config["clients"], seed=config["seed"])')
    result = replace_once(result, '    for name in ("client_models_latest.pt", "final_dagsnet_int8.pt"):',
                          '''    fleet_files = ["client_models_latest.pt"]
    if config["model"] == "DAGSNet":
        fleet_files.append("final_dagsnet_int8.pt")
    for name in fleet_files:''')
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
    result = replace_once(result, "config=dict(method='FedMRL',model='DAGSNet',dataset=a.dataset,",
                          "config=dict(method='FedMRL',model=a.model,dataset=a.dataset,")
    result = replace_once(result, "rounds=rounds,batch_size=64,seed=42,device=a.device,",
                          "rounds=rounds,batch_size=scenario['batch_size'],seed=scenario['seed'],device=a.device,")
    result = replace_once(result, "checkpoint_scope='shared_auxiliary_each_round_latest_full_fleet_and_final_int8_fleet'",
                          """checkpoint_scope=('shared_auxiliary_each_round_latest_full_fleet_and_final_int8_fleet'
                              if a.model == 'DAGSNet' else 'shared_auxiliary_each_round_latest_full_fleet')""")
    result = replace_once(result, "'--model','DAGSNet'", "'--model',a.model")
    result = replace_once(result, "'--batch_size','64'", "'--batch_size',str(config['batch_size'])")
    result = replace_once(result, "'--seed','42'", "'--seed',str(config['seed'])")
    result = replace_once(result, "        output = output / 'dagsnet_compact_v2'\n",
                          "        if a.model == 'DAGSNet':\n            output = output / 'dagsnet_compact_v2'\n")
    result = replace_once(result, "f'fedmrl_benchmark_results_dagsnet_k{a.clients}.json'",
                          "f'fedmrl_benchmark_results_{a.model.lower()}_k{a.clients}.json'")
    return replace_once(result, "export(records,a.dataset,reports)", "export(records,a.dataset,reports,a.model)")


def coordinator(source):
    result = source.replace("FedSA", "FedMRL").replace("fedsa_benchmark_results_", "fedmrl_benchmark_results_")
    result = replace_once(result, "FedMRL_DAGSNet_seed42/control/last_submission.json",
                          "FedSA_DAGSNet_seed42/control/last_submission.json")
    result = replace_once(result, "earlier FedMRL submission", "earlier FedSA submission")
    return replace_once(result, "benchmark_eligible=True, lr=0.001)",
                        "benchmark_eligible=True, lr=0.01)")


def main():
    if sha(INFRASTRUCTURE) != INFRASTRUCTURE.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Infrastructure archive checksum differs")
    with zipfile.ZipFile(INFRASTRUCTURE) as previous:
        common = ("tools/manage.py", "tools/audit_inputs.py", "private.env.sh", "requirements.txt",
                  "requirements-torch.txt", "check_environment.py", "submit.sh", "suite_seed1042.py",
                  "jobs/run.sbatch", "scenarios.json", "provenance/environment_versions.json",
                  "backup_to_laptop.sh")
        members = {name: previous.read(f"FedSA_seed1042_all/{name}") for name in common}
        for path in previous.namelist():
            name = path.split("/", 1)[1]
            if name.startswith("data/"):
                content = previous.read(path)
                if hashlib.sha256(content).hexdigest() != sha(ROOT / "Data_Clients" / name[5:]):
                    raise ValueError(f"Canonical data differ: {name}")
                members[name] = content

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/fedmrl.py"] = simulator(original).encode()
    members["src/export_reports.py"] = cells[1].split("\n", 1)[1].encode()
    prior_runner = ROOT / "workstation/FedMRL_DAGSNet_seed42/run_case.py"
    members["run_case.py"] = runner(prior_runner.read_text(encoding="utf-8")).encode()
    scenarios = json.loads(members["scenarios.json"])
    scenarios["method"] = "FedMRL"
    members["scenarios.json"] = (json.dumps(scenarios, indent=2) + "\n").encode()
    members["suite_seed1042.py"] = coordinator(members["suite_seed1042.py"].decode()).encode()
    for name in ("submit.sh", "jobs/run.sbatch", "backup_to_laptop.sh"):
        members[name] = members[name].decode().replace("FedSA", "FedMRL").replace("fedsa_s1042", "fedmrl_s1042").encode()
    members["provenance/source_build.json"] = (json.dumps({
        "method": "FedMRL", "seed": 1042, "notebook_sha256": sha(NOTEBOOK),
        "original_simulator_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "simulator_sha256": hashlib.sha256(members["src/fedmrl.py"]).hexdigest(),
        "changes": ["Portable paths", "Explicit seed provenance", "Separate seed-1042 suite directory"],
    }, indent=2) + "\n").encode()
    for name in ("FedMRL_method_and_implementation.md", "FedMRL_DAGSNet_implementation.md", "FedMRL_EXLSTM_implementation.md"):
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
