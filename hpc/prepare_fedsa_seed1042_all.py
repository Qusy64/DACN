"""Build the FedSA seed-1042 workstation release from the canonical notebook."""
import hashlib
import json
import zipfile

from hpc.build import HELPER, PORTABLE_ARGS, ROOT, read_notebook, sha
from hpc.prepare_fedtgp_seed1042_all import replace_once

NAME = "FedSA_seed1042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASES = PACKAGE.parent / "releases"
INFRASTRUCTURE = RELEASES / "FedTGP_seed1042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/FedSA.ipynb"


def simulator(source):
    result = replace_once(source, "    args = parser.parse_args()\n", PORTABLE_ARGS + "    args = parser.parse_args()\n")
    result = replace_once(result, "def main():\n", HELPER + "def main():\n")
    result = replace_once(result, " = resolve_paths(args.dataset, num_clients=args.clients)\n", " = _portable_paths(args)\n")
    result = replace_once(result, '            "round": r,\n            "method": "FedSA",',
                          '            "round": r,\n            "seed": seed,\n            "method": "FedSA",')
    result = replace_once(result, '            "round": rounds, "method": "FedSA", "model_name": model_name,',
                          '            "round": rounds, "method": "FedSA", "model_name": model_name, "seed": seed,')
    result = replace_once(result, '                "num_clients": args.clients,\n',
                          '                "num_clients": args.clients,\n                "seed": args.seed,\n')
    return replace_once(result, "            if all(m in existing for m in args.modes):\n",
                        '            if all(m in existing and existing[m].get("seed") == args.seed for m in args.modes):\n')


def runner(source):
    result = source.replace("FedSA/LightweightBERT seed42", "FedSA seed1042")
    result = replace_once(result, "def export(records,dataset,destination):", "def export(records,dataset,destination,model):")
    result = replace_once(result, "{'LightweightBERT':records}", "{model:records}")
    result = replace_once(result, "model='LightweightBERT',num_clients=config['clients']",
                          "model=config['model'],num_clients=config['clients'],seed=config['seed']")
    result = replace_once(result, "directory=output/'checkpoints/LightweightBERT'/",
                          "directory=output/'checkpoints'/config['model']/")
    result = replace_once(result, "    for r,metrics in enumerate(history,1):",
                          """    identifiers = dict(method='FedSA', model_name=config['model'], dataset=config['dataset'],
                       mode=config['mode'], num_clients=config['clients'], seed=config['seed'])
    for r,metrics in enumerate(history,1):""")
    result = replace_once(result, "if state['round']!=r or state['eval_metrics']!=metrics or state['model_state_client_id']!=0:",
                          """if (state['round'] != r or state['eval_metrics'] != metrics or state['model_state_client_id'] != 0
                or any(state[k] != v for k, v in identifiers.items()) or len(state['class_names']) != n):""")
    result = result.replace("weights_only=False", "weights_only=True")
    result = replace_once(result, "\n\ndef main():\n",
                          """
    if config['model'] == 'DAGSNet':
        fleet = torch.load(directory / 'final_dagsnet_int8.pt', map_location='cpu', weights_only=True)
        if (fleet['round'] != config['rounds'] or fleet['class_names'] != state['class_names']
                or any(fleet[k] != v for k, v in identifiers.items())
                or fleet['eval_metrics'] != history[-1] or not torch.equal(fleet['anchors'], state['anchors'])
                or set(fleet['client_models']) != set(range(config['clients']))):
            raise ValueError('Incomplete or mismatched final DAGSNet fleet')


def main():
""")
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
    result = replace_once(result, "config=dict(method='FedSA',model='LightweightBERT',dataset=a.dataset,",
                          "config=dict(method='FedSA',model=a.model,dataset=a.dataset,")
    result = replace_once(result, "rounds=rounds,batch_size=512,seed=42,device=a.device,",
                          "rounds=rounds,batch_size=scenario['batch_size'],seed=scenario['seed'],device=a.device,")
    result = replace_once(result, "checkpoint_scope='client0_and_anchors_not_full_fleet_resume'",
                          """checkpoint_scope=('client0_and_anchors_each_round_and_final_int8_fleet'
                              if a.model == 'DAGSNet' else 'client0_and_anchors_each_round')""")
    result = replace_once(result, "'--model','LightweightBERT'", "'--model',a.model")
    result = replace_once(result, "'--batch_size','512'", "'--batch_size',str(config['batch_size'])")
    result = replace_once(result, "'--seed','42'", "'--seed',str(config['seed'])")
    result = replace_once(result, "        records=read_json(output/f'fedsa_benchmark_results_lightweightbert_k{a.clients}.json')",
                          """        if a.model == 'DAGSNet':
            output = output / 'dagsnet_compact_v2'
        records=read_json(output/f'fedsa_benchmark_results_{a.model.lower()}_k{a.clients}.json')""")
    result = replace_once(result, "export(records,a.dataset,reports)", "export(records,a.dataset,reports,a.model)")
    return replace_once(result, "peak_reserved_bytes=torch.cuda.max_memory_reserved()))",
                        "peak_reserved_bytes=torch.cuda.max_memory_reserved(),\n"
                        "                       total_bytes=torch.cuda.get_device_properties(0).total_memory))")


def coordinator(source):
    result = source.replace("FedTGP", "FedSA").replace("fedtgp", "fedsa")
    result = replace_once(result, '            output = directory / "runs" / c["id"] / "results"\n',
                          '            output = directory / "runs" / c["id"] / "results"\n'
                          '            if c["model"] == "DAGSNet":\n'
                          '                output = output / "dagsnet_compact_v2"\n')
    return replace_once(result, "benchmark_eligible=True, lr=c['local_lr'])",
                        "benchmark_eligible=True, lr=0.001)")


def main():
    if sha(INFRASTRUCTURE) != INFRASTRUCTURE.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Infrastructure archive checksum differs")
    with zipfile.ZipFile(INFRASTRUCTURE) as previous:
        common = ("tools/manage.py", "tools/audit_inputs.py", "private.env.sh", "requirements.txt",
                  "requirements-torch.txt", "check_environment.py", "submit.sh", "suite_seed1042.py",
                  "jobs/run.sbatch", "scenarios.json", "provenance/environment_versions.json",
                  "backup_to_laptop.sh")
        members = {name: previous.read(f"FedTGP_seed1042_all/{name}") for name in common}
        for path in previous.namelist():
            name = path.split("/", 1)[1]
            if name.startswith("data/"):
                content = previous.read(path)
                if hashlib.sha256(content).hexdigest() != sha(ROOT / "Data_Clients" / name[5:]):
                    raise ValueError(f"Canonical data differ: {name}")
                members[name] = content

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/fedsa.py"] = simulator(original).encode()
    members["src/export_reports.py"] = cells[1].split("\n", 1)[1].encode()
    prior_runner = ROOT / "workstation/FedSA_LightweightBERT_seed42/run_case.py"
    members["run_case.py"] = runner(prior_runner.read_text(encoding="utf-8")).encode()
    scenarios = json.loads(members["scenarios.json"])
    scenarios["method"] = "FedSA"
    for c in scenarios["scenarios"]:
        del c["local_lr"]
    members["scenarios.json"] = (json.dumps(scenarios, indent=2) + "\n").encode()
    members["suite_seed1042.py"] = coordinator(members["suite_seed1042.py"].decode()).encode()
    for name in ("submit.sh", "jobs/run.sbatch", "backup_to_laptop.sh"):
        members[name] = members[name].decode().replace("FedTGP", "FedSA").replace("fedtgp", "fedsa").encode()
    members["provenance/source_build.json"] = (json.dumps({
        "method": "FedSA", "seed": 1042, "notebook_sha256": sha(NOTEBOOK),
        "original_simulator_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "simulator_sha256": hashlib.sha256(members["src/fedsa.py"]).hexdigest(),
        "changes": ["Portable paths", "Explicit seed provenance", "Require a matching seed on cache hits"],
    }, indent=2) + "\n").encode()
    for name in ("FedSA_DAGSNet_implementation.md", "FedSA_EXLSTM_implementation.md"):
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
