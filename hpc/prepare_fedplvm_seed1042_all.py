"""Build the separate FedPLVM seed-1042 release from notebook and verified infrastructure."""
import hashlib
import json
from pathlib import Path
import zipfile

from hpc.build import ROOT, HELPER, PORTABLE_ARGS, read_notebook, sha

NAME = "FedPLVM_seed1042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASES = PACKAGE.parent / "releases"
BASE = RELEASES / "FedNH_seed1042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/FedPLVM.ipynb"


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before!r}")
    return source.replace(before, after)


def simulator(source):
    result = replace_once(source, "    return parser.parse_args()\n", PORTABLE_ARGS + "    return parser.parse_args()\n")
    result = replace_once(result, "def main():\n", HELPER + "def main():\n")
    result = replace_once(result, "    tr_file, te_file, part_dir, out_dir = resolve_paths(args.dataset, args.clients)\n",
                          "    tr_file, te_file, part_dir, out_dir = _portable_paths(args)\n")
    result = replace_once(result, '            "round": r,\n            "method": "FedPLVM",',
                          '            "round": r,\n            "seed": seed,\n            "method": "FedPLVM",')
    return replace_once(result, '                "num_clients": args.clients,\n',
                        '                "num_clients": args.clients,\n                "seed": args.seed,\n')


def runner(source):
    source = source.replace("FedNH/DAGSNet", "FedPLVM").replace("FedNH", "FedPLVM").replace("fednh", "fedplvm")
    source = replace_once(source, "local_epochs=1, lr=0.01, scale_s=30.0, rho=0.9,\n        momentum=0.9, weight_decay=1e-5, lr_decay=0.99,",
                          "local_epochs=1, lr=0.001, alpha_sparsity=0.25, tau=0.07, lamb=100.0,")
    source = replace_once(source, "'--scale_s','30.0','--rho','0.9','--head_init','orthogonal',\n            '--momentum','0.9','--weight_decay','0.00001','--lr_decay','0.99',",
                          "'--alpha_sparsity','0.25','--tau','0.07','--lamb','100.0',")
    start = source.index('        prototypes = state["prototypes_W"]')
    end = source.index("\n\ndef main():", start)
    return source[:start] + '''        if state["seed"] != config["seed"] or len(state["class_names"]) != n:
            raise ValueError("Checkpoint seed or labels differ from the case")

    if config["model"] == "DAGSNet":
        packed_name = f"classifier_int8_round_{config['rounds']:02d}.pt"
        packed = torch.load(directory / packed_name, map_location="cpu", weights_only=True)
        if packed["configuration"] != state["classifier_extension"]:
            raise ValueError("Packed classifier configuration differs from the FP32 checkpoint")
        for name, value in packed["model_state_dict"].items():
            if isinstance(value, dict):
                if value["int8"].dtype != torch.int8 or not torch.isfinite(value["scale"]).all():
                    raise ValueError(f"Invalid packed weight: {name}")
            elif not torch.equal(value, weights[name]):
                raise ValueError(f"Packed classifier tensor differs from the final round: {name}")
''' + source[end:]


def main():
    if sha(BASE) != BASE.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Infrastructure source archive checksum differs")
    with zipfile.ZipFile(BASE) as previous:
        allowed = ("tools/manage.py", "tools/audit_inputs.py", "private.env.sh", "requirements.txt",
                   "requirements-torch.txt", "check_environment.py", "backup_to_laptop.sh", "submit.sh",
                   "suite_seed1042.py", "jobs/run.sbatch", "scenarios.json", "provenance/environment_versions.json",
                   "run_case.py")
        members = {name: previous.read(f"FedNH_seed1042_all/{name}") for name in allowed}
        for path in previous.namelist():
            name = path.split("/", 1)[1]
            if name.startswith("data/"):
                content = previous.read(path)
                if hashlib.sha256(content).hexdigest() != sha(ROOT / "Data_Clients" / name[5:]):
                    raise ValueError(f"Canonical data differ: {name}")
                members[name] = content

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/fedplvm.py"] = simulator(original).encode()
    members["src/export_reports.py"] = cells[1].split("\n", 1)[1].encode()
    members["run_case.py"] = runner(members["run_case.py"].decode()).encode()
    scenario = json.loads(members["scenarios.json"])
    scenario["method"] = "FedPLVM"
    members["scenarios.json"] = (json.dumps(scenario, indent=2) + "\n").encode()
    for name in ("suite_seed1042.py", "jobs/run.sbatch", "submit.sh", "backup_to_laptop.sh"):
        source = (members[name].decode().replace("FedNH_seed1042_all", NAME)
                  .replace("FedNH", "FedPLVM").replace("fednh", "fedplvm"))
        if name == "suite_seed1042.py":
            source = replace_once(source, "benchmark_eligible=True, lr=0.01)", "benchmark_eligible=True, lr=0.001)")
        if name == "jobs/run.sbatch":
            source = source.replace("16G", "32G")
        members[name] = source.encode()
    members["provenance/source_build.json"] = (json.dumps({
        "method": "FedPLVM", "seed": 1042, "notebook_sha256": sha(NOTEBOOK),
        "simulator_source_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "generated_sha256": hashlib.sha256(members["src/fedplvm.py"]).hexdigest(),
        "exporter_sha256": hashlib.sha256(members["src/export_reports.py"]).hexdigest(),
        "changes": ["Explicit standalone input/output paths", "Add seed to JSON summaries and round checkpoints"],
    }, indent=2) + "\n").encode()
    report = "FedPLVM_DAGSNet_implementation.md"
    members[f"provenance/{report}"] = (ROOT / "reports/audits" / report).read_bytes()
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
        assert archive.testzip() is None
    release.with_suffix(".zip.sha256").write_text(f"{sha(release)}  {release.name}\n", encoding="ascii", newline="\n")
    print(release, len(entries))


if __name__ == "__main__":
    main()
