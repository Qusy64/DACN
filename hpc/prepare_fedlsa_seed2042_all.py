"""Build the standalone FedLSA seed-2042 workstation release."""
import hashlib
import json
import zipfile

from hpc.build import HELPER, PORTABLE_ARGS, ROOT, read_notebook, sha
from hpc.prepare_fedcd_seed2042_all import replace_once

METHOD = "FedLSA"
NAME = "FedLSA_seed2042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASE = PACKAGE.parent / "releases" / f"{NAME}.zip"
TEMPLATE = RELEASE.parent / "CAFedCL_seed2042_all.zip"
DATA_TEMPLATE = RELEASE.parent / "MPFedCL_seed1042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/FedLSA.ipynb"
DATA = ROOT / "Data_Clients"
METHOD_SETTINGS = "lambda_reg=0.5, separation_alpha=0.1, tau=0.1, server_epochs=100, server_lr=0.01"
TEMPLATE_SETTINGS = "tau=0.5, beta=0.5, margin=1.0, lambda_cl=1.0"

SIMULATOR_EDITS = (
    ("def main():\n", HELPER + "def main():\n"),
    ("    args = parser.parse_args()\n", PORTABLE_ARGS + "    args = parser.parse_args()\n"),
    (" = resolve_paths(args.dataset, num_clients=args.clients)\n"
     '    out_dir = out_dir.parents[1] / f"seed_{args.seed}" / out_dir.parent.name / out_dir.name\n',
     " = _portable_paths(args)\n"
     '    if args.output_dir is None:\n'
     '        out_dir = out_dir.parents[1] / f"seed_{args.seed}" / out_dir.parent.name / out_dir.name\n'),
    ('            packed["classifier_adapter"] = copy.deepcopy(DAGSNET_FEDLSA_ADAPTER)\n',
     '            packed["classifier_adapter"] = copy.deepcopy(DAGSNET_FEDLSA_ADAPTER)\n'
     '            packed.update(seed=seed, round=r)\n'),
)


def simulator(source):
    for before, after in SIMULATOR_EDITS:
        source = replace_once(source, before, after)
    return source


def runner(source):
    start = source.index('        prototypes = state["global_prototypes"]\n')
    end = source.index('\n\ndef main():', start)
    source = source[:start] + '''        anchors = state["anchors"]
        if (anchors.shape != (n, 128) or not torch.isfinite(anchors).all()
                or not torch.allclose(anchors.norm(dim=1), torch.ones(n), atol=1e-5, rtol=0)):
            raise ValueError("Invalid FedLSA semantic anchors")

    if config["model"] == "DAGSNet":
        packed = torch.load(directory / f"classifier_int8_round_{config['rounds']:02d}.pt",
                            map_location="cpu", weights_only=True)
        classifier = state["classifier_extension"]
        adapter = state["classifier_adapter"]
        if (packed["seed"] != config["seed"] or packed["round"] != config["rounds"]
                or packed["configuration"] != classifier or packed["classifier_adapter"] != adapter
                or read_json(directory / "classifier_config.json") != {"classifier": classifier, "adapter": adapter}
                or record["classifier_extension"] != classifier or record["classifier_adapter"] != adapter
                or packed["model_state_dict"].keys() != weights.keys()
                or not any(isinstance(value, dict) and value["int8"].dtype == torch.int8
                           for value in packed["model_state_dict"].values())):
            raise ValueError("Invalid final DAGSNet packed classifier or FedLSA adapter")
''' + source[end:]
    changes = (
        ("'weighted_f1','mcc','loss','train_loss','elapsed_s'",
         "'weighted_f1','micro_precision','micro_recall','micro_f1','mcc','loss','train_loss','elapsed_s'"),
        (TEMPLATE_SETTINGS, METHOD_SETTINGS),
        ("data/'federated_partitions_proxy'/a.dataset", "data/'federated_partitions'/a.dataset"),
        ("            '--window_size','16','--test_stride','1',\n",
         "            '--window_size','16','--test_stride','1',\n"
         "            '--lambda_reg',str(config['lambda_reg']),'--alpha',str(config['separation_alpha']),\n"
         "            '--tau',str(config['tau']),'--server_epochs',str(config['server_epochs']),\n"
         "            '--server_lr',str(config['server_lr']),\n"),
        ('    for sheet in book.worksheets:\n        sheet["A2"] = f\'{sheet["A2"].value} | Seed {seed}\'\n',
         '    overall = book["Overall"]\n    overall["A2"] = f\'{overall["A2"].value} | Seed {seed}\'\n'),
    )
    for before, after in changes:
        source = replace_once(source, before, after)
    return source.replace("global_model_and_prototypes_each_round", "global_model_and_anchors_each_round")


def coordinator(source):
    source = replace_once(source, TEMPLATE_SETTINGS, METHOD_SETTINGS)
    return replace_once(source,
        '        for sheet in book.worksheets:\n            sheet["A2"] = f\'{sheet["A2"].value} | Seed 2042\'\n',
        '        overall = book["Overall"]\n        overall["A2"] = f\'{overall["A2"].value} | Seed 2042\'\n')


def main():
    for template in (TEMPLATE, DATA_TEMPLATE):
        if sha(template) != template.with_suffix(".zip.sha256").read_text().split()[0]:
            raise ValueError(f"Archive checksum differs: {template.name}")
    common = ("tools/manage.py", "requirements.txt", "requirements-torch.txt", "private.env.sh",
              "provenance/environment_versions.json", "check_environment.py")
    portable = ("submit.sh", "suite_seed2042.py", "jobs/run.sbatch", "scenarios.json", "backup_to_laptop.sh", "run_case.py")
    with zipfile.ZipFile(TEMPLATE) as archive:
        prefix = TEMPLATE.stem + "/"
        members = {name: archive.read(prefix + name) for name in common}
        for name in portable:
            source = archive.read(prefix + name).decode()
            members[name] = source.replace("CAFedCL", METHOD).replace("cafedcl", "fedlsa").encode()
    with zipfile.ZipFile(DATA_TEMPLATE) as archive:
        prefix = DATA_TEMPLATE.stem + "/"
        members["tools/audit_inputs.py"] = archive.read(prefix + "tools/audit_inputs.py")
        inputs = [path for path in archive.namelist() if path.startswith(prefix + "data/")]
        if len(inputs) != 16:
            raise ValueError("Expected four CSVs and twelve canonical client maps")
        for path in inputs:
            name = path.removeprefix(prefix)
            content = archive.read(path)
            if hashlib.sha256(content).hexdigest() != sha(DATA / name.removeprefix("data/")):
                raise ValueError(f"Canonical input differs: {name}")
            members[name] = content

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/fedlsa.py"] = simulator(original).encode()
    members["src/export_reports.py"] = cells[1].split("\n", 1)[1].encode()
    members["run_case.py"] = runner(members["run_case.py"].decode()).encode()
    members["suite_seed2042.py"] = coordinator(members["suite_seed2042.py"].decode()).encode()
    members["provenance/source_build.json"] = (json.dumps(dict(method=METHOD, seed=2042,
        notebook_sha256=sha(NOTEBOOK), original_simulator_sha256=hashlib.sha256(original.encode()).hexdigest(),
        simulator_sha256=hashlib.sha256(members["src/fedlsa.py"]).hexdigest(),
        changes=["Explicit workstation input/output paths", "Seed and round fields in the packed DAGSNet artifact"]),
        indent=2) + "\n").encode()
    for doc in ("FedLSA_DAGSNet_implementation.md", "FedLSA_EXLSTM_implementation.md"):
        members[f"provenance/{doc}"] = (ROOT / "reports/audits" / doc).read_bytes()
    members["README.md"] = (PACKAGE / "README.md").read_text(encoding="utf-8").encode()

    for name, body in members.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    entries = [dict(path=name, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
               for name, body in sorted(members.items()) if name != "private.env.sh"]
    members["PACKAGE_MANIFEST.json"] = (json.dumps(dict(campaign=NAME, files=entries), indent=2) + "\n").encode()
    with zipfile.ZipFile(RELEASE, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, body in sorted(members.items()):
            output = PACKAGE / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(body)
            archive.writestr(f"{NAME}/{name}", body)
    with zipfile.ZipFile(RELEASE) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt release ZIP")
    RELEASE.with_suffix(".zip.sha256").write_text(f"{sha(RELEASE)}  {RELEASE.name}\n", encoding="ascii", newline="\n")
    print(RELEASE, len(entries))


if __name__ == "__main__":
    main()
