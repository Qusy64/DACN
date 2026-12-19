"""Package the existing CAFedCL notebook and its canonical inputs for Slurm."""
import hashlib
import json
import zipfile

from hpc.build import ROOT, read_notebook, sha
from hpc.prepare_fedcd_seed2042_all import SIMULATOR_EDITS as PORTABLE_EDITS, replace_once

METHOD = "CAFedCL"
NAME = "CAFedCL_seed2042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASE = PACKAGE.parent / "releases" / f"{NAME}.zip"
TEMPLATE = RELEASE.parent / "FedCD_seed2042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/CAFedCL.ipynb"
DATA = ROOT / "Data_Clients"

SIMULATOR_EDITS = tuple((before.replace("FedCD", METHOD), after.replace("FedCD", METHOD))
                        for before, after in PORTABLE_EDITS)
METHOD_SETTINGS = "tau=0.5, beta=0.5, margin=1.0, lambda_cl=1.0"


def simulator(source):
    for before, after in SIMULATOR_EDITS:
        source = replace_once(source, before, after)
    return source


def runner(source):
    start = source.index('        fusion = state["fusion_gmm_state_dict"]\n')
    end = source.index('\n    if config["model"] == "DAGSNet":', start)
    source = source[:start] + '''        prototypes = state["global_prototypes"]
        if prototypes.shape != (n, 128) or not torch.isfinite(prototypes).all():
            raise ValueError("Invalid CAFedCL global prototypes")
''' + source[end:]
    changes = (
        ("'loss','train_loss','distill_loss','elapsed_s'", "'loss','train_loss','elapsed_s'"),
        ("distill_steps=15, gmm_components=3, lambda_mmd=0.1, tau=2.0", METHOD_SETTINGS),
        ('''        inputs=[train,test,partitions/f"client_indices_{config['mode']}.json",
                partitions/f"proxy_indices_{config['mode']}.json"]
''', '''        inputs=[train,test,partitions/f"client_indices_{config['mode']}.json"]
'''),
    )
    for before, after in changes:
        source = replace_once(source, before, after)
    return source.replace("global_model_and_fusion_gmm_each_round", "global_model_and_prototypes_each_round")


def main():
    if sha(TEMPLATE) != TEMPLATE.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Workstation infrastructure archive checksum differs")
    common = ("tools/manage.py", "tools/audit_inputs.py", "requirements.txt", "requirements-torch.txt",
              "private.env.sh", "provenance/environment_versions.json", "check_environment.py")
    portable = ("submit.sh", "suite_seed2042.py", "jobs/run.sbatch", "scenarios.json", "backup_to_laptop.sh", "run_case.py")
    with zipfile.ZipFile(TEMPLATE) as archive:
        prefix = TEMPLATE.stem + "/"
        members = {name: archive.read(prefix + name) for name in common}
        for name in portable:
            body = archive.read(prefix + name).decode()
            members[name] = body.replace("FedCD", METHOD).replace("fedcd", "cafedcl").encode()
        inputs = [p for p in archive.namelist() if p.startswith(prefix + "data/")]
        if len(inputs) != 28:
            raise ValueError("Expected four CSVs and 12 client/holdout map pairs")
        for path in inputs:
            name = path.removeprefix(prefix)
            content = archive.read(path)
            if hashlib.sha256(content).hexdigest() != sha(DATA / name.removeprefix("data/")):
                raise ValueError(f"Canonical input differs: {name}")
            members[name] = content

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/cafedcl.py"] = simulator(original).encode()
    members["src/export_reports.py"] = cells[1].split("\n", 1)[1].encode()
    members["run_case.py"] = runner(members["run_case.py"].decode()).encode()
    members["suite_seed2042.py"] = replace_once(members["suite_seed2042.py"].decode(),
        "distill_steps=15, gmm_components=3, lambda_mmd=0.1, tau=2.0", METHOD_SETTINGS).encode()
    members["provenance/source_build.json"] = (json.dumps(dict(method=METHOD, seed=2042,
        notebook_sha256=sha(NOTEBOOK), original_simulator_sha256=hashlib.sha256(original.encode()).hexdigest(),
        simulator_sha256=hashlib.sha256(members["src/cafedcl.py"]).hexdigest(),
        changes=["Explicit workstation input/output paths", "Method label in every checkpoint"],
        partitions="Canonical proxy-directory client maps; accompanying holdout indices are used by the input audit"),
        indent=2) + "\n").encode()
    name = "CAFedCL_DAGSNet_implementation.md"
    members[f"provenance/{name}"] = (ROOT / "reports/audits" / name).read_bytes()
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
