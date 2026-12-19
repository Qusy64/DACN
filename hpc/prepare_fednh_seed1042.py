"""Assemble the FedNH seed-1042 workstation release from canonical inputs."""
import itertools
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from hpc.build import ROOT, build, sha

PACKAGE = ROOT / "workstation/FedNH_seed1042"
INFRA = ROOT / "workstation/FedMRL_DAGSNet_seed42"
MODELS = {"StandardMLP": 36, "Standard1DCNN": 36, "StandardGRU": 36,
          "LightweightBERT": 72, "EXLSTM": 48, "DAGSNet": 72}
DATASETS = {"ciciov": 10, "trustiov": 30}
ALPHAS = ("0.5", "0.1", "0.01")


def write(relative, value):
    target = PACKAGE / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8", newline="\n")


def prepare():
    with tempfile.TemporaryDirectory(dir=ROOT / "scratch") as temp:
        built = build("FedNH", destination=temp)
        source = (built / "simulator.py").read_text(encoding="utf-8")
        point = '                    "num_clients": args.clients,\n'
        assert source.count(point) == 1
        source = source.replace(point, point + '                    "seed": args.seed,\n')
        write("src/fednh.py", source)
        write("src/export_reports.py", (built / "export_reports.py").read_text(encoding="utf-8"))
        provenance = json.loads((built / "build.json").read_bytes())
        provenance["generated_sha256"] = sha(PACKAGE / "src/fednh.py")
        provenance["generation"] += "; per-split summary seed metadata"
        write("provenance/source_build.json", json.dumps(provenance, indent=2) + "\n")
    files = ["tools/manage.py", "tools/audit_inputs.py", "private.env.sh",
             "requirements.txt", "requirements-torch.txt", "check_environment.py",
             "provenance/environment_versions.json", "backup_to_laptop.sh"]
    for name in files:
        source = (INFRA / name).read_text(encoding="utf-8")
        if name == "backup_to_laptop.sh":
            source = source.replace(INFRA.name, PACKAGE.name).replace("suite_seed42_", "suite_seed1042_")
        write(name, source)
    prefix = {"ciciov": "ciciov2024", "trustiov": "trust_iov"}
    inputs = [f"processed/{prefix[ds]}_{split}.csv" for ds in DATASETS for split in ("train", "test")]
    suite = []
    for ds, k, alpha in itertools.product(DATASETS, (10, 100), ALPHAS):
        inputs.append(f"federated_partitions/{ds}/k{k}/client_indices_dirichlet_alpha_{alpha}.json")
        for model in MODELS:
            suite.append(dict(id=f"{ds}_k{k}_alpha_{alpha}", dataset=ds, clients=k, alpha=alpha,
                              rounds=DATASETS[ds], model=model, batch_size=64 if model == "DAGSNet" else 512,
                              seed=1042))
    for item in inputs:
        target = PACKAGE / "data" / item
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "Data_Clients" / item, target)
    write("scenarios.json", json.dumps(dict(seed=1042, method="FedNH", wall_hours=MODELS, scenarios=suite), indent=2) + "\n")
    write("provenance/FedNH_DAGSNet_implementation.md",
          (ROOT / "reports/audits/FedNH_DAGSNet_implementation.md").read_text(encoding="utf-8"))


def seal():
    files = [p for p in sorted(PACKAGE.rglob("*")) if p.is_file()
             and p.relative_to(PACKAGE).parts[0] not in {"runs", "control", "receipts"}
             and "__pycache__" not in p.parts and p.name not in {"PACKAGE_MANIFEST.json", "private.env.sh"}]
    entries = [dict(path=p.relative_to(PACKAGE).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in files]
    write("PACKAGE_MANIFEST.json", json.dumps(dict(campaign=PACKAGE.name, files=entries), indent=2) + "\n")
    release = PACKAGE.parent / "releases" / f"{PACKAGE.name}.zip"
    with zipfile.ZipFile(release, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for p in files + [PACKAGE / "PACKAGE_MANIFEST.json", PACKAGE / "private.env.sh"]:
            archive.write(p, f"{PACKAGE.name}/{p.relative_to(PACKAGE).as_posix()}")
    with zipfile.ZipFile(release) as archive:
        assert archive.testzip() is None
    release.with_suffix(".zip.sha256").write_text(f"{sha(release)}  {release.name}\n", encoding="ascii")
    print(release, len(entries))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal-only", action="store_true")
    if parser.parse_args().seal_only:
        seal()
    else:
        prepare()
