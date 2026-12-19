"""Package the existing MP-FedCL notebook for the seed-1042 workstation suite."""
import hashlib
import json
import zipfile

from hpc.build import HELPER, PORTABLE_ARGS, ROOT, read_notebook, sha

METHOD = "MP-FedCL"
NAME = "MPFedCL_seed1042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASE = PACKAGE.parent / "releases" / f"{NAME}.zip"
TEMPLATE = RELEASE.parent / "TFL_seed1042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/MP-FedCL.ipynb"


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before!r}")
    return source.replace(before, after)


SIMULATOR_EDITS = (
    ("def main():\n", HELPER + "def main():\n"),
    ("    args = parser.parse_args()\n", PORTABLE_ARGS + "    args = parser.parse_args()\n"),
    (" = resolve_paths(args.dataset, num_clients=args.clients)\n", " = _portable_paths(args)\n"),
    ('            "round": r,\n', '            "round": r,\n            "seed": seed,\n'),
    ('                "num_clients": args.clients,\n',
     '                "num_clients": args.clients,\n                "seed": args.seed,\n'),
)


def simulator(source):
    for before, after in SIMULATOR_EDITS:
        source = replace_once(source, before, after)
    return source


def runner(source):
    source = source.replace("TFL", METHOD).replace("tfl_cnn", "mpfedcl")
    start = source.index('    method_config = read_json(directory / "method_config.json")')
    end = source.index('\n\ndef main():', start)
    source = source[:start] + '''    if record["final_macro_f1"] != history[-1]["macro_f1"]:
        raise ValueError("Final macro-F1 differs from the saved trajectory")

    for r, metrics in enumerate(history, 1):
        state = torch.load(directory / f"round_{r:02d}.pt", map_location="cpu", weights_only=True)
        if (state["round"] != r or state["eval_metrics"] != metrics
                or any(state[k] != v for k, v in identifiers.items())
                or state["class_names"] != list(metrics["per_class"])):
            raise ValueError("Checkpoint metadata, labels or metrics differ from the case")
        weights = state["model_state_dict"]
        if not weights or not all(torch.isfinite(t).all() for t in weights.values()):
            raise ValueError("Invalid global model")
        pool = state["global_pool"]
        if not pool or any(type(c) is not int or c not in range(n)
                           or p.shape != (config["clients"] * config["num_clusters"], 128)
                           or not torch.isfinite(p).all() for c, p in pool.items()):
            raise ValueError("Invalid class-grouped global prototype pool")

    if config["model"] == "DAGSNet":
        packed = torch.load(directory / f"classifier_int8_round_{config['rounds']:02d}.pt",
                            map_location="cpu", weights_only=True)
        if (packed["configuration"] != state["classifier_extension"]
                or read_json(directory / "classifier_config.json") != state["classifier_extension"]
                or packed["model_state_dict"].keys() != weights.keys()
                or not any(isinstance(value, dict) and value["int8"].dtype == torch.int8
                           for value in packed["model_state_dict"].values())):
            raise ValueError("Invalid final DAGSNet packed classifier")
''' + source[end:]
    source = replace_once(source, "local_epochs=1, lr=0.005,",
                          "local_epochs=1, lr=0.001, num_clusters=3, tau=0.07, kmeans_random_state=42,")
    source = replace_once(source, "            '--window_size','16','--test_stride','1',\n",
                          "            '--window_size','16','--test_stride','1',\n"
                          "            '--num_clusters',str(config['num_clusters']),'--tau',str(config['tau']),\n")
    source = replace_once(source, "evaluation_scope='shared_global_model'",
                          "evaluation_scope='global_model_and_prototype_pool_on_shared_test_set'")
    source = replace_once(source,
                          "'global_model_each_round_and_final_int8_model'\n"
                          "                              if a.model == 'DAGSNet' else 'global_model_each_round'",
                          "'global_model_and_pool_each_round_plus_final_int8_classifier'\n"
                          "                              if a.model == 'DAGSNet' else 'global_model_and_pool_each_round'")
    return source


def main():
    expected_hash = TEMPLATE.with_suffix(".zip.sha256").read_text().split()[0]
    if sha(TEMPLATE) != expected_hash:
        raise ValueError("Workstation infrastructure archive checksum differs")
    common = ("tools/manage.py", "tools/audit_inputs.py", "private.env.sh", "requirements.txt",
              "requirements-torch.txt", "check_environment.py", "submit.sh", "suite_seed1042.py",
              "jobs/run.sbatch", "scenarios.json", "provenance/environment_versions.json",
              "backup_to_laptop.sh", "run_case.py")
    with zipfile.ZipFile(TEMPLATE) as archive:
        members = {name: archive.read(f"TFL_seed1042_all/{name}") for name in common}
        for path in archive.namelist():
            relative = path.split("/", 1)[1]
            if relative.startswith("data/"):
                content = archive.read(path)
                if hashlib.sha256(content).hexdigest() != sha(ROOT / "Data_Clients" / relative[5:]):
                    raise ValueError(f"Canonical input mismatch: {relative}")
                members[relative] = content

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/mpfedcl.py"] = simulator(original).encode()
    members["src/export_reports.py"] = cells[1].split("\n", 1)[1].encode()
    members["run_case.py"] = runner(members["run_case.py"].decode()).encode()
    scenarios = json.loads(members["scenarios.json"])
    scenarios["method"] = METHOD
    members["scenarios.json"] = (json.dumps(scenarios, indent=2) + "\n").encode()
    suite = members["suite_seed1042.py"].decode().replace("TFL", METHOD).replace("tfl_cnn", "mpfedcl")
    suite = replace_once(suite, "return selected, 48", "return selected, 72")
    suite = replace_once(suite, "benchmark_eligible=True, lr=0.005)",
                         "benchmark_eligible=True, lr=0.001, num_clusters=3, tau=0.07, kmeans_random_state=42)")
    members["suite_seed1042.py"] = suite.encode()
    members["submit.sh"] = members["submit.sh"].decode().replace("TFL", METHOD).replace("max 48h", "max 72h").encode()
    job = replace_once(members["jobs/run.sbatch"].decode(), "tfl_s1042", "mpfedcl_s1042")
    job = replace_once(job, 'export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"\n',
                       'export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"\n'
                       'export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"\n')
    members["jobs/run.sbatch"] = job.encode()
    members["backup_to_laptop.sh"] = members["backup_to_laptop.sh"].replace(b"TFL_seed1042_all", NAME.encode())
    members["provenance/source_build.json"] = (json.dumps({
        "method": METHOD, "seed": 1042, "kmeans_random_state": 42,
        "notebook_sha256": sha(NOTEBOOK),
        "original_simulator_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "simulator_sha256": hashlib.sha256(members["src/mpfedcl.py"]).hexdigest(),
        "changes": ["Portable paths", "Explicit seed metadata", "Separate seed-1042 suite directory"],
    }, indent=2) + "\n").encode()
    for name in ("MP-FedCL_LightweightBERT_review.md", "MP-FedCL_EXLSTM_implementation.md",
                 "MP-FedCL_DAGSNet_implementation.md"):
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
            file = PACKAGE / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(body)
            archive.writestr(f"{NAME}/{name}", body)
    with zipfile.ZipFile(RELEASE) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt release ZIP")
    RELEASE.with_suffix(".zip.sha256").write_text(
        f"{sha(RELEASE)}  {RELEASE.name}\n", encoding="ascii", newline="\n")
    print(RELEASE, len(entries))


if __name__ == "__main__":
    main()
