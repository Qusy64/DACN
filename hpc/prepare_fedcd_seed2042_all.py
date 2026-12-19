"""Build the FedCD workstation suite from the existing notebook and proxy maps."""
import hashlib
import json
import zipfile

from hpc.build import HELPER, PORTABLE_ARGS, ROOT, read_notebook, sha

NAME = "FedCD_seed2042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASE = PACKAGE.parent / "releases" / f"{NAME}.zip"
TEMPLATE = RELEASE.parent / "MPFedCL_seed1042_all.zip"
NOTEBOOK = ROOT / "federated_train_src/Src/FedCD.ipynb"
DATA = ROOT / "Data_Clients"
HELPER = HELPER.replace("num_clients=args.clients", "args.clients")


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before!r}")
    return source.replace(before, after)


SIMULATOR_EDITS = (
    ("def main():\n", HELPER + "def main():\n"),
    ("    args = parser.parse_args()\n", PORTABLE_ARGS + "    args = parser.parse_args()\n"),
    (" = resolve_paths(args.dataset, args.clients)\n"
     '    out_dir = out_dir.parents[1] / f"seed_{args.seed}" / args.dataset / f"k{args.clients}"\n',
     " = _portable_paths(args)\n"
     '    if args.output_dir is None:\n'
     '        out_dir = out_dir.parents[1] / f"seed_{args.seed}" / args.dataset / f"k{args.clients}"\n'),
    ('            "seed": seed,\n', '            "seed": seed,\n            "method": "FedCD",\n'),
    ('**({"method": "FedCD", "classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if model_name',
     '**({"classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if model_name'),
)


def simulator(source):
    for before, after in SIMULATOR_EDITS:
        source = replace_once(source, before, after)
    return source


def runner(source):
    start = source.index('        pool = state["global_pool"]')
    end = source.index('\n    if config["model"] == "DAGSNet":', start)
    source = source[:start] + '''        fusion = state["fusion_gmm_state_dict"]
        if not fusion or not all(torch.isfinite(t).all() for t in fusion.values()):
            raise ValueError("Invalid FedCD feature fusion and GMM state")
''' + source[end:]
    updates = (
        ("def export(records,dataset,destination,model):", "def export(records,dataset,destination,model,seed):"),
        ("export(records,a.dataset,reports,a.model)", "export(records,a.dataset,reports,a.model,config['seed'])"),
        ("'weighted_f1','micro_precision','micro_recall','micro_f1','mcc','loss','train_loss','elapsed_s'",
         "'weighted_f1','mcc','loss','train_loss','distill_loss','elapsed_s'"),
        ('        if (packed["configuration"] != state["classifier_extension"]',
         '        if (packed["seed"] != config["seed"] or packed["round"] != config["rounds"]\n'
         '                or packed["configuration"] != state["classifier_extension"]'),
        ("lr=0.001, num_clusters=3, tau=0.07, kmeans_random_state=42,",
         "lr=0.001, distill_steps=15, gmm_components=3, lambda_mmd=0.1, tau=2.0,"),
        ("data/'federated_partitions'/a.dataset", "data/'federated_partitions_proxy'/a.dataset"),
        ("inputs=[train,test,partitions/f\"client_indices_{config['mode']}.json\"]",
         "inputs=[train,test,partitions/f\"client_indices_{config['mode']}.json\",\n"
         "                partitions/f\"proxy_indices_{config['mode']}.json\"]"),
        ("evaluation_scope='global_model_and_prototype_pool_on_shared_test_set'", "evaluation_scope='shared_global_model'"),
        ("        output=directory/'results'\n",
         "        output=directory/'results'/f\"seed_{config['seed']}\"/a.dataset/f'k{a.clients}'\n"),
        ("            '--num_clusters',str(config['num_clusters']),'--tau',str(config['tau']),\n", ""),
    )
    for before, after in updates:
        source = replace_once(source, before, after)
    source = source.replace("global_model_and_pool_each_round", "global_model_and_fusion_gmm_each_round")
    return replace_once(source, "    book.save(destination",
                        '    for sheet in book.worksheets:\n'
                        '        sheet["A2"] = f\'{sheet["A2"].value} | Seed {seed}\'\n'
                        '    book.save(destination')


def coordinator(source):
    source = replace_once(source, '            output = directory / "runs" / c["id"] / "results"\n',
                          '            output = directory / "runs" / c["id"] / "results" / "seed_2042" / dataset / f"k{c[\'clients\']}"\n')
    source = replace_once(source, 'lr=0.001, num_clusters=3, tau=0.07, kmeans_random_state=42)',
                          'lr=0.001, distill_steps=15, gmm_components=3, lambda_mmd=0.1, tau=2.0)')
    return replace_once(source, '        book.save(temp)\n',
                        '        for sheet in book.worksheets:\n'
                        '            sheet["A2"] = f\'{sheet["A2"].value} | Seed 2042\'\n'
                        '        book.save(temp)\n')


def audit_tool(source):
    source = replace_once(source, "root / 'federated_partitions' / dataset", "root / 'federated_partitions_proxy' / dataset")
    return replace_once(source, '''                if sum(seen) != size:
                    raise ValueError(f'Partition does not cover each training row exactly once: {path}')
''', '''                proxy = path.with_name(path.name.replace('client_indices_', 'proxy_indices_', 1))
                proxy_rows = json.loads(proxy.read_text())
                if len(proxy_rows) < 17:
                    raise ValueError(f'Insufficient held-out proxy rows: {proxy}')
                for index in proxy_rows:
                    if type(index) is not int or index < 0 or index >= size or seen[index]:
                        raise ValueError(f'Duplicate, overlapping or out-of-range proxy row: {proxy}: {index}')
                    seen[index] = 1
                if sum(seen) != size:
                    raise ValueError(f'Client and proxy indices do not cover the training data: {path}')
                result['proxy_sets'] = result.get('proxy_sets', []) + [dict(
                    dataset=dataset, clients=k, alpha=alpha, rows=len(proxy_rows),
                    windows=(len(proxy_rows) - 16) // stride + 1, sha256=digest(proxy))]
''')


def main():
    if sha(TEMPLATE) != TEMPLATE.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Workstation infrastructure archive checksum differs")
    launch = ("submit.sh", "suite_seed1042.py", "jobs/run.sbatch", "scenarios.json", "backup_to_laptop.sh")
    common = ("tools/manage.py", "requirements.txt", "requirements-torch.txt", "private.env.sh",
              "provenance/environment_versions.json", "check_environment.py")
    with zipfile.ZipFile(TEMPLATE) as archive:
        prefix = TEMPLATE.stem + "/"
        members = {name: archive.read(prefix + name) for name in common}
        for name in launch + ("run_case.py", "tools/audit_inputs.py"):
            body = archive.read(prefix + name).decode()
            body = body.replace("MPFedCL", "FedCD").replace("MP-FedCL", "FedCD").replace("mpfedcl", "fedcd")
            members[name.replace("1042", "2042")] = body.replace("1042", "2042").encode()
        inputs = [p for p in archive.namelist() if p.startswith(prefix + "data/processed/")]
        if len(inputs) != 4:
            raise ValueError("Expected four benchmark CSV files")
        for p in inputs:
            relative = p.removeprefix(prefix + "data/")
            content = archive.read(p)
            if hashlib.sha256(content).hexdigest() != sha(DATA / relative):
                raise ValueError(f"Canonical CSV differs: {relative}")
            members["data/" + relative] = content

    scenarios = json.loads(members["scenarios.json"])["scenarios"]
    for dataset, k, alpha in sorted({(c["dataset"], c["clients"], c["alpha"]) for c in scenarios}):
        for kind in ("client", "proxy"):
            relative = f"federated_partitions_proxy/{dataset}/k{k}/{kind}_indices_dirichlet_alpha_{alpha}.json"
            members["data/" + relative] = (DATA / relative).read_bytes()

    cells = read_notebook(NOTEBOOK)
    original = cells[2].split("\n", 1)[1]
    members["src/fedcd.py"] = simulator(original).encode()
    members["src/export_reports.py"] = cells[1].split("\n", 1)[1].encode()
    members["run_case.py"] = runner(members["run_case.py"].decode()).encode()
    members["suite_seed2042.py"] = coordinator(members["suite_seed2042.py"].decode()).encode()
    members["tools/audit_inputs.py"] = audit_tool(members["tools/audit_inputs.py"].decode()).encode()
    members["provenance/source_build.json"] = (json.dumps(dict(method="FedCD", seed=2042,
        notebook_sha256=sha(NOTEBOOK), original_simulator_sha256=hashlib.sha256(original.encode()).hexdigest(),
        simulator_sha256=hashlib.sha256(members["src/fedcd.py"]).hexdigest(),
        changes=["Explicit workstation input/output paths", "Method label in every checkpoint"]), indent=2) + "\n").encode()
    for name in ("FedCD_EXLSTM_implementation.md", "FedCD_DAGSNet_compact_implementation.md"):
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
