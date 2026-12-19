"""Build the combined FedNH release from the verified single-backbone release."""

from pathlib import Path
import hashlib
import json
import zipfile

from hpc.build import ROOT, sha

RELEASES = ROOT / "workstation/releases"
BASE = "FedNH_seed1042"
NAME = BASE + "_all"
PACKAGE = ROOT / "workstation" / NAME


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before}")
    return source.replace(before, after)


def combined_coordinator(source):
    source = replace_once(source, '"""Submit or execute twelve FedNH seed-1042 cases for one backbone in one job."""',
                          '"""Submit or run FedNH seed 1042, including all six backbones in one job."""')
    source = replace_once(source, '    return [c for c in entries if c["model"] == model], models[model]',
                          '''    if model == "all":
        selected = []
        for backbone in models:
            for case in entries:
                if case["model"] == backbone:
                    selected.append({**case, "id": f"{backbone.lower()}_{case['id']}"})
        return selected, 72
    return [c for c in entries if c["model"] == model], models[model]''')
    source = replace_once(source, "experiments=12,", "experiments=len(selected),")
    source = replace_once(source, "    completed = []\n", "    total = len(metadata['scenarios'])\n    completed = []\n")
    source = replace_once(source, "completed=len(completed), total=12,",
                          "completed=len(completed), total=total,")
    source = replace_once(source, '{index}/12', '{index}/{total}')
    source = replace_once(source, "'--model', model, '--clients'", "'--model', c['model'], '--clients'")
    source = replace_once(source, "seed=1042, model=model,\n                            method='FedNH'",
                          "seed=1042, model=c['model'],\n                            method='FedNH'")
    source = replace_once(source, "model=model, completed=12, cases=completed",
                          "model=model, completed=len(completed), cases=completed")
    source = replace_once(source, "print('SUITE COMPLETE: 12/12. Both dataset Excel reports are in '",
                          'print(f"SUITE COMPLETE: {len(completed)}/{total}. Both dataset Excel reports are in "')
    return source


def main():
    original = RELEASES / f"{BASE}.zip"
    if sha(original) != original.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("The source archive checksum is invalid")
    with zipfile.ZipFile(original) as archive:
        members = {name.split("/", 1)[1]: archive.read(name) for name in archive.namelist()}
    coordinator = combined_coordinator(members["suite_seed1042.py"].decode())
    compile(coordinator, "suite_seed1042.py", "exec")
    members["suite_seed1042.py"] = coordinator.encode()
    entry = members["submit.sh"].decode()
    start = entry.index("printf ")
    end = entry.index('"$DACN_PYTHON" "$ROOT/suite_seed1042.py"', start)
    entry = entry[:start] + r'''if [[ "$MODEL" == all ]]; then
    printf '%s\n' 'REAL SUBMISSION: one 72-case FedNH seed-1042 job on small, max 72h'
else
    printf 'REAL SUBMISSION: one 12-case seed-1042 FedNH job for %s on small\n' "$MODEL"
fi
''' + entry[end:]
    entry = entry.replace("Supply one exact backbone name", "Supply all or one exact backbone name")
    members["submit.sh"] = entry.replace("one Slurm job, 12 sequential FedNH seed1042 cases",
                                        "one Slurm job for the selected FedNH seed-1042 scope").encode()
    members["backup_to_laptop.sh"] = members["backup_to_laptop.sh"].decode().replace(BASE, NAME).encode()
    readme = members["README.md"].decode()
    start = readme.index("Each invocation")
    end = readme.index("## 2.", start)
    readme = readme[:start] + '''The combined job runs 72 cases sequentially and requests the small
partition, one H200 1g.18gb MIG slice, 4 CPUs, 16 GiB of host RAM and
one shared 72-hour cap. This is a planning estimate. Measure memory and
elapsed time on the intended allocation.

''' + readme[end:]
    readme = readme.replace(f"{BASE}.zip", f"{NAME}.zip")
    readme = readme.replace(f"cd {BASE} &&", f"cd {NAME} &&").replace(f"HPC_Backups/{BASE}", f"HPC_Backups/{NAME}")
    readme = readme.replace("The launcher `submit.sh` takes one exact backbone name.",
                            "Select `all` with the launcher `submit.sh` for the 72-case campaign.")
    readme = readme.replace("Each\ncompleted backbone has 12 cases and two dataset workbooks in `reports/`.",
                            "The\ncombined suite has 72 cases and two dataset workbooks in `reports/`.")
    readme = readme.replace("Keep the completed\nartifacts for each backbone separate until the seed-1042 campaign is complete.",
                            "Each model's results remain in separate case directories inside the suite.")
    members["README.md"] = readme.encode()
    entries = [dict(path=path, bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
               for path, content in sorted(members.items())
               if path not in {"PACKAGE_MANIFEST.json", "private.env.sh"}]
    members["PACKAGE_MANIFEST.json"] = (json.dumps(dict(campaign=NAME, files=entries), indent=2) + "\n").encode()
    release = RELEASES / f"{NAME}.zip"
    with zipfile.ZipFile(release, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(members.items()):
            output = PACKAGE / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(content)
            archive.writestr(f"{NAME}/{name}", content)
    with zipfile.ZipFile(release) as archive:
        assert archive.testzip() is None
    release.with_suffix(".zip.sha256").write_text(f"{sha(release)}  {release.name}\n", encoding="ascii", newline="\n")
    print(release)


if __name__ == "__main__":
    main()
