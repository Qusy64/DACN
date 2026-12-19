"""Create the MP-FedCL seed-2042 release from the verified seed-1042 ZIP."""
import hashlib
import json
import zipfile

from hpc.build import ROOT, sha

NAME = "MPFedCL_seed2042_all"
BASELINE_NAME = "MPFedCL_seed1042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASE = PACKAGE.parent / "releases" / f"{NAME}.zip"
BASELINE = RELEASE.with_name(f"{BASELINE_NAME}.zip")
EVIDENCE = ROOT / "scratch/mpfedcl_seed2042/seed_parity.json"
MANIFEST = "PACKAGE_MANIFEST.json"
SEED_FILES = {
    "README.md", "backup_to_laptop.sh", "jobs/run.sbatch", "provenance/source_build.json",
    "run_case.py", "scenarios.json", "submit.sh", "suite_seed1042.py",
}


def inventory(members):
    return [dict(path=name, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
            for name, body in sorted(members.items()) if name not in (MANIFEST, "private.env.sh")]


def read_verified_archive(path, campaign, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError(f"Archive digest differs: {path.name}")
    with zipfile.ZipFile(path) as archive:
        paths = archive.namelist()
        prefix = campaign + "/"
        if len(paths) != len(set(paths)) or any(not path.startswith(prefix) for path in paths):
            raise ValueError(f"Invalid archive layout: {path.name}")
        members = {name.removeprefix(prefix): archive.read(name) for name in paths}
    if json.loads(members[MANIFEST]) != dict(campaign=campaign, files=inventory(members)):
        raise ValueError(f"Archive manifest differs: {path.name}")
    return members


def main():
    previous_hash = BASELINE.with_suffix(".zip.sha256").read_text().split()[0]
    source = read_verified_archive(BASELINE, BASELINE_NAME, previous_hash)
    members = {name: body for name, body in source.items() if name != MANIFEST}
    for name in SEED_FILES:
        body = members.pop(name)
        if b"1042" not in body or b"2042" in body:
            raise ValueError(f"Unexpected seed text in {name}")
        members[name.replace("1042", "2042")] = body.replace(b"1042", b"2042")

    scenarios = json.loads(members["scenarios.json"])
    old_scenarios = json.loads(source["scenarios.json"])
    if old_scenarios["seed"] != 1042 or len(old_scenarios["scenarios"]) != 72:
        raise ValueError("Unexpected baseline suite")
    expected = {**old_scenarios, "seed": 2042, "scenarios": []}
    for case in old_scenarios["scenarios"]:
        if case["seed"] != 1042:
            raise ValueError("Baseline case seed differs")
        expected["scenarios"].append({**case, "seed": 2042})
    if scenarios != expected:
        raise ValueError("Production settings differ beyond the training seed")

    for name, body in members.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    entries = inventory(members)
    members[MANIFEST] = (json.dumps(dict(campaign=NAME, files=entries), indent=2) + "\n").encode()
    with zipfile.ZipFile(RELEASE, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, body in sorted(members.items()):
            output = PACKAGE / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(body)
            archive.writestr(f"{NAME}/{name}", body)
    release_hash = sha(RELEASE)
    packaged = read_verified_archive(RELEASE, NAME, release_hash)
    unchanged = sorted(set(source) - SEED_FILES - {MANIFEST})
    if any(packaged[name] != source[name] for name in unchanged):
        raise ValueError("A non-seed package member differs from the baseline")
    if any(packaged[name.replace("1042", "2042")].replace(b"2042", b"1042") != source[name]
           for name in SEED_FILES):
        raise ValueError("A seed-scoped member has changes beyond the seed")

    RELEASE.with_suffix(".zip.sha256").write_text(f"{release_hash}  {RELEASE.name}\n", encoding="ascii", newline="\n")
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(dict(method="MP-FedCL", baseline_archive_sha256=previous_hash,
        release_archive_sha256=release_hash, previous_seed=1042, seed=2042, scenarios=72,
        kmeans_random_state=42, byte_identical=unchanged, seed_only=sorted(SEED_FILES),
        renamed={"suite_seed1042.py": "suite_seed2042.py"}, regenerated=[MANIFEST]), indent=2) + "\n", encoding="utf-8")
    print(RELEASE, len(entries), f"{len(unchanged)} identical members, {len(SEED_FILES)} seed-only updates")


if __name__ == "__main__":
    main()
