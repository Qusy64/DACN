"""Build a seed-2042 package by changing seed-scoped files in a seed-1042 ZIP."""
import argparse
import json
import zipfile

from hpc.build import ROOT, sha
from hpc.prepare_mpfedcl_seed2042_all import MANIFEST, SEED_FILES, inventory, read_verified_archive


def build(method):
    if not method.isascii() or not method.isalnum():
        raise ValueError("Supply one exact alphanumeric campaign prefix")
    baseline_name, name = f"{method}_seed1042_all", f"{method}_seed2042_all"
    package = ROOT / "workstation" / name
    releases = package.parent / "releases"
    baseline, release = releases / f"{baseline_name}.zip", releases / f"{name}.zip"
    baseline_hash = baseline.with_suffix(".zip.sha256").read_text().split()[0]
    previous = read_verified_archive(baseline, baseline_name, baseline_hash)
    members = {path: body for path, body in previous.items() if path != MANIFEST}
    seed_files = SEED_FILES
    provenance = members["provenance/source_build.json"]
    if b"1042" not in provenance and b"2042" not in provenance:
        seed_files = SEED_FILES - {"provenance/source_build.json"}
    for path in seed_files:
        body = members.pop(path)
        if b"1042" not in body or b"2042" in body:
            raise ValueError(f"Unexpected seed text in {path}")
        members[path.replace("1042", "2042")] = body.replace(b"1042", b"2042")

    original = json.loads(previous["scenarios.json"])
    if (original["method"].replace("-", "") != method or original["seed"] != 1042
            or len(original["scenarios"]) != 72 or any(c["seed"] != 1042 for c in original["scenarios"])):
        raise ValueError("Unexpected baseline scenario matrix")
    expected = {**original, "seed": 2042, "scenarios": [{**c, "seed": 2042} for c in original["scenarios"]]}
    if json.loads(members["scenarios.json"]) != expected:
        raise ValueError("A production setting differs beyond the training seed")

    for path, body in members.items():
        if path.endswith(".py"):
            compile(body, path, "exec")
    files = inventory(members)
    members[MANIFEST] = (json.dumps(dict(campaign=name, files=files), indent=2) + "\n").encode()
    with zipfile.ZipFile(release, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, body in sorted(members.items()):
            output = package / path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(body)
            archive.writestr(f"{name}/{path}", body)

    release_hash = sha(release)
    released = read_verified_archive(release, name, release_hash)
    identical = sorted(set(previous) - seed_files - {MANIFEST})
    if any(released[path] != previous[path] for path in identical):
        raise ValueError("A non-seed package member differs from the baseline")
    if any(released[path.replace("1042", "2042")].replace(b"2042", b"1042") != previous[path]
           for path in seed_files):
        raise ValueError("A seed-scoped package member has another change")

    release.with_suffix(".zip.sha256").write_text(f"{release_hash}  {release.name}\n", encoding="ascii", newline="\n")
    evidence = ROOT / "scratch" / f"{method.lower()}_seed2042" / "seed_parity.json"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    result = dict(method=original["method"], baseline_archive_sha256=baseline_hash,
        release_archive_sha256=release_hash, previous_seed=1042, seed=2042, scenarios=72,
        byte_identical=identical, seed_only=sorted(seed_files),
        renamed={"suite_seed1042.py": "suite_seed2042.py"}, regenerated=[MANIFEST])
    evidence.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(release, len(files), f"{len(identical)} identical members, {len(seed_files)} seed-only updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method")
    build(parser.parse_args().method)
