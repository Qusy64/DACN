"""Build the FedSA seed-2042 release from the verified seed-1042 archive."""
import json
import zipfile

from hpc.build import ROOT, sha
from hpc.prepare_mpfedcl_seed2042_all import MANIFEST, SEED_FILES, inventory, read_verified_archive

NAME = "FedSA_seed2042_all"
BASELINE_NAME = "FedSA_seed1042_all"
PACKAGE = ROOT / "workstation" / NAME
RELEASE = PACKAGE.parent / "releases" / f"{NAME}.zip"
BASELINE = RELEASE.with_name(f"{BASELINE_NAME}.zip")
EVIDENCE = ROOT / "scratch/fedsa_seed2042/seed_parity.json"


def main():
    baseline_hash = BASELINE.with_suffix(".zip.sha256").read_text().split()[0]
    original = read_verified_archive(BASELINE, BASELINE_NAME, baseline_hash)
    members = {name: body for name, body in original.items() if name != MANIFEST}
    for name in SEED_FILES:
        body = members.pop(name)
        if b"1042" not in body or b"2042" in body:
            raise ValueError(f"Unexpected seed text in {name}")
        members[name.replace("1042", "2042")] = body.replace(b"1042", b"2042")

    old = json.loads(original["scenarios.json"])
    if (old["method"] != "FedSA" or old["seed"] != 1042 or len(old["scenarios"]) != 72
            or any(case["seed"] != 1042 for case in old["scenarios"])):
        raise ValueError("Unexpected FedSA baseline suite")
    expected = {**old, "seed": 2042, "scenarios": [{**case, "seed": 2042} for case in old["scenarios"]]}
    if json.loads(members["scenarios.json"]) != expected:
        raise ValueError("Scenario settings differ beyond the seed")

    for name, body in members.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    files = inventory(members)
    members[MANIFEST] = (json.dumps(dict(campaign=NAME, files=files), indent=2) + "\n").encode()
    with zipfile.ZipFile(RELEASE, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, body in sorted(members.items()):
            output = PACKAGE / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(body)
            archive.writestr(f"{NAME}/{name}", body)

    release_hash = sha(RELEASE)
    released = read_verified_archive(RELEASE, NAME, release_hash)
    identical = sorted(set(original) - SEED_FILES - {MANIFEST})
    if any(released[name] != original[name] for name in identical):
        raise ValueError("A non-seed package member differs from the baseline")
    if any(released[name.replace("1042", "2042")].replace(b"2042", b"1042") != original[name]
           for name in SEED_FILES):
        raise ValueError("A seed-scoped member differs beyond the seed")

    RELEASE.with_suffix(".zip.sha256").write_text(f"{release_hash}  {RELEASE.name}\n", encoding="ascii", newline="\n")
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    evidence = dict(method="FedSA", baseline_archive_sha256=baseline_hash,
        release_archive_sha256=release_hash, previous_seed=1042, seed=2042, scenarios=72,
        byte_identical=identical, seed_only=sorted(SEED_FILES),
        renamed={"suite_seed1042.py": "suite_seed2042.py"}, regenerated=[MANIFEST])
    EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(RELEASE, len(files), f"{len(identical)} identical members, {len(SEED_FILES)} seed-only updates")


if __name__ == "__main__":
    main()
