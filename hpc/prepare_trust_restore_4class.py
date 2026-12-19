"""Build Trust-IoV-only 4-class restore packages for runs whose checkpoints were deleted.

Each restore package is the original release package, byte-identical except for:
  * the suite coordinator: an appended wrapper that restricts the unchanged
    campaign to the Trust-IoV cases listed in restore_scope.json;
  * submit.sh / submit_suite.sh: the printed case count;
  * PACKAGE_MANIFEST.json (and SUITE_PATCH.sha256 for FedSA_DAGSNet_seed42):
    updated digests, with the original manifest kept under provenance/;
  * new files restore_scope.json and RESTORE_README.md.

The restore scope of every package is derived from the Trust-IoV run folders that
exist in HPC_Backups (the runs whose checkpoints were deleted on 2026-12-16).

Usage:
    python hpc/prepare_trust_restore_4class.py build
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DACN = Path(__file__).resolve().parents[1]
ORIG = DACN / 'scratch/trust_restore/orig'          # extracted, checksum-verified release ZIPs
BUILD = DACN / 'scratch/trust_restore/build'
BACKUPS = DACN / 'HPC_Backups'
RELEASES = DACN / 'workstation/releases/trust_restore_4class'
FEDSA_DAGS_KEPT = DACN / 'workstation/FedSA_DAGSNet_seed42'   # ZIP + suite patch, as it ran
SUFFIX = '_trust_restore'

HOMOGENEOUS = [
    'HCFedIoV_V4_seed42_all', 'FedMRL_DAGSNet_seed42', 'FedSA_DAGSNet_seed42',
    'FedSA_LightweightBERT_seed42', 'FedTGP_DAGSNet_seed42',
    'FedNH_seed1042_all', 'FedPLVM_seed1042_all', 'FedSA_seed1042_all', 'FedTGP_seed1042_all',
    'MPFedCL_seed1042_all', 'TFL_seed1042_all', 'FedMRL_seed1042_all',
    'CAFedCL_seed2042_all', 'FedCD_seed2042_all', 'FedLSA_seed2042_all', 'FedMRL_seed2042_all',
    'FedNH_seed2042_all', 'FedPLVM_seed2042_all', 'FedSA_seed2042_all', 'FedTGP_seed2042_all',
    'MPFedCL_seed2042_all', 'TFL_seed2042_all',
]
MIXED = [
    'FedKD_mixed_3seeds', 'FedMRL_mixed_3seeds_r2', 'FedProto_mixed_3seeds', 'FedSA_mixed_3seeds',
    'FedTGP_mixed_3seeds', 'HCFedIoV_V4_mixed_3seeds',
    'FedMRL_mixed_k500_3seeds', 'FedProto_mixed_k500_3seeds', 'FedSA_mixed_k500_3seeds',
    'FedTGP_mixed_k500_3seeds',
]

GUARD = "if __name__ == '__main__':"

SPECIALS = {'FedMRL_DAGSNet_seed42', 'FedSA_DAGSNet_seed42', 'FedSA_LightweightBERT_seed42',
            'FedTGP_DAGSNet_seed42'}
SPECIAL_COUNT_FIXES = [
    ('experiments=12,', 'experiments=len(selected),'),
    ('total=12,', 'total=len(cases(root, h)),'),
    ('SUITE [{index}/12]', 'SUITE [{index}/{len(selected)}]'),
    ('dict(seed=42, completed=12, cases=completed)', 'dict(seed=42, completed=len(completed), cases=completed)'),
    ("'SUITE COMPLETE: 12/12. Both dataset Excel reports are in '",
     "f'SUITE COMPLETE: {len(completed)}/{len(selected)} Trust-IoV restore cases. Excel report is in '"),
]

HOMOGENEOUS_PATCH = '''
# --- Trust-IoV 4-class restore extension (2026-12-16) -----------------------
# Restricts the unchanged campaign above to the Trust-IoV cases listed in
# restore_scope.json: the runs whose checkpoints were deleted. Method code,
# data, partitions, settings and the original case validation are untouched.
_restore_original_cases = cases


def cases(root, *args, **kwargs):
    result = _restore_original_cases(root, *args, **kwargs)
    selected = result[0] if isinstance(result, tuple) else result
    scope = json.loads((Path(root) / 'restore_scope.json').read_text(encoding='utf-8'))
    wanted = {(c['model'], c['dataset'], int(c['clients']), str(c['alpha'])) for c in scope['cases']}
    kept = [c for c in selected
            if (c['model'], c['dataset'], int(c['clients']), str(c['alpha'])) in wanted]
    if not kept or any(c['dataset'] != 'trustiov' for c in kept):
        raise ValueError('Restore scope must select Trust-IoV cases only')
    model = args[1] if len(args) > 1 else kwargs.get('model', 'all')
    if model == 'all' and len(kept) != len(wanted):
        raise ValueError('Restore scope is not fully covered by the original campaign')
    return (kept,) + tuple(result[1:]) if isinstance(result, tuple) else kept


'''

MIXED_PATCH = '''
# --- Trust-IoV 4-class restore extension (2026-12-16) -----------------------
# Restricts the unchanged campaign above to the Trust-IoV cases listed in
# restore_scope.json: the runs whose checkpoints were deleted. Method code,
# data, partitions, settings and the original case validation are untouched.
_restore_original_campaign = campaign


def campaign(root):
    spec, all_cases = _restore_original_campaign(root)
    scope = json.loads((Path(root) / 'restore_scope.json').read_text(encoding='utf-8'))
    wanted = set(scope['case_ids'])
    kept = [case for case in all_cases if case['id'] in wanted]
    if len(kept) != len(wanted) or any(case['dataset'] != 'trustiov' for case in kept):
        raise ValueError('Restore scope must match Trust-IoV cases of the original campaign')
    return spec, kept


'''


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')


def source_root(name):
    if name == 'FedSA_DAGSNet_seed42':
        return FEDSA_DAGS_KEPT
    roots = [p for p in (ORIG / name).iterdir() if p.is_dir()]
    if len(roots) != 1:
        raise ValueError(f'{name}: expected one top folder in the extracted ZIP')
    return roots[0]


def suite_file(root, mixed):
    if mixed:
        return root / 'suite.py'
    found = sorted(root.glob('suite_seed*.py'))
    if len(found) != 1:
        raise ValueError(f'{root}: expected one suite_seed*.py')
    return found[0]


def deleted_trust_ids(name):
    runs = sorted({p.name for p in (BACKUPS / name).glob('*/runs/*') if p.is_dir() and 'trustiov' in p.name})
    if not runs:
        raise ValueError(f'{name}: no Trust-IoV runs in HPC_Backups')
    return runs


def load_module(path, root):
    sys.path.insert(0, str(root))
    try:
        spec = importlib.util.spec_from_file_location(f'restore_probe_{abs(hash(path))}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(root))
        for key in [k for k in sys.modules if k == 'tools' or k.startswith('tools.')]:
            del sys.modules[key]


def original_cases(root, suite, mixed):
    module = load_module(suite, root)
    if mixed:
        return module.campaign(root)[1]
    helper = module.helpers(root)
    try:
        result = module.cases(root, helper, 'all')
    except TypeError:
        result = module.cases(root, helper)
    return result[0] if isinstance(result, tuple) else result


def patch_text(text, patch, name):
    if text.count(GUARD) != 1:
        raise ValueError(f'{name}: expected exactly one main guard')
    return text.replace(GUARD, patch.lstrip('\n') + GUARD, 1)


def patch_submit(root, count, mixed):
    replacements = [('one 72-case', f'one {count}-case Trust-IoV 4-class restore'),
                    ('18 cases', f'{count} Trust-IoV 4-class restore cases'),
                    ('/ 12 cases /', f'/ {count} Trust-IoV 4-class restore cases /')]
    changed = []
    for script in [root / 'submit.sh', root / 'submit_suite.sh']:
        if not script.is_file():
            continue
        text = script.read_bytes().decode('utf-8')
        new = text
        for old, rep in replacements:
            new = new.replace(old, rep)
        if new != text:
            script.write_bytes(new.encode('utf-8'))
            changed.append(script.name)
    return changed


def readme(name, scope_ids, mixed, submit_cmd, dry_cmd, original_manifest_sha, changed):
    lines = [
        f'# {name}{SUFFIX}: Trust-IoV 4-class restore',
        '',
        f'Purpose: re-run the {len(scope_ids)} Trust-IoV runs of `{name}` whose checkpoints were',
        'deleted on 2026-12-16, with the ORIGINAL 4-class label, to restore their models.',
        'CIC-IoV2024 cases are not run.',
        '',
        '## What differs from the original package',
        '',
        f'- `{changed["suite"]}`: one appended wrapper before the main guard. It calls the',
        '  original, unchanged case builder and keeps only the cases in `restore_scope.json`.',
        f'- {", ".join(f"`{c}`" for c in changed["submit"]) or "(no submit script text)"}: printed case count only.',
        '- `PACKAGE_MANIFEST.json`: digests of the changed and new files. The original manifest is',
        f'  kept at `provenance/ORIGINAL_PACKAGE_MANIFEST.json` (sha256 {original_manifest_sha}).',
        '- New: `restore_scope.json`, `RESTORE_README.md`.',
        '- Unchanged: method code (`src/`, `run_case.py`), data, partition maps, settings,',
        '  Slurm resources, the one-hour submission spacing and all validation.',
        '',
        '## Commands (from the package root on the workstation)',
        '',
        'Preflight:',
        '',
        '```bash',
        dry_cmd,
        '```',
        '',
        'REAL SUBMISSION:',
        '',
        '```bash',
        submit_cmd,
        '```',
        '',
        '## After the job',
        '',
        'Back up the run folder as usual. Keep at least the final-round checkpoint and the',
        'final server state of every case.',
        '',
        '## Restore scope',
        '',
    ] + [f'- {i}' for i in scope_ids] + ['']
    return '\n'.join(lines)


def build_one(name, mixed):
    src = source_root(name)
    dst = BUILD / f'{name}{SUFFIX}'
    if dst.exists():
        shutil.rmtree(dst)
    ignore = shutil.ignore_patterns('__pycache__', 'generated', 'runs', 'control')
    shutil.copytree(src, dst, ignore=ignore)
    suite = suite_file(dst, mixed) if name != 'FedSA_DAGSNet_seed42' else dst / 'suite_seed42.py'

    deleted = deleted_trust_ids(name)
    all_cases = original_cases(dst, suite, mixed)
    by_id = {c['id']: c for c in all_cases}
    if len(by_id) != len(all_cases):
        raise ValueError(f'{name}: duplicate case ids in the original campaign')
    missing = [i for i in deleted if i not in by_id]
    if missing:
        raise ValueError(f'{name}: deleted runs not in the campaign: {missing}')
    chosen = [by_id[i] for i in deleted]
    if any(c['dataset'] != 'trustiov' for c in chosen):
        raise ValueError(f'{name}: non-Trust case in scope')

    scope = dict(purpose='Trust-IoV 4-class restore of runs whose checkpoints were deleted on 2026-12-16',
                 source_package=name, label='4-class (unchanged)', case_ids=deleted)
    if not mixed:
        scope['cases'] = [dict(id=c['id'], model=c['model'], dataset=c['dataset'],
                               clients=int(c['clients']), alpha=str(c['alpha'])) for c in chosen]
    write_json(dst / 'restore_scope.json', scope)

    text = suite.read_bytes().decode('utf-8')
    if name in SPECIALS:
        # The seed-42 single-backbone coordinators hard-code their 12-case count in
        # progress/coverage records; report the real restore count instead.
        for old, new in SPECIAL_COUNT_FIXES:
            if text.count(old) != 1:
                raise ValueError(f'{name}: expected one occurrence of {old!r}')
            text = text.replace(old, new)
    suite.write_bytes(patch_text(text, MIXED_PATCH if mixed else HOMOGENEOUS_PATCH, name).encode('utf-8'))
    submit_changed = patch_submit(dst, len(deleted), mixed)
    if name == 'FedSA_DAGSNet_seed42':
        # The original per-case launcher would bypass the restore scope; only the suite may submit.
        (dst / 'submit.sh').write_bytes(
            b'#!/bin/bash\n'
            b'# Trust-IoV restore package: the per-case launcher is disabled.\n'
            b'echo "Use: bash submit_suite.sh (Trust-IoV restore scope only)" >&2\n'
            b'exit 1\n')
        submit_changed = sorted(set(submit_changed) | {'submit.sh'})
        if not (dst / 'private.env.sh').is_file():
            # The original ZIP ships only private.env.sh.example; use the standard workstation values.
            shutil.copyfile(ORIG / 'FedNH_seed1042_all/FedNH_seed1042_all/private.env.sh', dst / 'private.env.sh')

    # Verify that the patched coordinator selects exactly the scope.
    patched = original_cases(dst, suite, mixed)
    if [c['id'] for c in patched] != [c['id'] for c in all_cases if c['id'] in set(deleted)]:
        raise ValueError(f'{name}: patched selection differs from the restore scope')

    manifest_path = dst / 'PACKAGE_MANIFEST.json'
    original_manifest_sha = sha256(manifest_path)
    (dst / 'provenance').mkdir(exist_ok=True)
    shutil.copyfile(manifest_path, dst / 'provenance/ORIGINAL_PACKAGE_MANIFEST.json')

    if name == 'FedSA_DAGSNet_seed42':
        submit_cmd, dry_cmd = 'bash submit_suite.sh', f'sha256sum -c SUITE_PATCH.sha256'
    elif mixed:
        submit_cmd, dry_cmd = 'bash submit.sh', 'bash submit.sh --dry-run'
    elif 'all' in name:
        submit_cmd, dry_cmd = 'bash submit.sh all', '"$DACN_PYTHON" tools/manage.py verify-package --root "$PWD"'
    else:
        submit_cmd, dry_cmd = 'bash submit.sh', '"$DACN_PYTHON" tools/manage.py verify-package --root "$PWD"'
    changed = dict(suite=suite.name, submit=submit_changed)
    (dst / 'RESTORE_README.md').write_bytes(
        readme(name, deleted, mixed, submit_cmd, dry_cmd, original_manifest_sha, changed).encode('utf-8'))

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    entries = {e['path']: e for e in manifest['files']}
    touched = [suite.name, *submit_changed, 'restore_scope.json', 'RESTORE_README.md',
               'provenance/ORIGINAL_PACKAGE_MANIFEST.json']
    for rel in touched:
        if name == 'FedSA_DAGSNet_seed42' and rel in ('suite_seed42.py', 'submit_suite.sh'):
            continue   # covered by SUITE_PATCH.sha256, as in the original patch
        f = dst / rel
        entries[rel] = dict(path=rel, bytes=f.stat().st_size, sha256=sha256(f))
    manifest['files'] = [entries[k] for k in sorted(entries)]
    manifest['trust_restore'] = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                                     original_manifest_sha256=original_manifest_sha,
                                     cases=len(deleted))
    write_json(manifest_path, manifest)

    if name == 'FedSA_DAGSNet_seed42':
        lines = []
        for rel in ('suite_seed42.py', 'submit_suite.sh', 'SUITE_README.md'):
            lines.append(f'{sha256(dst / rel)}  {rel}')
        (dst / 'SUITE_PATCH.sha256').write_bytes(('\n'.join(lines) + '\n').encode('utf-8'))

    # verify-package equivalent
    for e in manifest['files']:
        f = dst / e['path']
        if not f.is_file() or f.stat().st_size != e['bytes'] or sha256(f) != e['sha256']:
            raise ValueError(f'{name}: manifest mismatch {e["path"]}')
    return dst, len(deleted)


def zip_dir(directory, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.zip.partial')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(directory.rglob('*')):
            rel_parts = path.relative_to(directory).parts
            if '__pycache__' in rel_parts or rel_parts[0] in ('runs', 'control'):
                continue
            if path.is_file():
                zf.write(path, Path(directory.name) / path.relative_to(directory))
    tmp.replace(target)
    digest = sha256(target)
    target.with_name(target.name + '.sha256').write_bytes(f'{digest}  {target.name}\n'.encode('utf-8'))
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build'])
    parser.add_argument('--no-zip', action='store_true')
    parser.add_argument('--only', choices=['homogeneous', 'mixed'])
    args = parser.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    summary = []
    names = HOMOGENEOUS if args.only == 'homogeneous' else MIXED if args.only == 'mixed' else HOMOGENEOUS + MIXED
    for name in names:
        dst, count = build_one(name, name in MIXED)
        digest = None if args.no_zip else zip_dir(dst, RELEASES / f'{dst.name}.zip')
        summary.append(dict(package=dst.name, cases=count, sha256=digest))
        print(f'{dst.name:48s} {count:3d} cases  {digest[:12] if digest else ""}', flush=True)
    total = sum(s['cases'] for s in summary)
    print(f'TOTAL {len(summary)} packages, {total} cases')
    if not args.no_zip and not args.only:
        write_json(RELEASES / 'RESTORE_INDEX.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
                                                          packages=summary, total_cases=total))
        lines = [f"{s['sha256']}  {s['package']}.zip" for s in summary]
        (RELEASES / 'SHA256SUMS').write_bytes(('\n'.join(lines) + '\n').encode('utf-8'))


if __name__ == '__main__':
    main()
