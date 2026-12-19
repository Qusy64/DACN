"""Prepare only the selected FedSA/LightweightBERT seed42 experiment package."""
import argparse
import ast
import copy
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hpc.build import build, sha

PACKAGE = ROOT / 'workstation/FedSA_LightweightBERT_seed42'
REFERENCE = ROOT / 'workstation/FedSA_DAGSNet_seed42'
RETAIN = {'LightweightBERT', 'FedSALoss', 'compute_class_balanced_weights',
          'ClassBalancedFocalLoss', 'metrics_from_confusion_matrix',
          'preprocess_trust_iov_df', 'resolve_paths', 'SlidingWindowDataset',
          'FedSAClient', 'FedSAServer', 'run_fedsa_simulation', '_portable_paths', 'main'}


def is_other_classifier(test):
    text = ast.unparse(test)
    return text in {"model_name == 'DAGSNet'", "args.model == 'DAGSNet'"}


def restricted_source(source):
    """Delete unreachable DAGS-only branches; retain all selected mathematics."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    edits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and is_other_classifier(node.test):
            assert not node.orelse
            edits.append((offsets[node.lineno-1], offsets[node.end_lineno], ''))
        elif isinstance(node, ast.IfExp) and is_other_classifier(node.test):
            # The only instance is an optional checkpoint metadata ** unpack.
            assert ast.literal_eval(node.orelse) == {}
            edits.append((offsets[node.lineno-1], offsets[node.end_lineno], ''))
    # Outer removed branches subsume their nested branches.
    selected = []
    for start, end, value in sorted(edits):
        if not selected or start >= selected[-1][1]:
            selected.append((start, end, value))
    for start, end, value in reversed(selected):
        source = source[:start] + value + source[end:]
    return source


def generate():
    notebook = ROOT / 'federated_train_src/Src/FedSA.ipynb'
    notebook_hash = sha(notebook)
    with tempfile.TemporaryDirectory(prefix='bert_build_') as folder:
        generated = build('FedSA', destination=Path(folder))
        source = (generated/'simulator.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        pieces = [ast.get_source_segment(source, n) for n in tree.body
                  if isinstance(n, (ast.Import, ast.ImportFrom)) or
                  (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                   and isinstance(n.value.value, str))]
        retained = []
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in RETAIN:
                text = ast.get_source_segment(source, node)
                if node.name in {'main', 'run_fedsa_simulation'}:
                    text = restricted_source(text)
                if node.name == 'main':
                    old = 'choices=["StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet"]'
                    assert old in text
                    text = text.replace(old, 'choices=["LightweightBERT"]')
                pieces.append(text)
                retained.append(node.name)
            elif isinstance(node, ast.FunctionDef) and node.name == 'build_model':
                pieces.append('''def build_model(model_name: str, window_size: int, n_features: int, n_classes: int) -> tuple[nn.Module, int]:
    if model_name != "LightweightBERT":
        raise ValueError("This package contains only LightweightBERT")
    m = LightweightBERT(window_size=window_size, n_features=n_features, n_classes=n_classes)
    return m, m.latent_dim''')
        output = '\n\n\n'.join(pieces) + '\n\n\nif __name__ == "__main__":\n    main()\n'
        compile(output, 'fedsa.py', 'exec')
        assert output.isascii() and 'best_' not in output and 'DAGSNet' not in output
        (PACKAGE/'src').mkdir(parents=True, exist_ok=True)
        (PACKAGE/'src/fedsa.py').write_text(output, encoding='ascii', newline='\n')
        shutil.copyfile(generated/'export_reports.py', PACKAGE/'src/export_reports.py')
        metadata = json.loads((generated/'build.json').read_text())
        metadata.update(generated_sha256=sha(PACKAGE/'src/fedsa.py'), retained_definitions=retained,
                        scope='LightweightBERT only; unreachable other-classifier definitions/branches removed; scientific definitions preserved',
                        notebook_unchanged=sha(notebook)==notebook_hash)
        (PACKAGE/'provenance').mkdir(exist_ok=True)
        (PACKAGE/'provenance/source_build.json').write_text(json.dumps(metadata, indent=2)+'\n')
    # Retain the source-qualified method note without unrelated classifier details.
    note = (ROOT/'reports/audits/FedSA_DAGSNet_implementation.md').read_text(encoding='utf-8')
    section = note.split('## Scientific target and inherited qualifications\n',1)[1].split('## Evaluation',1)[0]
    (PACKAGE/'provenance/method_qualifications.md').write_text('# Inherited FedSA benchmark qualifications\n\n'+section)
    shutil.copyfile(ROOT/'reports/audits/LightweightBERT_FedCALiBER_architecture_note.md',
                    PACKAGE/'provenance/classifier_qualification.md')
    versions={n:importlib.metadata.version(n) for n in
              ['torch','numpy','pandas','scipy','scikit-learn','matplotlib','openpyxl']}
    (PACKAGE/'provenance/environment_versions.json').write_text(json.dumps(
        dict(python_minimum='3.12', local_validation_python=sys.version, packages=versions),indent=2)+'\n')
    (PACKAGE/'requirements-torch.txt').write_text('torch=='+versions['torch'].split('+')[0]+'\n')
    (PACKAGE/'requirements.txt').write_text(''.join(f'{n}=={v}\n' for n,v in versions.items() if n!='torch'))

    scenarios=[]
    for d, t in [('ciciov',10),('trustiov',30)]:
        prefix='ciciov2024' if d=='ciciov' else 'trust_iov'
        for split in ['train','test']:
            relative=Path('processed')/f'{prefix}_{split}.csv'
            target=PACKAGE/'data'/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            origin=ROOT/'Data_Clients'/relative
            if not target.exists() or sha(target)!=sha(origin): shutil.copyfile(origin,target)
        for k in [10,100]:
            for a in ['0.5','0.1','0.01']:
                relative=Path('federated_partitions')/d/f'k{k}'/f'client_indices_dirichlet_alpha_{a}.json'
                target=PACKAGE/'data'/relative
                target.parent.mkdir(parents=True,exist_ok=True)
                origin=ROOT/'Data_Clients'/relative
                if not target.exists() or sha(target)!=sha(origin): shutil.copyfile(origin,target)
                scenarios.append(dict(id=f'{d}_k{k}_alpha_{a}',dataset=d,clients=k,alpha=a,
                    rounds=t,model='LightweightBERT',seed=42,batch_size=512,state='NOT_RUN'))
    (PACKAGE/'scenarios.json').write_text(json.dumps(dict(method='FedSA',seed=42,scenarios=scenarios),indent=2)+'\n')

    # Reuse the verified generic backup and integrity primitives verbatim.
    original=(REFERENCE/'tools/manage.py').read_text()
    original_tree=ast.parse(original)
    keep={'digest','write_json','read_json','utc','inventory','verify','run_path','scheduler_finished','seal','clean'}
    pieces=[ast.get_source_segment(original,n) for n in original_tree.body if
            isinstance(n,(ast.Import,ast.ImportFrom)) or
            (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TERMINAL' for t in n.targets)) or
            (isinstance(n,ast.FunctionDef) and n.name in keep)]
    (PACKAGE/'tools').mkdir(exist_ok=True)
    (PACKAGE/'tools/manage.py').write_text('\n\n'.join(pieces)+'\n\n'+'''def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['verify-package','seal','verify','clean'])
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--run-id')
    p.add_argument('--directory',type=Path)
    p.add_argument('--receipt',type=Path)
    p.add_argument('--manifest-sha256')
    a=p.parse_args()
    if a.action=='verify-package':
        manifest=read_json(a.root/'PACKAGE_MANIFEST.json')
        for e in manifest['files']:
            f=a.root/e['path']
            if f.is_symlink() or not f.resolve().is_relative_to(a.root.resolve()) or not f.is_file() or f.stat().st_size!=e['bytes'] or digest(f)!=e['sha256']:
                raise ValueError('Package mismatch: '+e['path'])
        result=dict(package_verified=True,files=len(manifest['files']))
    elif a.action=='seal': result=seal(a.root,a.run_id)
    elif a.action=='verify':
        result=verify(a.directory)
        if a.receipt: write_json(a.receipt,result)
    else: result=clean(a.root,a.run_id,a.manifest_sha256)
    print(json.dumps(result))

if __name__=='__main__': main()
''',encoding='utf-8',newline='\n')
    shutil.copyfile(REFERENCE/'tools/audit_inputs.py',PACKAGE/'tools/audit_inputs.py')
    # Retain the already validated serial orchestration; substitute classifier,
    # original BERT batch size and native non-DAGS result location only.
    suite=(REFERENCE/'suite_seed42.py').read_text()
    suite=suite.replace('DAGSNet','LightweightBERT').replace("'results/dagsnet_compact_v2'","'results'")
    suite=suite.replace('fedsa_benchmark_results_dagsnet_','fedsa_benchmark_results_lightweightbert_')
    suite=suite.replace("42, 'LightweightBERT', 64,", "42, 'LightweightBERT', 512,")
    suite=suite.replace('batch_size=64, device=', 'batch_size=512, device=').replace('max_hours=72','max_hours=36')
    # Same-account spacing/locking must also cover the already submitted DAGS suite.
    suite=suite.replace("control = root / 'control'", "control = root.parent / '.fedsa_submission_control'")
    suite=suite.replace("control.mkdir(exist_ok=True)", "control.mkdir(exist_ok=True)")
    suite=suite.replace("last = control / 'last_submission.json'", """last = control / 'last_submission.json'
        legacy = root.parent / 'FedSA_DAGSNet_seed42/control/last_submission.json'
        if legacy.exists() and time.time() - h.read_json(legacy)['epoch'] < 3600:
            raise ValueError('University policy: wait one hour after the earlier FedSA submission')""")
    suite=suite.replace("verify_package(root, python)\n", "verify_package(root, python)\n    subprocess.run([python, str(root / 'check_environment.py')], check=True)\n")
    (PACKAGE/'suite_seed42.py').write_text(suite,encoding='ascii',newline='\n')
    # Account and interpreter are non-secret values explicitly supplied by the user.
    (PACKAGE/'private.env.sh').write_text("export DACN_SLURM_ACCOUNT='uit'\nexport DACN_PYTHON='/datastore/quyennh/VanQuy/venv/bin/python'\n",newline='\n')
    assert sha(notebook)==notebook_hash


def seal():
    files=[]
    for p in sorted(PACKAGE.rglob('*')):
        relative=p.relative_to(PACKAGE)
        if (not p.is_file() or set(relative.parts)&{'runs','control','__pycache__','environments','receipts'}
                or p.name in {'PACKAGE_MANIFEST.json','private.env.sh'} or p.suffix=='.pyc'): continue
        files.append(dict(path=relative.as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    (PACKAGE/'PACKAGE_MANIFEST.json').write_text(json.dumps(dict(campaign=PACKAGE.name,files=files),indent=2)+'\n')
    release=ROOT/'workstation/releases'/f'{PACKAGE.name}.zip'
    with zipfile.ZipFile(release,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for e in files+[{'path':'PACKAGE_MANIFEST.json'},{'path':'private.env.sh'}]:
            z.write(PACKAGE/e['path'],PACKAGE.name+'/'+e['path'])
    with zipfile.ZipFile(release) as z: assert z.testzip() is None
    digest=sha(release)
    release.with_suffix('.zip.sha256').write_text(f'{digest}  {release.name}\n',encoding='ascii',newline='\n')
    print(json.dumps(dict(archive=str(release),bytes=release.stat().st_size,sha256=digest,files=len(files))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seal-only',action='store_true')
    a=p.parse_args()
    if a.seal_only: seal()
    else: generate()
