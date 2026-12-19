"""Build the tier-16 Trust-IoV grid package for the workstation (research harness, validation split only).

Layout mirrors the laptop tree the harness expects (harness at scratch/hcfediov_v2, V1 code and data at
workstation/HCFedIoV_seed42_all), so the harness runs unchanged.
Usage: python hpc/prepare_trust_grid16.py [--zip] [--episode]
--episode (tier 16E, user decision 2026-12-18): every run on the episode partition."""
import argparse, hashlib, json, shutil, sys, zipfile
from itertools import product
from pathlib import Path

DACN = Path(__file__).resolve().parents[1]
EPISODE = '--episode' in sys.argv
NAME = 'HCFedIoV_TrustGrid16E' if EPISODE else 'HCFedIoV_TrustGrid16'
PKG = DACN / 'workstation' / NAME
REL = DACN / 'workstation' / 'releases' / ('trust_grid16E' if EPISODE else 'trust_grid16')
PART = {'partition': 'episode', 'episode_len': 3} if EPISODE else {}
TPL = DACN / 'hpc' / 'templates' / 'trust_grid16'
V1 = DACN / 'workstation' / 'HCFedIoV_seed42_all'
HARNESS = DACN / 'scratch' / 'hcfediov_v2'

V4 = {"cb": True, "compress": "int8_topk", "compress_down": "int8_topk", "ema": 0.0, "calibrate": True,
      "proto_fraction": 0.25, "label": "multi"}
CELLS = [('mixed', '0.1', 256, 20), ('StandardGRU', '0.1', 0, 10),
         ('StandardMLP', '0.01', 0, 10), ('StandardMLP', '0.1', 0, 10), ('StandardMLP', '0.5', 0, 10)]


def jobs():
    out = []
    for model, alpha, max_train, eval_stride in CELLS:          # costliest cells first
        for batch in (32, 64):
            for cd in (0, 1):
                base = dict(local_batch=batch, train_stride=1, consensus=bool(cd), **PART)
                common = dict(method='fednh', dataset='trustiov', clients=100, alpha=alpha, model=model, mode='valtail',
                              seed=42, max_train=max_train, eval_stride=eval_stride)
                for sm, rs, px in product((0, 1), repeat=3):
                    ov = dict(V4, **base)
                    if model == 'mixed':
                        ov.update(shared_aux='StandardMLP', aux_weight=0.5)
                    if sm:
                        ov.update(server_opt='momentum', server_lr=1.0, server_momentum=0.9)
                    if rs:
                        ov.update(fedrs=0.5)
                    if px:
                        ov.update(prox_mu=0.01)
                    out.append(dict(common, overrides=ov,
                                    name=f'{model}_a{alpha}_V4_b{batch}_cd{cd}_sm{sm}_rs{rs}_px{px}'))
                out.append(dict(common, overrides=dict(base, label='multi'), name=f'{model}_a{alpha}_FEDNH_b{batch}_cd{cd}'))
    assert len(out) == 180 and len({j['name'] for j in out}) == 180
    return out


def copy(src, rel):
    dst = PKG / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', action='store_true'); p.add_argument('--episode', action='store_true'); a = p.parse_args()
    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)
    copy(HARNESS / 'harness.py', 'scratch/hcfediov_v2/harness.py')
    copy(HARNESS / 'compress.py', 'scratch/hcfediov_v2/compress.py')
    for f in ('backbones.py', 'benchmark.py', 'hcfediov.py', 'hcfediov_benchmark.py'):
        copy(V1 / 'src' / f, f'workstation/HCFedIoV_seed42_all/src/{f}')
    copy(V1 / 'hcfediov_settings.json', 'workstation/HCFedIoV_seed42_all/hcfediov_settings.json')
    for f in ('trust_iov_train.csv', 'trust_iov_test.csv'):
        copy(V1 / 'data/processed' / f, f'workstation/HCFedIoV_seed42_all/data/processed/{f}')
    for alpha in ('0.01', '0.1', '0.5'):
        f = f'client_indices_dirichlet_alpha_{alpha}.json'
        copy(V1 / 'data/federated_partitions/trustiov/k100' / f, f'workstation/HCFedIoV_seed42_all/data/federated_partitions/trustiov/k100/{f}')
    copy(TPL / 'grid_runner.py', 'grid_runner.py')
    copy(TPL / 'check_gpu.py', 'check_gpu.py')
    copy(TPL / 'report.py', 'grid/report.py')
    copy(TPL / 'grid.sbatch', 'jobs/grid.sbatch')
    copy(TPL / 'submit.sh', 'submit.sh')
    copy(TPL / 'README.md', 'README.md')
    copy(DACN / 'workstation/HCFedIoV_V4_seed42_all/private.env.sh', 'private.env.sh')
    copy(HARNESS / ('tier16E_CRITERIA.md' if EPISODE else 'tier16_CRITERIA.md'), 'grid/CRITERIA.md')
    if EPISODE:   # episode partition: the project's Dirichlet partitioner (provenance copy) is applied to episodes
        rel = 'Data_Clients/federated_partitions/provenance/partitioner_original.py'
        copy(DACN / rel, rel)
        edit = lambda rel, a, b: (PKG / rel).write_text((PKG / rel).read_text(encoding='utf-8').replace(a, b), encoding='utf-8', newline='\n')
        assert '"label": "multi", "local_batch": 32' in (PKG / 'check_gpu.py').read_text(encoding='utf-8')
        edit('check_gpu.py', '"label": "multi", "local_batch": 32', '"label": "multi", "partition": "episode", "episode_len": 3, "local_batch": 32')
        edit('README.md', 'official row partition.', 'EPISODE partition (Dirichlet over episodes, episode_len 3; tier 16E).')
        edit('README.md', '# HC-FedIoV tier-16 Trust-IoV grid', '# HC-FedIoV tier-16E Trust-IoV grid (episode partition)')
        edit('jobs/grid.sbatch', '--job-name=trust_grid16', '--job-name=trust_grid16E')
        edit('submit.sh', 'tier-16 ', 'tier-16E (episode partition) ')
    (PKG / 'grid/jobs.json').write_text(json.dumps(jobs(), indent=1))
    for f in PKG.rglob('*'):   # Unix line endings for shell scripts
        if f.suffix in ('.sh', '.sbatch'):
            f.write_bytes(f.read_bytes().replace(b'\r\n', b'\n'))
    files = sorted(f for f in PKG.rglob('*') if f.is_file())
    lines = [f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(PKG).as_posix()}' for f in files]
    (PKG / 'SHA256SUMS').write_text('\n'.join(lines) + '\n', newline='\n')
    print(f'package: {PKG} ({len(files)} files)')
    if a.zip:
        REL.mkdir(parents=True, exist_ok=True)
        z = REL / f'{NAME}.zip'
        with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(PKG.rglob('*')):
                if f.is_file() and not any(part in ('results', 'results_pilot', 'results_smoke', 'logs', 'control')
                                           for part in f.relative_to(PKG).parts):
                    zf.write(f, f'{NAME}/{f.relative_to(PKG).as_posix()}')
        digest = hashlib.sha256(z.read_bytes()).hexdigest()
        (REL / f'{NAME}.zip.sha256').write_text(f'{digest}  {NAME}.zip\n', newline='\n')
        print(f'zip: {z} sha256 {digest}')


if __name__ == '__main__':
    main()
