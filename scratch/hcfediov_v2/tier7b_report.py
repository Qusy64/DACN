"""Tier 7, three seeds: HC-FedIoV V4 calibrated vs V4 + federated reputation consensus (Trust-IoV, tail validation).

Criteria fixed before tier 7 (unchanged):
  1. mean final calibrated Macro-F1 over the Trust cells (now averaged over seeds) rises by >= 0.03;
  2. total falls > 0.05 between consecutive rounds (calibrated head) do not exceed V4's.
"""
import glob, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (42, 1042, 2042)


def stats(path, scope):
    h = json.load(open(path))['history']
    c = np.array([r[scope]['macro_f1'] for r in h])
    d = -np.diff(c)
    return c[-1], c[-5:].mean(), int((d > 0.05).sum())


cells = sorted({re.sub(r'_V4B?(_s\d+)?\.json$', '', Path(f).name) for f in glob.glob(str(HERE / 'tier7/*.json'))})
table, missing = [], 0
for cell in cells:
    per = defaultdict(dict)
    for seed in SEEDS:
        suffix = '' if seed == 42 else f'_s{seed}'
        a, b = HERE / f'tier7/{cell}_V4{suffix}.json', HERE / f'tier7/{cell}_V4B{suffix}.json'
        if a.exists() and b.exists():
            per[seed] = {'V4': {s: stats(a, s) for s in ('cal_global', 'global')},
                         'B': {s: stats(b, s) for s in ('cal_global', 'global')}}
        else:
            missing += 1
    if per:
        table.append((cell.replace('trustiov_', ''), per))

print(f"{'cell':26}{'seeds':>6}{'V4 cal':>8}{'+B cal':>8}{'diff':>7}{'  per-seed diff':<26}{'anc diff':>9}{'falls':>9}")
all_a, all_b, all_aa, all_ab, fa, fb = [], [], [], [], 0, 0
for cell, per in table:
    da = [per[s]['V4']['cal_global'][0] for s in per]; db = [per[s]['B']['cal_global'][0] for s in per]
    aa = [per[s]['V4']['global'][0] for s in per]; ab = [per[s]['B']['global'][0] for s in per]
    fA = sum(per[s]['V4']['cal_global'][2] for s in per); fB = sum(per[s]['B']['cal_global'][2] for s in per)
    diffs = ' '.join(f'{y - x:+.3f}' for x, y in zip(da, db))
    print(f"{cell:26}{len(per):6d}{np.mean(da):8.3f}{np.mean(db):8.3f}{np.mean(db) - np.mean(da):+7.3f}  {diffs:<24}"
          f"{np.mean(ab) - np.mean(aa):+9.3f}{fA:5d}->{fB:<3d}")
    if len(per) == len(SEEDS):
        all_a.append(np.mean(da)); all_b.append(np.mean(db)); all_aa.append(np.mean(aa)); all_ab.append(np.mean(ab))
        fa += fA; fb += fB
if all_a:
    d = np.mean(all_b) - np.mean(all_a)
    print(f"\ncells with all 3 seeds: {len(all_a)}")
    print(f"mean final calibrated: V4 {np.mean(all_a):.3f}  V4+B {np.mean(all_b):.3f}  diff {d:+.3f}"
          f"  | anchor diff {np.mean(all_ab) - np.mean(all_aa):+.3f}  | falls>0.05: V4 {fa}  V4+B {fb}")
    print(f"criterion 1 (diff >= 0.03): {'PASS' if d >= 0.03 else 'FAIL'};  criterion 2 (falls not more): {'PASS' if fb <= fa else 'FAIL'}")
print(f'missing seed pairs: {missing}')
