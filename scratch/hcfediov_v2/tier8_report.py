"""Tier 8, three seeds: HC-FedIoV V4 calibrated vs V4 + direction A (Trust-only training-time context replacement,
p = 0.5, own BENIGN rows or own column means). Trust-IoV, tail validation.

Criteria fixed before the run:
  1. mean final calibrated Macro-F1 over the 7 Trust cells, averaged over 3 seeds, rises by >= 0.03 (V4 from tier 7);
  2. total falls > 0.05 between consecutive rounds (calibrated head) do not exceed V4's;
  3. ID-dependence check: with the Trustor column permuted across evaluation rows, the calibrated drop of V4+A
     (seed 42) exceeds the drop of V4 (seed 42, tier-8 rerun with the diagnostic) by at most 0.03 on average.
Determinism check: the tier-8 V4 rerun must reproduce tier-7 V4 seed 42 exactly.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (42, 1042, 2042)
CELLS = ['k100_a0.01_StandardMLP', 'k100_a0.01_mixed', 'k100_a0.1_StandardMLP', 'k100_a0.1_mixed',
         'k100_a0.5_mixed', 'k10_a0.01_StandardGRU', 'k10_a0.5_Standard1DCNN']
CLASSES = ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING']


def load(path):
    return json.load(open(path)) if path.exists() else None


def curve(d, scope):
    return np.array([r[scope]['macro_f1'] for r in d['history']])


def falls(c):
    return int((-np.diff(c) > 0.05).sum())


def v4_path(cell, seed):
    return HERE / ('tier7/trustiov_' + cell + ('_V4.json' if seed == 42 else f'_V4_s{seed}.json'))


def a_path(cell, seed):
    return HERE / f'tier8/trustiov_{cell}_V4A_s{seed}.json'


print(f"{'cell':26}{'n':>3}{'V4 cal':>8}{'+A cal':>8}{'diff':>7}  {'per-seed diff':<24}{'anc diff':>9}{'falls':>9}")
mA, mB, aA, aB, fA, fB, complete, missing = [], [], [], [], 0, 0, 0, 0
recall = {c: [[], []] for c in CLASSES}
for cell in CELLS:
    pairs = [(load(v4_path(cell, s)), load(a_path(cell, s))) for s in SEEDS]
    pairs = [(x, y) for x, y in pairs if x and y]
    missing += len(SEEDS) - len(pairs)
    if not pairs:
        print(f'{cell:26}  0  (pending)'); continue
    ca = [curve(x, 'cal_global')[-1] for x, _ in pairs]; cb = [curve(y, 'cal_global')[-1] for _, y in pairs]
    ga = [curve(x, 'global')[-1] for x, _ in pairs]; gb = [curve(y, 'global')[-1] for _, y in pairs]
    fa = sum(falls(curve(x, 'cal_global')) for x, _ in pairs); fb = sum(falls(curve(y, 'cal_global')) for _, y in pairs)
    diffs = ' '.join(f'{b - a:+.3f}' for a, b in zip(ca, cb))
    print(f"{cell:26}{len(pairs):3d}{np.mean(ca):8.3f}{np.mean(cb):8.3f}{np.mean(cb) - np.mean(ca):+7.3f}  {diffs:<24}"
          f"{np.mean(gb) - np.mean(ga):+9.3f}{fa:5d}->{fb:<3d}")
    for x, y in pairs:
        for c in CLASSES:
            recall[c][0].append(x['history'][-1]['cal_global']['per_class_recall'][c])
            recall[c][1].append(y['history'][-1]['cal_global']['per_class_recall'][c])
    if len(pairs) == len(SEEDS):
        complete += 1
        mA.append(np.mean(ca)); mB.append(np.mean(cb)); aA.append(np.mean(ga)); aB.append(np.mean(gb)); fA += fa; fB += fb

if mA:
    d = np.mean(mB) - np.mean(mA)
    print(f'\ncells with all 3 seeds: {complete}/{len(CELLS)}')
    print(f'mean final calibrated: V4 {np.mean(mA):.3f}  V4+A {np.mean(mB):.3f}  diff {d:+.3f}'
          f'  | anchor diff {np.mean(aB) - np.mean(aA):+.3f}  | falls>0.05: V4 {fA}  V4+A {fB}')
    print(f"criterion 1 (diff >= 0.03): {'PASS' if d >= 0.03 else 'FAIL'};  "
          f"criterion 2 (falls not more): {'PASS' if fB <= fA else 'FAIL'}")
    print('mean calibrated recall V4 -> V4+A: ' + ', '.join(
        f'{c} {np.mean(recall[c][0]):.2f}->{np.mean(recall[c][1]):.2f}' for c in CLASSES))

print('\nID-dependence (seed 42, final round, calibrated; drop = normal - Trustor permuted)')
drops, same = [], []
for cell in CELLS:
    t7, ref, a = load(v4_path(cell, 42)), load(HERE / f'tier8/trustiov_{cell}_V4D_s42.json'), load(a_path(cell, 42))
    if ref and t7:
        same.append(all(r1['cal_global']['macro_f1'] == r2['cal_global']['macro_f1']
                        for r1, r2 in zip(t7['history'], ref['history'])))
    if ref and a:
        hr, ha = ref['history'][-1], a['history'][-1]
        dr = hr['cal_global']['macro_f1'] - hr['idshuf_cal_global']['macro_f1']
        da = ha['cal_global']['macro_f1'] - ha['idshuf_cal_global']['macro_f1']
        drops.append(da - dr)
        print(f'{cell:26} V4 drop {dr:+.3f}   V4+A drop {da:+.3f}   extra {da - dr:+.3f}')
if drops:
    e = float(np.mean(drops))
    print(f'mean extra drop over {len(drops)} cells: {e:+.3f}  ->  criterion 3 (<= 0.03): {"PASS" if e <= 0.03 else "FAIL"}')
if same:
    print(f'determinism (tier-8 V4 rerun == tier-7 V4, seed 42): {sum(same)}/{len(same)} identical')
print(f'missing seed pairs: {missing}')
