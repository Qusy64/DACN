"""Tier 7: HC-FedIoV V4 calibrated vs V4 + federated reputation consensus (Trust-IoV, tail validation).

Pre-set criteria (fixed before the runs):
  1. mean final calibrated Macro-F1 over the Trust cells rises by >= 0.03;
  2. total falls > 0.05 between consecutive rounds (calibrated head) do not exceed V4's.
"""
import glob, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING']


def curve(h, scope):
    return np.array([r[scope]['macro_f1'] for r in h])


def stats(d, scope):
    c = curve(d['history'], scope)
    drops = -np.diff(c)
    return dict(final=c[-1], last5=c[-5:].mean(), maxdrop=max(0.0, drops.max()), falls=int((drops > 0.05).sum()),
                recall=d['history'][-1][scope]['per_class_recall'])


rows = []
for f in sorted(glob.glob(str(HERE / 'tier7/*_V4.json'))):
    g = f.replace('_V4.json', '_V4B.json')
    if not Path(g).exists():
        continue
    a, b = json.load(open(f)), json.load(open(g))
    cell = Path(f).name.replace('trustiov_', '').replace('_V4.json', '')
    rows.append((cell, {s: stats(a, s) for s in ('cal_global', 'global')}, {s: stats(b, s) for s in ('cal_global', 'global')}, b.get('consensus')))

print(f"{'cell':28}{'V4 cal':>8}{'+B cal':>8}{'diff':>7}{'V4 anc':>8}{'+B anc':>8}{'last5 V4':>9}{'+B':>7}{'falls V4':>9}{'+B':>4}")
for cell, a, b, _ in rows:
    print(f"{cell:28}{a['cal_global']['final']:8.3f}{b['cal_global']['final']:8.3f}{b['cal_global']['final'] - a['cal_global']['final']:+7.3f}"
          f"{a['global']['final']:8.3f}{b['global']['final']:8.3f}{a['cal_global']['last5']:9.3f}{b['cal_global']['last5']:7.3f}"
          f"{a['cal_global']['falls']:9d}{b['cal_global']['falls']:4d}")
if rows:
    fa = np.mean([a['cal_global']['final'] for _, a, _, _ in rows]); fb = np.mean([b['cal_global']['final'] for _, _, b, _ in rows])
    na = sum(a['cal_global']['falls'] for _, a, _, _ in rows); nb = sum(b['cal_global']['falls'] for _, _, b, _ in rows)
    print(f"\nmean final calibrated: V4 {fa:.3f}  V4+B {fb:.3f}  diff {fb - fa:+.3f}  | falls>0.05: V4 {na}  V4+B {nb}")
    print(f"criterion 1 (diff >= 0.03): {'PASS' if fb - fa >= 0.03 else 'FAIL'};  criterion 2 (falls not more): {'PASS' if nb <= na else 'FAIL'}")
    print('\nper-class recall at the final round (calibrated):')
    for cell, a, b, _ in rows:
        ra, rb = a['cal_global']['recall'], b['cal_global']['recall']
        print(f"  {cell:28}" + '  '.join(f"{c[:6]} {ra[c]:.2f}->{rb[c]:.2f}" for c in CLASSES))
    print('\nconsensus one-off cost per cell:', {cell: c for cell, _, _, c in rows})
print(f'\n{len(rows)} of 7 cell pairs finished')
