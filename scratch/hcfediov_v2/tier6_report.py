"""Tier-6 audit: logit blend (1-lam)*anchor + lam*calibrated on identical trained models (validation split).
Pre-registered criteria for a fix: clearly fewer round-to-round falls > 0.05 than the V4 default
calibration, and mean final Macro-F1 not below the anchor head."""
import json, glob
import numpy as np
KEYS = [('anchor', 'global'), ('V4 cal', 'cal_global'), ('blend 0.25', 'blend0.25_global'), ('blend 0.5', 'blend0.5_global'),
        ('blend 0.75', 'blend0.75_global')]
def st(c):
    d = np.diff(c); return dict(final=c[-1], auc=float(np.mean(c)), maxdrop=float(max(0, -d.min())),
                                falls=float(np.clip(-d, 0, None).sum()), n05=int((d < -0.05).sum()))
runs = sorted(glob.glob('tier6/*_PSCB*.json'))
S = {name: [] for name, _ in KEYS}
print(f"{'run':42}" + ''.join(f'{n:>22}' for n, _ in KEYS))
print(' ' * 42 + ''.join(f'{"final/maxdrop/n>.05":>22}' for _ in KEYS))
for f in runs:
    h = json.load(open(f))['history']
    line = f"{f.split(chr(92))[-1].split('/')[-1].replace('_PSCB', '')[:42]:42}"
    for name, key in KEYS:
        s = st([r[key]['macro_f1'] for r in h]); S[name].append(s)
        line += f"{s['final']:>10.3f}/{s['maxdrop']:.3f}/{s['n05']:d}"
    print(line)
print(f'\nSUMMARY over {len(runs)} runs (validation split, local subsampled data)')
print(f"{'variant':16}{'mean final':>11}{'mean AUC':>10}{'mean maxdrop':>14}{'mean sum falls':>16}{'total n>.05':>13}{'runs w/ fall>.05':>18}")
for name, _ in KEYS:
    L = S[name]
    print(f"{name:16}{np.mean([x['final'] for x in L]):>11.3f}{np.mean([x['auc'] for x in L]):>10.3f}{np.mean([x['maxdrop'] for x in L]):>14.3f}"
          f"{np.mean([x['falls'] for x in L]):>16.3f}{sum(x['n05'] for x in L):>13d}{sum(x['n05'] > 0 for x in L):>18d}")
