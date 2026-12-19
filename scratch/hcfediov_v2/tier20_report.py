"""Tier-20 report: single-class-client mechanisms vs the tier-15 V4 reference (rules in tier20_CRITERIA.md)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ALPHAS = ('0.01', '0.1', '0.5')
VARIANTS = ('RS', 'FIX', 'AWS', 'GEN')


def load(path):
    p = HERE / path
    return json.loads(p.read_text()) if p.exists() else None


def final(d):
    return d['history'][-1]['cal_global']


ref = {a: load(f'tier15/StandardMLP_a{a}_V4_b64_st1.json') for a in ALPHAS}
print('cell      ' + '  '.join(f'a{a:>5}' for a in ALPHAS) + '    mean  verdict')
r = [final(ref[a])['macro_f1'] for a in ALPHAS]
print('REF       ' + '  '.join(f'{v:6.3f}' for v in r) + f'  {np.mean(r):6.3f}')
for v in VARIANTS:
    ds = {a: load(f'tier20/StandardMLP_a{a}_V4_{v}.json') for a in ALPHAS}
    if any(d is None for d in ds.values()):
        print(f'{v:<8}  incomplete'); continue
    m = [final(ds[a])['macro_f1'] for a in ALPHAS]
    g = [x - y for x, y in zip(m, r)]
    rule1 = g[0] >= 0.05 and g[1] >= -0.02 and g[2] >= -0.02
    rule2 = np.mean(g) >= 0.03 and min(g) >= -0.02
    target = m[0] >= 0.50 and m[1] >= 0.65 and m[2] >= 0.65
    print(f'{v:<8}  ' + '  '.join(f'{x:6.3f}' for x in m) + f'  {np.mean(m):6.3f}  '
          + ('PROMISING' if rule1 or rule2 else 'not promising') + (' | TARGET MET' if target else ''))
    print('   gain   ' + '  '.join(f'{x:+6.3f}' for x in g) + f'  {np.mean(g):+6.3f}')

print('\nalpha 0.01 detail: per-class recall (calibrated), anchor cosine off-diagonal mean, eval-prototype cosine off-diagonal mean, seconds')
for v in ('REF',) + VARIANTS:
    d = ref['0.01'] if v == 'REF' else load(f'tier20/StandardMLP_a0.01_V4_{v}.json')
    if d is None:
        continue
    rec = {k[:5]: round(x, 2) for k, x in final(d)['per_class_recall'].items()}
    diag = d.get('diag') or {}
    off = lambda M: float(np.mean(np.array(M)[~np.eye(len(M), dtype=bool)])) if M else float('nan')
    ac = off(diag.get('anchor_cos'))
    ep = off((diag.get('StandardMLP') or {}).get('eval_proto_cos'))
    print(f'{v:<5} {rec}  anchors {ac:5.2f}  eval-protos {ep:5.2f}  {d["elapsed_s"]:.0f}s')
gen = load('tier20/StandardMLP_a0.01_V4_GEN.json')
if gen:
    print('\nGEN one-time bytes:', {k: v for k, v in gen['partition'].items() if k.startswith('gen_')})
