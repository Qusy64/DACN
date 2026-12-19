"""Tier-21 report: episode partition, E512 vs E64, AWS and GEN vs E64 (rules in tier21_CRITERIA.md)."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
AL = ('0.01', '0.1', '0.5')
def score(v, a):
    p = HERE / f'tier21/StandardMLP_a{a}_V4_{v}.json'
    if not p.exists(): return None
    d = json.loads(p.read_text()); c = d['history'][-1]['cal_global']
    return c['macro_f1'], {k[:5]: round(x, 2) for k, x in c['per_class_recall'].items()}
res = {v: [score(v, a) for a in AL] for v in ('E512', 'E64', 'AWS', 'GEN')}
for v, r in res.items():
    m = [x[0] if x else float('nan') for x in r]
    print(f'{v:<5}', '  '.join(f'{x:6.3f}' for x in m), f' mean {np.nanmean(m):.3f}', ' recall a0.01', r[0][1] if r[0] else '-')
def rule(v, ref, q1=False):
    m = [x[0] if x else None for x in res[v]]; r = [x[0] for x in res[ref]]
    if None in m: return 'incomplete'
    g = [a - b for a, b in zip(m, r)]
    if q1: ok = np.mean(g) >= 0.03 and min(g) >= -0.02
    else: ok = (g[0] >= 0.05 and g[1] >= -0.02 and g[2] >= -0.02) or (np.mean(g) >= 0.03 and min(g) >= -0.02)
    return ('PASS' if ok else 'FAIL') + ' gains ' + ' '.join(f'{x:+.3f}' for x in g)
print('Q1 E64 vs E512:', rule('E64', 'E512', True))
for v in ('AWS', 'GEN'): print(f'Q2 {v} vs E64:', rule(v, 'E64'))
