"""Tier 13 report: centralized ceiling (pooled) and label-balanced partition vs tier-11 Dirichlet references."""
import json, os, re
import numpy as np
W = {'StandardMLP': 16, 'Standard1DCNN': 16, 'StandardGRU': 16, 'LightweightBERT': 16, 'EXLSTM': 16, 'DAGSNet': 20}
def load(f):
    if not os.path.exists(f): return None
    return json.load(open(f))['history']
def partial(log):   # last logged round of a running job
    rows = [l for l in open(log) if l.startswith('r')]
    m = re.search(r'r\s*(\d+) global=([\d.]+) cal_global=([\d.]+)', rows[-1]); return int(m[1]), float(m[2]), float(m[3])
def summ(h):
    c = [r['cal_global']['macro_f1'] for r in h]; g = [r['global']['macro_f1'] for r in h]
    falls = sum(1 for a, b in zip(c, c[1:]) if a - b > 0.05)
    return dict(cal=c[-1], glob=g[-1], best=max(c), best_r=int(np.argmax(c)) + 1, falls=falls,
                rec={k[:6]: round(v, 2) for k, v in h[-1]['cal_global']['per_class_recall'].items()})
print('D1 centralized ceiling (pooled windows, 30 epochs, same recipe)')
C = {}
for m in W:
    h = load(f'tier13/pool_{m}.json')
    if h is None:
        r, g, c = partial(f'tier13/pool_{m}.log'); C[m] = c
        print(f'  {m:16s} RUNNING round {r}: cal {c:.3f} global {g:.3f}'); continue
    s = summ(h); C[m] = s['cal']
    print(f"  {m:16s} cal {s['cal']:.3f} global {s['glob']:.3f} best {s['best']:.3f}@{s['best_r']} falls {s['falls']} recall {s['rec']}")
h = load('tier13/pool_StandardMLP_cap128.json'); s = summ(h)
print(f"  MLP cap128        cal {s['cal']:.3f} global {s['glob']:.3f} best {s['best']:.3f} recall {s['rec']}")
Cmix = sum(C[m] * W[m] for m in W) / 100
print(f'  C_mixed (fleet-weighted) {Cmix:.3f}')
print('Dirichlet references (tier 11, final cal) and balanced partition')
ref = {}
for fl, alphas in (('StandardMLP', ('0.01', '0.1')), ('mixed', ('0.01', '0.1', '0.5'))):
    vals = []
    for a in alphas:
        s = summ(load(f'tier11/trustiov_k100_a{a}_{fl}_EPMULTI_s42.json')); vals.append(s['cal'])
        print(f"  {fl:11s} alpha {a:4s} cal {s['cal']:.3f} falls {s['falls']} recall {s['rec']}")
    ref[fl] = float(np.mean(vals))
    s = summ(load(f'tier13/balanced_{fl}.json'))
    print(f"  {fl:11s} BALANCED   cal {s['cal']:.3f} global {s['glob']:.3f} best {s['best']:.3f} falls {s['falls']} recall {s['rec']}")
    Cf = C['StandardMLP'] if fl == 'StandardMLP' else Cmix
    F, B = ref[fl], s['cal']
    print(f"  -> C {Cf:.3f}  F {F:.3f}  B {B:.3f}  R1 C<0.60: {Cf < 0.60}  C-F {Cf - F:+.3f}  S {(B - F) / (Cf - F) if Cf - F >= 0.05 else float('nan'):.2f}  C-B {Cf - B:+.3f}")
