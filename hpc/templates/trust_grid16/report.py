"""Tier-16 report: full factorial table and the pre-set selection rules of CRITERIA.md.
Usage: python report.py [results_dir]   (default: results next to this file's package root)"""
import json, sys
from itertools import product
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results'
CELLS = [('StandardMLP', '0.01'), ('StandardMLP', '0.1'), ('StandardMLP', '0.5'), ('StandardGRU', '0.1'), ('mixed', '0.1')]
BASES = [(64, 0), (64, 1), (32, 0), (32, 1)]
MECHS = list(product((0, 1), repeat=3))   # (server momentum, FedRS, FedProx)
CEILING = {'StandardMLP': 0.756, 'StandardGRU': 0.718, 'mixed': 0.775}


def name(model, a, meth, b, cd, m=None):
    s = f'{model}_a{a}_{meth}_b{b}_cd{cd}'
    return s + (f'_sm{m[0]}_rs{m[1]}_px{m[2]}' if m is not None else '')


def load(n, meth):
    f = RES / f'{n}.json'
    if not f.exists():
        return None
    d = json.loads(f.read_text()); h = d['history']; key = 'cal_global' if meth == 'V4' else 'global'
    s = [r[key]['macro_f1'] for r in h]
    return dict(f1=s[-1], best=max(s), falls=sum(1 for x, y in zip(s, s[1:]) if x - y > 0.05),
                rec={k[:6]: round(v, 2) for k, v in h[-1][key]['per_class_recall'].items()},
                cs=float(np.mean([r['client_s_mean'] for r in h])), up=float(np.mean([r['upload_bytes_mean'] for r in h])),
                cons=d.get('consensus', {}))


def config(meth, b, cd, m=None):
    runs = [load(name(mo, a, meth, b, cd, m), meth) for mo, a in CELLS]
    if any(r is None for r in runs):
        return None
    return dict(M=float(np.mean([r['f1'] for r in runs])), falls=sum(r['falls'] for r in runs), cells=[r['f1'] for r in runs],
                runs=runs, cs=float(np.mean([r['cs'] for r in runs])))


def tag(m):
    return '+'.join(n for n, on in zip(('server momentum', 'FedRS', 'FedProx'), m) if on) or 'none'


print(f'results: {RES}')
print('Full factorial (final-round Macro-F1 per cell: MLP a0.01, MLP a0.1, MLP a0.5, GRU a0.1, mixed a0.1)')
table = {}
for b, cd in BASES:
    print(f'\n== batch {b}, Consensus_Discrepancy {"on" if cd else "off"}')
    c = config('FEDNH', b, cd); table[('FEDNH', b, cd, None)] = c
    print(f"  {'FedNH':42s} " + ('incomplete' if c is None else f"M {c['M']:.3f} falls {c['falls']:2d} cells {np.round(c['cells'], 3).tolist()} client s {c['cs']:.2f}"))
    for m in MECHS:
        c = config('V4', b, cd, m); table[('V4', b, cd, m)] = c
        print(f"  {'V4 + ' + tag(m):42s} " + ('incomplete' if c is None else f"M {c['M']:.3f} falls {c['falls']:2d} cells {np.round(c['cells'], 3).tolist()} client s {c['cs']:.2f}"))

ok = all(v is not None for v in table.values())
print('\nSelection (tier16_CRITERIA.md)' + ('' if ok else ' -- INCOMPLETE grid, rules applied only where data exist'))
P = {}
for b, cd in BASES:
    v, f = table[('V4', b, cd, (0, 0, 0))], table[('FEDNH', b, cd, None)]
    if v and f:
        P[(b, cd)] = (v['M'] + f['M']) / 2
        print(f'  Step 1 P(batch {b}, CD {cd}) = {P[(b, cd)]:.3f}')
ref = (64, 0)
if ref not in P:
    sys.exit('reference base incomplete')
passing = [k for k in P if k != ref and P[k] - P[ref] >= 0.03]
base = max(passing, key=P.get) if passing else ref
print(f'  -> chosen base: batch {base[0]}, Consensus_Discrepancy {"on" if base[1] else "off"}')
plain = table[('V4', *base, (0, 0, 0))]
kept, single = [], {}
for i, mech in enumerate(('server momentum', 'FedRS', 'FedProx')):
    m = tuple(int(j == i) for j in range(3)); c = table[('V4', *base, m)]
    if c is None:
        continue
    gain, g01, dfalls = c['M'] - plain['M'], c['cells'][0] - plain['cells'][0], c['falls'] - plain['falls']
    keep = ((gain >= 0.02) or (g01 >= 0.05 and gain >= -0.01)) and dfalls <= 3
    print(f'  Step 2 {mech:16s} mean gain {gain:+.3f}, alpha 0.01 gain {g01:+.3f}, extra falls {dfalls:+d} -> {"KEEP" if keep else "drop"}')
    if keep:
        kept.append(i); single[m] = c
if not kept:
    final = (0, 0, 0)
else:
    combo = tuple(int(j in kept) for j in range(3)); best_single = max(single, key=lambda k: single[k]['M'])
    c = table[('V4', *base, combo)]
    if len(kept) > 1 and c is not None and c['M'] >= single[best_single]['M'] - 0.01 and c['falls'] - plain['falls'] <= 3:
        final = combo
    else:
        final = best_single
fc = table[('V4', *base, final)]
print(f'  Step 3 chosen V4 configuration: {tag(final)} on the chosen base: M {fc["M"]:.3f}, falls {fc["falls"]}')
print('  per cell vs ceiling:')
for (mo, a), r in zip(CELLS, fc['runs']):
    print(f'    {mo:12s} a{a:4s} {r["f1"]:.3f} (ceiling {CEILING[mo]:.3f}, gap {CEILING[mo] - r["f1"]:+.3f}) recall {r["rec"]}')
fn = table[('FEDNH', *base, None)]
print(f'  FedNH on the chosen base: M {fn["M"]:.3f}; chosen V4 - FedNH = {fc["M"] - fn["M"]:+.3f}')
print(f'  instructor target 0.6: {"reached" if fc["M"] >= 0.6 else "not reached"} on the 5-cell mean')
