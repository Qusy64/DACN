"""Tier 15 report: train stride 1 vs 2 at local batch 64 (tier 14 reference), V4 calibrated and plain FedNH."""
import json
import numpy as np
cells = [('StandardMLP', '0.01'), ('StandardMLP', '0.1'), ('StandardMLP', '0.5'), ('StandardGRU', '0.1'), ('mixed', '0.1')]
def get(path, meth):
    d = json.load(open(path)); h = d['history']; key = 'cal_global' if meth == 'V4' else 'global'
    s = [r[key]['macro_f1'] for r in h]
    return dict(f1=s[-1], falls=sum(1 for x, y in zip(s, s[1:]) if x - y > 0.05), win=d['train_windows'],
                rec={k[:6]: round(v, 2) for k, v in h[-1][key]['per_class_recall'].items()},
                cs=float(np.mean([r['client_s_mean'] for r in h])))
D = {'V4': [], 'FEDNH': []}; gap = []
print(f"{'cell':18s} {'method':6s} {'b512':>6s} {'st2':>6s} {'st1':>6s} {'delta':>6s} falls st2/st1 client s st2/st1  recall st1")
for m, a in cells:
    r = {}
    for meth in ('V4', 'FEDNH'):
        z = get(f'tier14/{m}_a{a}_{meth}_b512.json', meth); x = get(f'tier14/{m}_a{a}_{meth}_b64.json', meth)
        y = get(f'tier15/{m}_a{a}_{meth}_b64_st1.json', meth); r[meth] = y; D[meth].append(y['f1'] - x['f1'])
        print(f"{m + ' a' + a:18s} {meth:6s} {z['f1']:6.3f} {x['f1']:6.3f} {y['f1']:6.3f} {y['f1'] - x['f1']:+6.3f}   {x['falls']}/{y['falls']}      {x['cs']:.2f}/{y['cs']:.2f}       {y['rec']}")
    gap.append(r['V4']['f1'] - r['FEDNH']['f1'])
mv, mf = np.mean(D['V4']), np.mean(D['FEDNH']); dd = np.mean(np.array(D['V4']) - np.array(D['FEDNH']))
print(f"Q1 mean delta: V4 {mv:+.3f} FedNH {mf:+.3f} -> helps everyone: {mv >= 0.03 and mf >= 0.03}")
print(f"Q2 mean(dV4 - dFedNH) {dd:+.3f} -> {'V4 gains more' if dd >= 0.03 else 'FedNH gains more' if dd <= -0.03 else 'similar'}")
print(f"Q3 V4 - FedNH at stride 1 {np.round(gap, 3).tolist()} -> ahead in {sum(g > 0 for g in gap)}/5")
