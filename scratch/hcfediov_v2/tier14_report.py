"""Tier 14 report: local batch 512 vs 64 for V4 calibrated and plain FedNH (Trust-IoV, row partition, K=100, seed 42)."""
import json
import numpy as np
cells = [('StandardMLP', '0.01'), ('StandardMLP', '0.1'), ('StandardMLP', '0.5'), ('StandardGRU', '0.1'), ('mixed', '0.1')]
def get(model, a, meth, b):
    h = json.load(open(f'tier14/{model}_a{a}_{meth}_b{b}.json'))['history']
    key = 'cal_global' if meth == 'V4' else 'global'
    s = [r[key]['macro_f1'] for r in h]
    return dict(f1=s[-1], best=max(s), falls=sum(1 for x, y in zip(s, s[1:]) if x - y > 0.05),
                rec={k[:6]: round(v, 2) for k, v in h[-1][key]['per_class_recall'].items()},
                cs=float(np.mean([r['client_s_mean'] for r in h])), up=h[-1]['upload_bytes_mean'] / 1e3)
D = {'V4': [], 'FEDNH': []}; gap64 = []
print(f"{'cell':22s} {'method':6s} {'b512':>6s} {'b64':>6s} {'delta':>6s}  falls512/64  client s/round 512/64  recall b64")
for m, a in cells:
    r = {}
    for meth in ('V4', 'FEDNH'):
        x, y = get(m, a, meth, 512), get(m, a, meth, 64); r[meth] = (x, y); D[meth].append(y['f1'] - x['f1'])
        print(f"{m + ' a' + a:22s} {meth:6s} {x['f1']:6.3f} {y['f1']:6.3f} {y['f1'] - x['f1']:+6.3f}  {x['falls']:>4d}/{y['falls']:<4d}     {x['cs']:6.2f}/{y['cs']:6.2f}        {y['rec']}")
    gap64.append(r['V4'][1]['f1'] - r['FEDNH'][1]['f1'])
mv, mf = np.mean(D['V4']), np.mean(D['FEDNH']); dd = np.mean(np.array(D['V4']) - np.array(D['FEDNH']))
print(f"Q1 mean delta: V4 {mv:+.3f}  FedNH {mf:+.3f}  -> helps everyone: {mv >= 0.03 and mf >= 0.03}")
print(f"Q2 mean(dV4 - dFedNH) {dd:+.3f} -> {'V4 gains more' if dd >= 0.03 else 'FedNH gains more' if dd <= -0.03 else 'similar'}")
print(f"Q3 V4 - FedNH at b64 per cell {np.round(gap64, 3).tolist()} -> ahead in {sum(g > 0 for g in gap64)}/5")
