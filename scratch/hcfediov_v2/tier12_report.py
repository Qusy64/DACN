"""Tier 12 report: episode partition + federated consensus, with/without vehicle IDs (criteria in tier12_CRITERIA.md)."""
import json, os
import numpy as np
CELLS = ['k100_a0.01_StandardMLP', 'k100_a0.1_StandardMLP', 'k100_a0.01_mixed', 'k100_a0.1_mixed', 'k100_a0.5_mixed']
PATH = {'EP': 'tier11/trustiov_{}_EPMULTI_s42.json', 'CNX': 'tier12/trustiov_{}_EPCNX_s42.json', 'CN': 'tier12/trustiov_{}_EPCN_s42.json'}


def load(v, c):
    p = PATH[v].format(c)
    if not os.path.exists(p):
        return None
    d = json.load(open(p)); h = d.get('round_history') or d['history']
    f = np.array([r['cal_global']['macro_f1'] for r in h])
    last = h[-1]
    rec = dict(last['cal_global']['per_class_recall'])
    shuf = last.get('idshuf_cal_global', {}).get('macro_f1') if isinstance(last.get('idshuf_cal_global'), dict) else None
    return dict(final=f[-1], last5=f[-5:].mean(), falls=int(np.sum(np.diff(f) < -0.05)), rec=rec, shuf=shuf,
                cons=d.get('consensus', {}), feats=len(d['partition'].get('features', [])) or 7, up=np.mean([r['upload_bytes_mean'] for r in h]))


R = {v: {c: load(v, c) for c in CELLS} for v in PATH}
print(f"{'cell':26s} {'EP (IDs)':>9s} {'CN (IDs)':>9s} {'CNX (noID)':>10s}  CNX-EP  CN-EP  falls EP/CN/CNX  ID-shuffle EP/CN")
for c in CELLS:
    g = lambda v, k: (R[v][c] or {}).get(k)
    fmt = lambda x: f'{x:.3f}' if isinstance(x, (float, np.floating)) else '  -  '
    d1 = g('CNX', 'final') - g('EP', 'final') if g('CNX', 'final') is not None and g('EP', 'final') is not None else None
    d2 = g('CN', 'final') - g('EP', 'final') if g('CN', 'final') is not None and g('EP', 'final') is not None else None
    print(f"{c:26s} {fmt(g('EP','final')):>9s} {fmt(g('CN','final')):>9s} {fmt(g('CNX','final')):>10s}  "
          f"{(f'{d1:+.3f}' if d1 is not None else '  -  '):>6s} {(f'{d2:+.3f}' if d2 is not None else '  -  '):>6s}  "
          f"{g('EP','falls')}/{g('CN','falls')}/{g('CNX','falls')}        {fmt(g('EP','shuf'))}/{fmt(g('CN','shuf'))}")
done = [c for c in CELLS if all(R[v][c] for v in PATH)]
print(f'\n{len(done)} of {len(CELLS)} cells complete for all three variants')
if done:
    m = {v: np.mean([R[v][c]['final'] for c in done]) for v in PATH}
    fl = {v: sum(R[v][c]['falls'] for c in done) for v in PATH}
    print('mean final calibrated Macro-F1:', {k: round(float(x), 3) for k, x in m.items()})
    print(f"C1 (CNX - EP >= +0.03): {m['CNX'] - m['EP']:+.3f} -> {'PASS' if m['CNX'] - m['EP'] >= 0.03 else 'FAIL'}")
    print(f"C2 (falls CNX <= EP): {fl['CNX']} vs {fl['EP']} -> {'PASS' if fl['CNX'] <= fl['EP'] else 'FAIL'}")
    print(f"CN - EP (reported): {m['CN'] - m['EP']:+.3f};  target 0.6 reached by CNX in {sum(R['CNX'][c]['final'] >= 0.6 for c in done)} of {len(done)} cells")
    print('\nper-class recall at the final round (EP -> CN -> CNX):')
    for c in done:
        print(f'  {c:26s}', '  '.join(f"{k[:6]} {R['EP'][c]['rec'][k]:.2f}->{R['CN'][c]['rec'][k]:.2f}->{R['CNX'][c]['rec'][k]:.2f}" for k in R['EP'][c]['rec']))
    print('\nconsensus one-off cost:', {c: R['CNX'][c]['cons'] for c in done})
    print('mean upload bytes per round:', {c: (round(R['EP'][c]['up']), round(R['CNX'][c]['up'])) for c in done})
