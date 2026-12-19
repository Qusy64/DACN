"""Tier 11: episode partition vs row partition, HC-FedIoV V4 calibrated, Trust-IoV, valtail. Criteria: tier11_CRITERIA.md."""
import json, statistics as st
from pathlib import Path
H = Path(__file__).resolve().parent
CELLS = ['trustiov_k100_a0.01_StandardMLP', 'trustiov_k100_a0.01_mixed', 'trustiov_k100_a0.1_StandardMLP',
         'trustiov_k100_a0.1_mixed', 'trustiov_k100_a0.5_mixed', 'trustiov_k10_a0.01_StandardGRU', 'trustiov_k10_a0.5_Standard1DCNN']
SEEDS = (42, 1042, 2042)
def path(label, part, cell, seed):
    if part == 'episode':
        return H / f"tier11/{cell}_{'EPBIN' if label == 'binary' else 'EPMULTI'}_s{seed}.json"
    if label == 'binary':
        return H / (f'tier9/{cell}_V4BIN_s42.json' if seed == 42 else f'tier11/{cell}_ROWBIN_s{seed}.json')
    return H / (f'tier7/{cell}_V4.json' if seed == 42 else f'tier7/{cell}_V4_s{seed}.json')
def load(p):
    if not p.exists(): return None
    d = json.loads(p.read_text()); h = d['history']
    curve = [r['cal_global']['macro_f1'] for r in h]; last = h[-1]
    rec = last['cal_global']['per_class_recall']
    att = [v for k, v in rec.items() if k != 'BENIGN']
    shuf = last.get('idshuf_cal_global', {}).get('macro_f1')
    mcc = last['cal_global'].get('mcc')
    return dict(f1=curve[-1], mcc=mcc, falls=sum(1 for a, b in zip(curve, curve[1:]) if a - b > 0.05),
                att=st.mean(att), shuf=None if shuf is None else curve[-1] - shuf, part=d.get('partition', {}))
for label in ('binary', 'multi'):
    print(f'\n===== {label} =====')
    print('%-34s %-15s %-15s %-8s %-11s %-11s' % ('cell', 'rows F1', 'episode F1', 'diff', 'att rec r/e', 'IDdrop r/e'))
    R, E = [], []
    for cell in CELLS:
        r = [load(path(label, 'rows', cell, s)) for s in SEEDS]; e = [load(path(label, 'episode', cell, s)) for s in SEEDS]
        pairs = [(a, b) for a, b in zip(r, e) if a and b]
        if not pairs: print(f'{cell:34s} (pending)'); continue
        R += [a for a, _ in pairs]; E += [b for _, b in pairs]
        m = lambda xs, k: st.mean(x[k] for x in xs if x[k] is not None) if any(x[k] is not None for x in xs) else float('nan')
        ra, ea = [a for a, _ in pairs], [b for _, b in pairs]
        print('%-34s %.3f (n=%d)     %.3f           %+.3f   %.2f / %.2f   %.2f / %.2f' % (cell, m(ra, 'f1'), len(pairs), m(ea, 'f1'),
              m(ea, 'f1') - m(ra, 'f1'), m(ra, 'att'), m(ea, 'att'), m(ra, 'shuf'), m(ea, 'shuf')))
    if not R: continue
    mean = lambda xs, k: st.mean(x[k] for x in xs if x[k] is not None)
    d = mean(E, 'f1') - mean(R, 'f1')
    mcc_ok = all(x['mcc'] is not None for x in R + E)
    print(f'MEAN over {len(R)} pairs: rows {mean(R, "f1"):.3f} -> episode {mean(E, "f1"):.3f} ({d:+.3f}); '
          + (f'MCC {mean(R, "mcc"):.3f} -> {mean(E, "mcc"):.3f}; ' if mcc_ok else 'MCC n/a for old rows runs; ')
          + f'falls {sum(x["falls"] for x in R)} -> {sum(x["falls"] for x in E)}')
    print('criterion 1 (>= +0.05):', 'PASS' if d >= 0.05 else 'FAIL',
          '| criterion 2 (MCC higher):', ('PASS' if mean(E, 'mcc') > mean(R, 'mcc') else 'FAIL') if mcc_ok else 'n/a',
          '| criterion 3 (falls not higher):', 'PASS' if sum(x['falls'] for x in E) <= sum(x['falls'] for x in R) else 'FAIL')
