"""Tier-4 local screen: prototype-pass subsampling (PS) and server-side classifier calibration (Cal) on V3 without EMA.

Each tier-4 run reports two scopes of the same training run: 'global' (anchor head) and 'cal_global' (server-calibrated
head). Variant C = V3 no-EMA, PSC = V3 no-EMA with proto_fraction 0.25. Also checks that C reproduces tier-3 raw_global.
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
T3, T4 = HERE / 'tier3', HERE / 'tier4'


def load(p):
    return json.loads(p.read_text())['history'] if p.exists() else None


def curve(h, key):
    return [r[key]['macro_f1'] for r in h]


def max_drop(c):
    return max([max(c[:i]) - c[i] for i in range(1, len(c))] + [0.0])


def mean(h, key, skip_first=True):
    rows = h[1:] if skip_first and len(h) > 1 else h
    return st.mean(r[key] for r in rows)


cells = sorted({p.name.replace('_PSC', '_X').replace('_C', '_X') for p in T4.glob('*_C*.json') if 'verify' not in p.name})
print(f"{'cell':44s} {'V3':>6s} {'V3+Cal':>7s} {'PS':>6s} {'PS+Cal':>7s} | maxdrop V3/Cal/PS/PSCal | t3 match")
rows = []
for cell in cells:
    c, ps = load(T4 / cell.replace('_X', '_C')), load(T4 / cell.replace('_X', '_PSC'))
    if c is None or ps is None:
        print(f'{cell:44s} pending'); continue
    t3name = cell.replace('_X', '_E05D1') if 'mixed' not in cell else cell.replace('_mixed_X', '_mixed_V3')
    t3 = load(T3 / t3name)
    match = '--' if t3 is None else str(all(abs(a - b) < 1e-12 for a, b in zip(curve(t3, 'raw_global'), curve(c, 'global'))))
    f = [curve(c, 'global'), curve(c, 'cal_global'), curve(ps, 'global'), curve(ps, 'cal_global')]
    rows.append((cell, c, ps, f))
    print(f"{cell:44s} {f[0][-1]:.3f} {f[1][-1]:7.3f} {f[2][-1]:.3f} {f[3][-1]:7.3f} | "
          f"{max_drop(f[0]):.3f}/{max_drop(f[1]):.3f}/{max_drop(f[2]):.3f}/{max_drop(f[3]):.3f} | {match}")
    if 'mixed' in cell:
        for tag, h in (('C', c), ('PSC', ps)):
            r = h[-1]
            print(f"    {tag:3s} group {r['group_only']['macro_f1']:.3f} aux {r['aux_only']['macro_f1']:.3f} | "
                  f"cal group {r['cal_group_only']['macro_f1']:.3f} cal aux {r['cal_aux_only']['macro_f1']:.3f}")

print('\nCost per client per round (mean over rounds 2..R; single-thread jobs, 8 in parallel, so absolute times are noisy)')
print(f"{'cell':44s} {'var':4s} {'train s':>8s} {'proto s':>8s} {'comp s':>7s} {'client s':>8s} | {'server s':>8s} {'calib s':>8s} | {'up KB':>7s} {'down KB':>7s}")
for cell, c, ps, _ in rows:
    for tag, h in (('C', c), ('PSC', ps)):
        print(f"{cell:44s} {tag:4s} {mean(h, 'client_train_s_mean'):8.3f} {mean(h, 'client_proto_s_mean'):8.4f} "
              f"{mean(h, 'client_compress_s_mean'):7.4f} {mean(h, 'client_s_mean'):8.3f} | {mean(h, 'server_s'):8.3f} "
              f"{mean(h, 'server_calib_s'):8.3f} | {mean(h, 'upload_bytes_mean') / 1e3:7.1f} {mean(h, 'download_bytes_mean') / 1e3:7.1f}")

if rows:
    print('\nSummary over cells (final Macro-F1 differences)')
    for lab, i, j in (('Cal - V3', 1, 0), ('PS - V3', 2, 0), ('PS+Cal - V3', 3, 0), ('PS+Cal - PS', 3, 2)):
        d = [f[i][-1] - f[j][-1] for _, _, _, f in rows]
        print(f"  {lab:12s} up {sum(x > 0.01 for x in d)} down {sum(x < -0.01 for x in d)} tie {sum(abs(x) <= 0.01 for x in d)}  "
              f"mean {st.mean(d):+.4f}  min {min(d):+.3f}  max {max(d):+.3f}")
    ratio = [mean(ps, 'client_proto_s_mean') / mean(c, 'client_proto_s_mean') for _, c, ps, _ in rows]
    share = [mean(c, 'client_proto_s_mean') / mean(c, 'client_s_mean') for _, c, _, _ in rows]
    cut = [1 - mean(ps, 'client_s_mean') / mean(c, 'client_s_mean') for _, c, ps, _ in rows]
    print(f"  proto pass time PS/V3: mean {st.mean(ratio):.2f} (min {min(ratio):.2f}, max {max(ratio):.2f}); "
          f"proto share of V3 client time: mean {st.mean(share):.2f}; client time cut: mean {st.mean(cut):+.2f}")
