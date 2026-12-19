"""Stability audit of local runs: anchor head ('global') vs server-calibrated head ('cal_global'), validation split."""
import json, glob, sys
import numpy as np
def st(c):
    d = np.diff(c); return dict(final=c[-1], maxdrop=float(max(0, -d.min())), falls=float(np.clip(-d, 0, None).sum()), n05=int((d < -0.05).sum()))
pattern = sys.argv[1] if len(sys.argv) > 1 else 'tier4/*_PSC*.json'
rows = []
for f in sorted(glob.glob(pattern)):
    h = json.load(open(f))['history']
    a = st([r['global']['macro_f1'] for r in h])
    c = st([r['cal_global']['macro_f1'] for r in h]) if 'cal_global' in h[0] else None
    rows.append((f, a, c))
    print(f"{f.split('/')[-1][:48]:48} anchor final {a['final']:.3f} maxdrop {a['maxdrop']:.3f} falls {a['falls']:.3f} n>.05 {a['n05']}"
          + (f" | cal final {c['final']:.3f} maxdrop {c['maxdrop']:.3f} falls {c['falls']:.3f} n>.05 {c['n05']}" if c else ''))
A = [r[1] for r in rows]; Cc = [r[2] for r in rows if r[2]]
m = lambda L, k: np.mean([x[k] for x in L])
print(f"\nMEAN over {len(rows)} runs: anchor final {m(A,'final'):.3f} maxdrop {m(A,'maxdrop'):.3f} falls {m(A,'falls'):.3f} total n>.05 {sum(x['n05'] for x in A)}"
      + (f" | cal final {m(Cc,'final'):.3f} maxdrop {m(Cc,'maxdrop'):.3f} falls {m(Cc,'falls'):.3f} total n>.05 {sum(x['n05'] for x in Cc)}" if Cc else ''))
