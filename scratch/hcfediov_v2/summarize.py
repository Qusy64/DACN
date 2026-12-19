"""Summarize harness runs: final macro-F1 and trajectory statistics per scope."""
import json, sys
from pathlib import Path
import numpy as np


def traj(values):
    v = np.asarray(values, dtype=float)
    diffs = np.diff(v)
    peak_drop = max((v[:i + 1].max() - v[i:].min() for i in range(len(v))), default=0.0)
    return dict(final=float(v[-1]), first=float(v[0]), gain=float(v[-1] - v[0]), decreases=int((diffs < 0).sum()),
                largest_drop=float(-diffs.min()) if len(diffs) and diffs.min() < 0 else 0.0,
                peak_to_later=float(max(0.0, peak_drop)))


def headline(run):
    """Deployed predictor per method: group/global model for averaging methods, private heads for V1."""
    h = run['history']
    if 'global' in h[-1]:
        return 'global', [r['global']['macro_f1'] for r in h]
    return 'private', [r['private']['macro_f1'] for r in h]


def load(directory):
    rows = {}
    for f in sorted(Path(directory).glob('*.json')):
        run = json.loads(f.read_text())
        scope, values = headline(run)
        row = dict(scope=scope, **traj(values))
        last = run['history'][-1]
        if 'private' in last:
            row['private_final'] = last['private']['macro_f1']
        if 'private_nearest_prototype' in last:
            row['proto_diag_final'] = last['private_nearest_prototype']['macro_f1']
        row['by_group'] = last.get('by_group_global') or last.get('by_group_private')
        row['elapsed_s'] = run['elapsed_s']
        rows[f.stem] = row
    return rows


if __name__ == '__main__':
    rows = load(sys.argv[1])
    keys = sorted(rows)
    print(f"{'run':52} {'scope':7} {'final':>6} {'gain':>6} {'dec':>3} {'maxdrop':>7} {'pk2lat':>6} {'priv':>6}")
    for k in keys:
        r = rows[k]
        print(f"{k:52} {r['scope']:7} {r['final']:6.3f} {r['gain']:+6.3f} {r['decreases']:3d} {r['largest_drop']:7.3f} {r['peak_to_later']:6.3f} {r.get('private_final', float('nan')):6.3f}")
