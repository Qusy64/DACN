"""Stage-3 screen summary: final macro-F1, stability, collapse flag and bytes per variant.

Pre-registered selection rule (stated before results):
  1. drop runs at or below the majority-class level (+0.01) and runs whose final macro-F1 is
     more than 0.03 below the best variant of the same cell;
  2. among survivors prefer the smallest largest round-to-round drop, then fewer drops > 0.05;
  3. ties -> fewer bytes.
"""
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


@lru_cache(None)
def majority_level(dataset, clients, alpha, max_train, eval_stride):
    import harness
    _, evaluation, _, classes = harness.build_data(dataset, clients, alpha, 'val', max_train, eval_stride)
    counts = np.bincount(harness.labels_of(evaluation), minlength=len(classes))
    p = counts.max() / counts.sum()
    return float(2 * p / (1 + p) / len(classes))


def stats(values):
    v = np.asarray(values, float)
    d = np.diff(v)
    return dict(final=v[-1], peak=v.max(), peak_to_final=v.max() - v[-1],
                max_drop=float(max(0.0, -d.min())) if len(d) else 0.0, drops05=int((d < -0.05).sum()))


def main(directory):
    cells = defaultdict(dict)
    for f in sorted(Path(directory).glob('*.json')):
        if f.name == 'summary.json':
            continue
        run = json.loads(f.read_text())
        a = run['args']
        cell = f"{a['dataset']}_k{a['clients']}_a{a['alpha']}_{a['model']}"
        variant = f.stem[len(cell) + 1:]
        h = run['history']
        row = stats([r['global']['macro_f1'] for r in h])
        row['up_mb'] = np.mean([r['upload_bytes_mean'] for r in h]) / 1e6
        row['down_mb'] = np.mean([r['download_bytes_mean'] for r in h]) / 1e6
        row['collapse'] = majority_level(a['dataset'], a['clients'], a['alpha'], a['max_train'], a['eval_stride'])
        row['curve'] = [r['global']['macro_f1'] for r in h]
        if 'group_only' in h[-1]:
            row['group_only'] = h[-1]['group_only']['macro_f1']
            row['aux_only'] = h[-1]['aux_only']['macro_f1']
        cells[cell][variant] = row
    for cell, rows in cells.items():
        best = max(r['final'] for r in rows.values())
        level = next(iter(rows.values()))['collapse']
        print(f"\n== {cell}  (majority-class level {level:.3f})")
        print(f"{'variant':16} {'final':>6} {'peak':>6} {'pk-fin':>6} {'maxdrop':>7} {'dr>.05':>6} {'up MB':>7} {'down MB':>7}  flag")
        survivors = []
        for name in sorted(rows):
            r = rows[name]
            flag = 'COLLAPSE' if r['final'] <= r['collapse'] + 0.01 else ('LOW' if r['final'] < best - 0.03 else 'ok')
            if flag == 'ok':
                survivors.append((r['max_drop'], r['drops05'], r['up_mb'] + r['down_mb'], name))
            extra = f"  group={r['group_only']:.3f} aux={r['aux_only']:.3f}" if 'group_only' in r else ''
            print(f"{name:16} {r['final']:6.3f} {r['peak']:6.3f} {r['peak_to_final']:6.3f} {r['max_drop']:7.3f} "
                  f"{r['drops05']:6d} {r['up_mb']:7.3f} {r['down_mb']:7.3f}  {flag}{extra}")
        if survivors:
            print('  rule pick:', min(survivors)[-1])
    Path(directory, 'summary.json').write_text(json.dumps(cells, indent=1, default=float))


if __name__ == '__main__':
    main(sys.argv[1])
