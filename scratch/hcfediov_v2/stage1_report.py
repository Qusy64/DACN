"""Stage 1 validation summary: variants side by side per (dataset, alpha, fleet)."""
import json, sys
from pathlib import Path
from summarize import load

ORDER = ['v1', 'core', 'core_cb', 'core_cb_fedrs', 'core_cb_fedrs_replay_kd', 'anchors_only']
rows = load(sys.argv[1] if len(sys.argv) > 1 else 'stage1')
cells = {}
for name, r in rows.items():
    ds, a, fleet, variant = name.split('_', 3)
    cells.setdefault((ds, a, fleet), {})[variant] = r
print('Headline scope: group/global model for averaging variants, private heads for v1 and anchors_only.')
print('Each entry: final | round1->final gain | decreases | largest peak-to-later decline. [p=private final]')
for key in sorted(cells):
    print(f'\n{key[0]} {key[1]} {key[2]}')
    for v in ORDER:
        r = cells[key].get(v)
        if r is None:
            continue
        p = f" p={r['private_final']:.3f}" if 'private_final' in r and r['scope'] == 'global' else ''
        print(f"  {v:26} {r['scope']:7} final={r['final']:.3f} gain={r['gain']:+.3f} dec={r['decreases']:2d} pk2lat={r['peak_to_later']:.3f}{p}")
    if key[2] == 'mixed':
        best = max((v for v in cells[key] if v != 'v1'), key=lambda v: cells[key][v]['final'])
        print(f"  by backbone ({best}):", {k.replace('Standard','S').replace('LightweightBERT','BERT')[:8]: round(x, 3) for k, x in (cells[key][best]['by_group'] or {}).items()})
summary = {f'{k[0]}|{k[1]}|{k[2]}': {v: {kk: vv for kk, vv in r.items() if kk != 'by_group'} for v, r in d.items()} for k, d in cells.items()}
Path('stage1_summary.json').write_text(json.dumps(summary, indent=1))
