"""Tier 9: HC-FedIoV V4 calibrated on Trust-IoV with the binary IsAttacking label (seed 42, tail validation).

Scoping run, our method only. Reference: the same cells and seed with the 4-class label (tier-8 V4 rerun with the
Trustor-shuffle diagnostic). The two Macro-F1 values are over different label sets, so they are shown side by side,
not as a gain.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CELLS = ['k100_a0.01_StandardMLP', 'k100_a0.01_mixed', 'k100_a0.1_StandardMLP', 'k100_a0.1_mixed',
         'k100_a0.5_mixed', 'k10_a0.01_StandardGRU', 'k10_a0.5_Standard1DCNN']


def load(path):
    return json.load(open(path)) if path.exists() else None


def falls(d, scope):
    c = np.array([r[scope]['macro_f1'] for r in d['history']])
    return int((-np.diff(c) > 0.05).sum()), c[-5:].std()


print(f"{'cell':26}{'4cls cal':>9}{'bin cal':>9}{'bin anc':>9}{'ATTACK rec':>11}{'BENIGN rec':>11}"
      f"{'falls':>6}{'last5 sd':>9}{'ID drop 4cls':>13}{'ID drop bin':>12}")
rows = []
for cell in CELLS:
    m, b = load(HERE / f'tier8/trustiov_{cell}_V4D_s42.json'), load(HERE / f'tier9/trustiov_{cell}_V4BIN_s42.json')
    if not b:
        print(f'{cell:26}  (pending)'); continue
    hb, hm = b['history'][-1], m['history'][-1]
    rec = hb['cal_global']['per_class_recall']
    f, sd = falls(b, 'cal_global')
    dm = hm['cal_global']['macro_f1'] - hm['idshuf_cal_global']['macro_f1']
    db = hb['cal_global']['macro_f1'] - hb['idshuf_cal_global']['macro_f1']
    rows.append((hm['cal_global']['macro_f1'], hb['cal_global']['macro_f1'], hb['global']['macro_f1'], rec['ATTACK'],
                 rec['BENIGN'], f, dm, db))
    print(f"{cell:26}{hm['cal_global']['macro_f1']:9.3f}{hb['cal_global']['macro_f1']:9.3f}{hb['global']['macro_f1']:9.3f}"
          f"{rec['ATTACK']:11.3f}{rec['BENIGN']:11.3f}{f:6d}{sd:9.3f}{dm:+13.3f}{db:+12.3f}")
if rows:
    r = np.array(rows)
    print(f"\nmean over {len(rows)} cells: 4-class cal {r[:, 0].mean():.3f} | binary cal {r[:, 1].mean():.3f} "
          f"(anchor {r[:, 2].mean():.3f}) | ATTACK recall {r[:, 3].mean():.3f} | falls {int(r[:, 5].sum())} | "
          f"ID drop 4-class {r[:, 6].mean():+.3f} vs binary {r[:, 7].mean():+.3f}")
