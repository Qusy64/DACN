"""Tier 17 report: skew-aware local steps (batch / truncate) vs tier-15 V4 batch 64 stride 1, MLP."""
import json
import numpy as np
def get(path):
    d = json.load(open(path)); h = d['history']; s = [r['cal_global']['macro_f1'] for r in h]
    return dict(f1=s[-1], best=max(s), falls=sum(1 for x, y in zip(s, s[1:]) if x - y > 0.05),
                rec={k[:6]: round(v, 2) for k, v in h[-1]['cal_global']['per_class_recall'].items()},
                tr=float(np.mean([r['client_train_s_mean'] for r in h])), steps=d['partition'].get('local_steps_per_round_total'),
                full=d['partition'].get('full_steps_per_round_total'))
res = {}
for a in ('0.01', '0.1', '0.5'):
    ref = get(f'tier15/StandardMLP_a{a}_V4_b64_st1.json')
    print(f"alpha {a:4s} reference      {ref['f1']:.3f}  falls {ref['falls']}  train s {ref['tr']:.3f}  recall {ref['rec']}")
    for m in ('batch', 'truncate'):
        r = get(f'tier17/StandardMLP_a{a}_V4_b64_st1_skew{m}.json'); res[(a, m)] = r['f1'] - ref['f1']
        print(f"           {m:9s}      {r['f1']:.3f} ({r['f1'] - ref['f1']:+.3f})  falls {r['falls']}  train s {r['tr']:.3f} "
              f"({r['tr'] / ref['tr'] - 1:+.0%})  steps {r['steps']}/{r['full']}  recall {r['rec']}")
for m in ('batch', 'truncate'):
    ok = res[('0.01', m)] >= 0.05 and res[('0.1', m)] >= -0.02 and res[('0.5', m)] >= -0.02
    print(f"{m}: promising = {ok}")
