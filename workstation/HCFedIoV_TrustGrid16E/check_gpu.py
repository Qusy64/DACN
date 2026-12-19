"""Job-start check: CUDA must be available, every backbone must run on the GPU, and the CPU-GPU difference of a short
pilot is recorded. Exits non-zero (and the job stops) if CUDA is missing or the GPU pilot fails."""
import json, subprocess, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT / 'scratch' / 'hcfediov_v2' / 'harness.py'
if not torch.cuda.is_available():
    sys.exit('CUDA is not available on this node; stopping (the grid must not run on CPU only).')
print('torch', torch.__version__, 'device', torch.cuda.get_device_name(0), flush=True)
V4 = {"cb": True, "compress": "int8_topk", "compress_down": "int8_topk", "ema": 0.0, "calibrate": True,
      "proto_fraction": 0.25, "label": "multi", "partition": "episode", "episode_len": 3, "local_batch": 32, "train_stride": 1, "consensus": True,
      "server_opt": "momentum", "server_lr": 1.0, "server_momentum": 0.9, "fedrs": 0.5, "prox_mu": 0.01}
out = ROOT / 'results_pilot'
out.mkdir(exist_ok=True)
pilots = [('mlp_cuda', 'StandardMLP', 'cuda', 2, V4), ('mlp_cpu', 'StandardMLP', 'cpu', 2, V4),
          ('mixed_cuda', 'mixed', 'cuda', 1, dict(V4, shared_aux='StandardMLP', aux_weight=0.5))]
scores = {}
for name, model, device, rounds, ov in pilots:
    cmd = [sys.executable, '-B', str(HARNESS), '--method', 'fednh', '--overrides', json.dumps(ov), '--dataset', 'trustiov',
           '--alpha', '0.1', '--model', model, '--clients', '100', '--mode', 'valtail', '--seed', '42', '--rounds', str(rounds),
           '--max_train', '32', '--eval_stride', '40', '--threads', '2', '--device', device, '--out', str(out / f'{name}.json')]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    (out / f'{name}.log').write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-4000:], flush=True)
        sys.exit(f'pilot {name} failed with exit {r.returncode}; stopping')
    h = json.loads((out / f'{name}.json').read_text())['history'][-1]
    scores[name] = h['cal_global']['macro_f1']
    print(f'pilot {name}: calibrated Macro-F1 after {rounds} round(s) = {scores[name]:.4f}', flush=True)
print(f"CPU-GPU difference after 2 rounds (MLP pilot): {abs(scores['mlp_cuda'] - scores['mlp_cpu']):.4f}", flush=True)
