"""Run a grid of harness jobs with a few parallel workers; skip finished outputs."""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
def job_cmd(j):
    return [sys.executable, '-B', str(HERE / 'harness.py'), '--method', j['method'], '--overrides', json.dumps(j.get('overrides', {})),
            '--dataset', j['dataset'], '--alpha', j['alpha'], '--model', j['model'], '--clients', str(j.get('clients', 100)),
            '--mode', j['mode'], '--seed', str(j['seed']), '--max_train', str(j['max_train']), '--eval_stride', str(j['eval_stride']),
            '--threads', '1', '--out', str(HERE / j['out'])]
def go(j):
    out = HERE / j['out']
    if out.exists(): return j['out'], 'skip', 0
    log = out.with_suffix('.log'); log.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with log.open('w') as f:
        code = subprocess.run(job_cmd(j), stdout=f, stderr=subprocess.STDOUT).returncode
    return j['out'], code, time.time() - t
if __name__ == '__main__':
    jobs = json.loads(Path(sys.argv[1]).read_text()); workers = int(sys.argv[2])
    with ThreadPoolExecutor(workers) as ex:
        for name, code, dt in ex.map(go, jobs):
            print(f'{name}: {code} {dt:.0f}s', flush=True)
