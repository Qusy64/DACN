"""Tier-16 grid runner: worker processes share one GPU; finished outputs are skipped, so a resubmission resumes.

Create the file STOP in the package root to let running jobs finish without starting new ones."""
import argparse, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT / 'scratch' / 'hcfediov_v2' / 'harness.py'


def command(job, args, out):
    max_train, eval_stride = job['max_train'], job['eval_stride']
    if args.smoke:   # local packaging check only
        max_train, eval_stride = 32, 40
    cmd = [sys.executable, '-B', str(HARNESS), '--method', job['method'], '--overrides', json.dumps(job['overrides']),
           '--dataset', job['dataset'], '--alpha', job['alpha'], '--model', job['model'], '--clients', str(job['clients']),
           '--mode', job['mode'], '--seed', str(job['seed']), '--max_train', str(max_train), '--eval_stride', str(eval_stride),
           '--threads', str(args.threads), '--device', args.device, '--out', str(out)]
    if args.rounds:
        cmd += ['--rounds', str(args.rounds)]
    return cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', required=True)
    p.add_argument('--results', default='results')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', default='cuda')
    p.add_argument('--rounds', type=int, default=0, help='0 = protocol default (30 for Trust-IoV)')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    jobs = json.loads((ROOT / args.jobs).read_text())
    if args.limit:
        jobs = jobs[:args.limit]
    res = ROOT / args.results
    res.mkdir(parents=True, exist_ok=True)
    total, start = len(jobs), time.time()
    done = {'n': sum((res / f"{j['name']}.json").exists() for j in jobs)}
    print(f'{total} jobs, {done["n"]} already finished, {args.workers} workers on {args.device}', flush=True)

    def go(job):
        out = res / f"{job['name']}.json"
        if out.exists():
            return
        if (ROOT / 'STOP').exists():
            print(f"STOP file present, not starting {job['name']}", flush=True)
            return
        t = time.time()
        with (res / f"{job['name']}.log").open('w') as log:
            code = subprocess.run(command(job, args, out), stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        done['n'] += out.exists()
        print(f"[{done['n']}/{total}] {job['name']}: exit {code}, {time.time() - t:.0f}s "
              f"(elapsed {(time.time() - start) / 3600:.2f}h)", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(go, jobs))
    missing = [j['name'] for j in jobs if not (res / f"{j['name']}.json").exists()]
    print(f'finished: {total - len(missing)}/{total}; missing: {len(missing)}', flush=True)
    for name in missing[:20]:
        print('  missing', name, flush=True)


if __name__ == '__main__':
    main()
