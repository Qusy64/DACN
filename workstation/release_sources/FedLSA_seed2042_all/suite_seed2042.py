"""Submit or run FedLSA seed 2042, including all six backbones in one job."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent


def helpers(root):
    spec = importlib.util.spec_from_file_location('suite_package_manage', root / 'tools/manage.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases(root, helper, model):
    document = helper.read_json(root / "scenarios.json")
    models = {"StandardMLP": 36, "Standard1DCNN": 36, "StandardGRU": 36,
              "LightweightBERT": 72, "EXLSTM": 48, "DAGSNet": 72}
    expected = {(m, d, k, a) for m in models for d in ("ciciov", "trustiov")
                for k in (10, 100) for a in ("0.5", "0.1", "0.01")}
    entries = document["scenarios"]
    if document["seed"] != 2042 or document["method"] != "FedLSA" or document["wall_hours"] != models:
        raise ValueError("Invalid FedLSA campaign")
    if len(entries) != 72 or {(c["model"], c["dataset"], c["clients"], c["alpha"]) for c in entries} != expected:
        raise ValueError("Expected all 72 unique configurations")
    for c in entries:
        if (c["seed"] != 2042 or c["batch_size"] != (64 if c["model"] == "DAGSNet" else 512)
                or c["rounds"] != (10 if c["dataset"] == "ciciov" else 30)
                or c["id"] != f"{c['dataset']}_k{c['clients']}_alpha_{c['alpha']}"):
            raise ValueError("Invalid scenario settings")
    if model == "all":
        selected = []
        for backbone in models:
            for case in entries:
                if case["model"] == backbone:
                    selected.append({**case, "id": f"{backbone.lower()}_{case['id']}"})
        return selected, 72
    return [c for c in entries if c["model"] == model], models[model]


def verify_package(root, python):
    subprocess.run([python, str(root / 'tools/manage.py'), 'verify-package',
                    '--root', str(root)], check=True)


def submit(root, model):
    root = root.resolve()
    h = helpers(root)
    python = os.environ.get('DACN_PYTHON', '')
    account = os.environ.get('DACN_SLURM_ACCOUNT', '')
    if not python or not Path(python).is_file():
        raise ValueError('Set DACN_PYTHON to the existing venv interpreter')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', account) or 'REPLACE' in account:
        raise ValueError('Set DACN_SLURM_ACCOUNT in private.env.sh')
    verify_package(root, python)
    subprocess.run([python, str(root / 'check_environment.py')], check=True)
    selected, hours = cases(root, h, model)
    if shutil.disk_usage(root).free < 10 * 1024 ** 3:
        raise ValueError('Less than 10 GiB free; refusing submission')
    control = root.parent / '.fedsa_submission_control'
    control.mkdir(exist_ok=True)
    lock = control / 'submit.lock'
    lock.mkdir()  # Share the original individual-launcher submission lock.
    try:
        last = control / 'last_submission.json'
        legacy = root.parent / 'FedSA_DAGSNet_seed42/control/last_submission.json'
        if legacy.exists() and time.time() - h.read_json(legacy)['epoch'] < 3600:
            raise ValueError('University policy: wait one hour after the earlier FedSA submission')
        if last.exists() and time.time() - h.read_json(last)['epoch'] < 3600:
            raise ValueError('University policy: wait at least one hour between submissions')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        run_id = f'suite_seed2042_{model.lower()}_{stamp}_{uuid.uuid4().hex[:8]}'
        directory = h.run_path(root, run_id)
        directory.mkdir(parents=True)
        source = directory / 'source'
        source.mkdir()
        shutil.copyfile(Path(__file__), source / 'suite_seed2042.py')
        # Reuse the verified original resource/environment prefix verbatim.
        original = (root / 'jobs/run.sbatch').read_text(encoding='utf-8')
        original = original.replace("#SBATCH --time=36:00:00", f"#SBATCH --time={hours}:00:00")
        prefix = original.split('RUN_ID="$1"', 1)[0]
        if prefix == original:
            raise ValueError('Original Slurm template no longer matches this extension')
        script = source / 'suite.sbatch'
        script.write_text(prefix + '"$DACN_PYTHON" -u "$ROOT/runs/$1/source/suite_seed2042.py" '
                          '_run --root "$ROOT" --run-id "$1"\n', encoding='utf-8', newline='\n')
        metadata = dict(state='PREPARED', run_id=run_id, suite=True, method='FedLSA',
                        model=model, seed=2042, scenarios=selected, created_utc=h.utc(),
                        coordinator_sha256=h.digest(source / 'suite_seed2042.py'),
                        slurm_script_sha256=h.digest(script))
        h.write_json(directory / 'submission.json', metadata)
        command = ['sbatch', '--parsable', '--account', account, '--chdir', str(root),
                   '--output', str(directory / 'slurm.out'), '--error', str(directory / 'slurm.err'),
                   str(script), run_id]
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True)
        except (subprocess.CalledProcessError, OSError) as error:
            h.write_json(directory / 'submission.json', {**metadata, 'state': 'SUBMISSION_FAILED',
                         'error': str(error), 'stderr': getattr(error, 'stderr', None)})
            raise
        job_id = result.stdout.strip().split(';')[0]
        if not job_id.isdigit():
            raise ValueError(f'Unexpected sbatch response: {result.stdout}')
        h.write_json(directory / 'submission.json', {**metadata, 'state': 'SUBMITTED', 'job_id': job_id})
        h.write_json(last, dict(epoch=time.time(), run_id=run_id, job_id=job_id))
        return dict(job_id=job_id, run_id=run_id, experiments=len(selected),
                    output_directory=str(directory), partition='small', max_hours=hours, model=model)
    finally:
        lock.rmdir()


def reports(root, directory, completed, h):
    """Refresh canonical workbooks after each successfully validated case."""
    import openpyxl
    spec = importlib.util.spec_from_file_location('suite_canonical_exporter', root / 'src/export_reports.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    destination = directory / 'reports'
    destination.mkdir(exist_ok=True)
    for dataset, label in (('ciciov', 'CIC-IoV2024'), ('trustiov', 'Trust-IoV')):
        structured = {'FedLSA': {}}
        count = 0
        history_count = 0
        for c in completed:
            if c['dataset'] != dataset:
                continue
            output = directory / "runs" / c["id"] / "results" / "seed_2042" / dataset / f"k{c['clients']}"
            if c["model"] == "DAGSNet":
                output = output / "dagsnet_compact_v2"
            result = output / f"fedlsa_benchmark_results_{c['model'].lower()}_k{c['clients']}.json"
            records = h.read_json(result)
            mode = f"dirichlet_alpha_{c['alpha']}"
            if set(records) != {mode}:
                raise ValueError("Expected one configured split")
            record = records[mode]
            if (record["seed"], record["method"], record["model"], record["dataset"], record["num_clients"]) != (
                    2042, "FedLSA", c["model"], c["dataset"], c["clients"]):
                raise ValueError("Report input identifies a different case")
            structured["FedLSA"].setdefault(c["clients"], {}).setdefault(c["model"], {})[mode] = record
            count += 1
            history_count += len(record['round_history'])
        if not count:
            continue
        book = openpyxl.Workbook()
        exporter.build_overall_sheet(book.active, dataset, structured)
        exporter.build_method_sheet(book.create_sheet(), 'FedLSA', structured['FedLSA'], dataset)
        exporter.build_confusion_matrix_sheet(book.create_sheet(), dataset, structured)
        temp = destination / f'{label}_Federated_Report.pending.xlsx'
        overall = book["Overall"]
        overall["A2"] = f'{overall["A2"].value} | Seed 2042'
        book.save(temp)
        book.close()
        reopened = openpyxl.load_workbook(temp, read_only=True)
        try:
            if (reopened.sheetnames != ['Overall', 'FedLSA', 'Confusion Matrix']
                    or reopened['Overall'].max_row != 4 + count
                    or reopened['FedLSA'].max_row != 4 + history_count):
                raise ValueError('Suite Excel reporting coverage differs from completed cases')
        finally:
            reopened.close()
        temp.replace(destination / f'{label}_Federated_Report.xlsx')


def execute(root, run_id):
    root = root.resolve()
    h = helpers(root)
    directory = h.run_path(root, run_id)
    metadata = h.read_json(directory / 'submission.json')
    model = metadata['model']
    if not os.environ.get('SLURM_JOB_ID', '').isdigit():
        raise ValueError('Production suite must execute inside its Slurm allocation')
    if (directory / 'status.json').exists():
        raise ValueError('Suite attempt already started; refusing to overwrite it')
    if h.digest(Path(__file__)) != metadata['coordinator_sha256']:
        raise ValueError('Coordinator snapshot checksum differs from submission')
    if h.digest(directory / 'source/suite.sbatch') != metadata['slurm_script_sha256']:
        raise ValueError('Slurm script checksum differs from submission')
    total = len(metadata['scenarios'])
    completed = []
    active = None
    start = time.time()

    def status(state, **extra):
        h.write_json(directory / 'status.json', dict(state=state, method='FedLSA', model=model,
                     seed=2042, suite=True, run_id=run_id, completed=len(completed), total=total,
                     completed_cases=[c['id'] for c in completed], active_case=active,
                     updated_utc=h.utc(), elapsed_s=time.time() - start, **extra))

    status('RUNNING')
    try:
        verify_package(root, sys.executable)
        selected, _ = cases(root, h, model)
        if selected != metadata['scenarios']:
            raise ValueError('Scenarios changed after submission')
        for index, c in enumerate(selected, 1):
            active = c['id']
            status('RUNNING')
            print(f"SUITE [{index}/{total}]: {active} | seed=2042 | rounds={c['rounds']}", flush=True)
            child = h.run_path(directory, active)
            child.mkdir(parents=True)
            command = [sys.executable, '-u', str(root / 'run_case.py'), '--dataset', c['dataset'],
                       '--model', c['model'], '--clients', str(c['clients']), '--alpha', c['alpha'], '--run-id', active,
                       '--device', 'cuda', '--runs-root', str(directory)]
            h.write_json(child / 'suite_command.json', dict(argv=command, parent_run=run_id,
                         slurm_job_id=os.environ['SLURM_JOB_ID']))
            with (child / 'case.log').open('w', encoding='utf-8') as log:
                with subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                    try:
                        for line in process.stdout:
                            log.write(line)
                            log.flush()
                            print(line, end='', flush=True)
                        code = process.wait()
                    except BaseException:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        raise
                if code:
                    raise subprocess.CalledProcessError(code, command)
            outcome = h.read_json(child / 'status.json')
            expected = dict(state='COMPLETE', dataset=c['dataset'], clients=c['clients'],
                            mode=f"dirichlet_alpha_{c['alpha']}", seed=2042, model=c['model'],
                            method='FedLSA', rounds=c['rounds'], batch_size=c['batch_size'], device='cuda',
                            pilot=False, benchmark_eligible=True, lr=0.001, lambda_reg=0.5, separation_alpha=0.1, tau=0.1, server_epochs=100, server_lr=0.01)
            if any(outcome.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Incomplete or mismatched production case: {active}')
            completed.append(c)
            reports(root, directory, completed, h)
            status('RUNNING')
        active = None
        h.write_json(directory / 'coverage_seed2042.json', dict(seed=2042, model=model, completed=len(completed), cases=completed))
        status('COMPLETE')
        print(f"SUITE COMPLETE: {len(completed)}/{total}. Both dataset Excel reports are in " + str(directory / 'reports'), flush=True)
    except BaseException as error:
        status('FAILED', error=f'{type(error).__name__}: {error}')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', '_run'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--run-id')
    parser.add_argument('--model')
    args = parser.parse_args()
    if args.action == 'submit':
        if not args.model:
            parser.error('--model is required for submission')
        print(json.dumps(submit(args.root, args.model)))
    else:
        if not args.run_id:
            parser.error('--run-id is required')
        execute(args.root, args.run_id)


if __name__ == '__main__':
    main()
