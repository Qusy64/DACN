"""Prepare and run a single-account chain of V4Gen Kaggle notebook segments."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4

from build_notebook import NOTEBOOK, RELEASE


PREFIX = Path('hcfediov_v4gen_trustiov/runs')
MANIFEST = 'segment_manifest.json'
SESSION_SECONDS = 12 * 3600
POLL_SECONDS = 90
SPEC = json.loads((RELEASE / 'suite.json').read_text(encoding='utf-8'))
FINAL_ROUND = SPEC['datasets']['trustiov']['rounds']

NOTEBOOK_ARTIFACTS = """
from hashlib import file_digest
from time import monotonic
import json

def segment_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

segment_started = monotonic()
if SEGMENT_PARENT:
    matches = [
        path for path in Path("/kaggle/input").rglob("segment_manifest.json")
        if path.parent.name == SEGMENT_CASE
        and segment_digest(path) == SEGMENT_PARENT
    ]
    if len(matches) != 1:
        raise ValueError("Attach exactly the verified predecessor notebook output")
    receipt = json.loads(matches[0].read_text(encoding="utf-8"))
    if receipt["identity"] != SEGMENT_IDENTITY or receipt["end_round"] != SEGMENT_START:
        raise ValueError("Predecessor does not match this experiment and start round")
    RESUME_FROM = str(matches[0].parent)
    for name, entry in receipt["files"].items():
        path = (matches[0].parent / name).resolve()
        if not path.is_relative_to(matches[0].parent.resolve()) or not path.is_file():
            raise ValueError(f"Missing predecessor artifact: {name}")
        if path.stat().st_size != entry["bytes"] or segment_digest(path) != entry["sha256"]:
            raise ValueError(f"Predecessor artifact differs: {name}")
"""

NOTEBOOK_COMMIT = """
case_dir = output / "runs" / SEGMENT_CASE
status = json.loads((case_dir / "status.json").read_text(encoding="utf-8"))
expected_state = "COMPLETE" if STOP_AFTER_ROUND == SEGMENT_FINAL_ROUND else "PAUSED"
if (status["state"], status["completed_round"]) != (expected_state, STOP_AFTER_ROUND):
    raise ValueError("The segment did not reach the planned round")
files = {
    path.relative_to(case_dir).as_posix(): {"bytes": path.stat().st_size, "sha256": segment_digest(path)}
    for path in sorted(case_dir.rglob("*")) if path.is_file()
}
receipt = {"identity": SEGMENT_IDENTITY, "ref": SEGMENT_REF, "case": SEGMENT_CASE,
           "start_round": SEGMENT_START, "end_round": STOP_AFTER_ROUND,
           "state": expected_state, "files": files, "elapsed_s": monotonic() - segment_started}
temp = case_dir / "segment_manifest.tmp"
temp.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
temp.replace(case_dir / "segment_manifest.json")
"""


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        stream.flush()
        # Reach the disk before the rename so a power cut leaves the old or the new state, never an empty file.
        os.fsync(stream.fileno())
    temp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


@contextmanager
def exclusive(directory):
    with (directory / 'controller.lock').open('a+b') as lock:
        if lock.tell() == 0:
            lock.write(b'\0')
            lock.flush()
        lock.seek(0)
        if os.name == 'nt':
            from msvcrt import LK_NBLCK, locking

            locking(lock.fileno(), LK_NBLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, flock

            flock(lock.fileno(), LOCK_EX | LOCK_NB)
        yield


def stage(directory, plan, segment, parent):
    folder = directory / 'submissions' / segment['ref'].split('/')[1]
    folder.mkdir(parents=True, exist_ok=True)
    notebook = read_json(directory / 'benchmark.ipynb')
    setup = ''.join(notebook['cells'][0]['source'])
    settings = dict(plan['settings'], EXECUTE=True, STOP_AFTER_ROUND=segment['end_round'])
    for name, value in settings.items():
        setup, count = re.subn(rf'^{name} = .+$', f'{name} = {value!r}', setup, flags=re.M)
        if count != 1:
            raise ValueError(f'Notebook setting is missing or ambiguous: {name}')
    if parent:
        segment_parent = parent['manifest_sha256']
    else:
        segment_parent = None
    embedded = dict(SEGMENT_IDENTITY=plan['identity'], SEGMENT_CASE=plan['case_id'], SEGMENT_REF=segment['ref'],
                    SEGMENT_START=segment['start_round'], SEGMENT_PARENT=segment_parent,
                    SEGMENT_FINAL_ROUND=FINAL_ROUND)
    notebook['cells'][0]['source'] = (
        setup + '\n' + ''.join(f'{key} = {value!r}\n' for key, value in embedded.items()) + NOTEBOOK_ARTIFACTS
    ).splitlines(keepends=True)
    notebook['cells'][3]['source'] = (''.join(notebook['cells'][3]['source']) + '\n' + NOTEBOOK_COMMIT).splitlines(keepends=True)
    write_json(folder / 'notebook.ipynb', notebook)
    write_json(folder / 'kernel-metadata.json', dict(
        id=segment['ref'], title=folder.name, code_file='notebook.ipynb', language='python', kernel_type='notebook',
        is_private=True, enable_gpu=True, enable_internet=False,
        # After an account handoff the predecessor is a private dataset of the new owner, not a notebook output.
        dataset_sources=[plan['dataset']] + ([parent['dataset']] if parent and parent.get('dataset') else []),
        kernel_sources=[parent['ref']] if parent and not parent.get('dataset') else [],
        docker_image_pinning_type='original',
    ))
    return folder


def case_name(fleet, clients, backbone, alpha, seed, arm):
    scope = f'{fleet}_k{clients}'
    if backbone:
        scope += f'_{backbone.lower()}'
    return f'trustiov_{scope}_alpha_{alpha}_seed{seed}_{arm}'


def prepare(args, notebook=NOTEBOOK, announce=True):
    if not re.fullmatch(r'[a-z0-9_-]+', args.owner) or not re.fullmatch(
            r'[a-z0-9_-]+/[a-z0-9_-]+', args.dataset):
        raise ValueError('Enter the Kaggle owner and dataset reference (owner/slug)')
    if args.clients != 100:
        raise ValueError('Trust-IoV uses 100 clients')
    if args.fleet == 'mixed':
        if args.backbone is not None:
            raise ValueError('Mixed fleets use no backbone override')
    elif args.backbone != 'StandardMLP':
        raise ValueError('The Trust-IoV homogeneous fleet is 100 StandardMLP clients')
    case_id = case_name(args.fleet, args.clients, args.backbone, args.alpha, args.seed, args.arm)
    args.directory.mkdir(parents=True, exist_ok=False)
    source = args.directory / 'benchmark.ipynb'
    source.write_bytes(notebook.read_bytes())
    plan = dict(
        identity=uuid4().hex[:12], owner=args.owner, dataset=args.dataset, accelerator=args.accelerator,
        case_id=case_id, benchmark_sha256=digest(source), session_seconds=SESSION_SECONDS,
        settings=dict(FLEET=args.fleet, CLIENTS=args.clients, BACKBONE=args.backbone,
                      ALPHA=args.alpha, SEED=args.seed, ARM=args.arm),
    )
    write_json(args.directory / 'plan.json', plan)
    write_json(args.directory / 'state.json', dict(phase='READY', completed_round=0, parent=None, active=None,
                                                 index=0, limit=None, confirmed=[], updated=timestamp(),
                                                 plan_sha256=digest(args.directory / 'plan.json')))
    if announce:
        first = dict(ref=f'{plan["owner"]}/v4gen-{plan["identity"]}-s01', start_round=0, end_round=1)
        stage(args.directory, plan, first, None)
        print(json.dumps(plan, indent=2))
        print('Prepared locally. No Kaggle operation ran.')


def required_files(end_round):
    required = {'status.json', 'configuration.json', 'run_identity.json', 'case.log',
                'checkpoints/server_state_latest.pt'}
    required.update(f'checkpoints/round_{number:02d}.pt' for number in range(1, end_round + 1))
    if end_round < FINAL_ROUND:
        required.add('checkpoints/client_residuals_latest.pt')
    else:
        required.update({'results.json', 'reports/paired_final.json'})
    return required


def quota_error(message):
    return bool(re.search(r'\b(?:gpu|accelerator)\b.{0,75}\bquota\b.{0,75}'
                          r'\b(?:exhausted|exceeded|depleted|reached)\b|'
                          r'\b(?:exhausted|exceeded|depleted|reached)\b.{0,75}'
                          r'\b(?:gpu|accelerator)\b.{0,40}\bquota\b', message, re.I))


def timed_out(message):
    return bool(re.search(r'timed out|timeout|time limit|maximum (?:run|session) time', message, re.I))


class Controller:
    def __init__(self, directory, api):
        self.directory = directory
        self.plan = read_json(directory / 'plan.json')
        self.state = read_json(directory / 'state.json')
        self.api = api
        self.case_path = PREFIX / self.plan['case_id']
        if digest(directory / 'plan.json') != self.state['plan_sha256']:
            raise ValueError('The saved experiment plan changed; prepare a new plan instead')
        if digest(directory / 'benchmark.ipynb') != self.plan['benchmark_sha256']:
            raise ValueError('The saved benchmark notebook differs from the approved plan')
        if api.get_config_value('username') != self.plan['owner']:
            raise ValueError('The authenticated Kaggle account does not own this experiment plan')

    def update(self, phase, **changes):
        self.state.update(phase=phase, updated=timestamp(), **changes)
        write_json(self.directory / 'state.json', self.state)
        print(f'{self.state["updated"]} {phase} (round {self.state["completed_round"]}/{FINAL_ROUND})', flush=True)

    def quota_exhausted(self):
        quota = self.api.quota_view().gpu_quota
        return quota is not None and quota.time_used >= quota.total_time_allowed

    def submit(self):
        if self.quota_exhausted():
            self.update('QUOTA_EXHAUSTED', note='Kaggle reports the weekly GPU quota is exhausted')
            return
        start = self.state['completed_round']
        index = self.state['index'] + 1
        parent = self.state['parent']
        advance = 1
        if parent and start < FINAL_ROUND - 1:
            seconds_per_round = max(1, parent['elapsed_s'] / (start - parent['start_round']))
            advance = max(1, min(FINAL_ROUND - 1 - start,
                                 int(0.65 * self.plan['session_seconds'] / seconds_per_round)))
        if self.state['limit'] is not None:
            advance = min(advance, self.state['limit'])
        ref = f'{self.plan["owner"]}/v4gen-{self.plan["identity"]}-s{index:02d}'
        active = dict(ref=ref, start_round=start, end_round=start + advance)
        folder = stage(self.directory, self.plan, active, parent)
        # Each slug is unique. Persist the intent before the request to avoid a duplicate push after an ambiguous reply.
        self.update('SUBMITTING', index=index, active=active, submitted_at=time.time())
        response = self.api.kernels_push(str(folder), timeout=str(self.plan['session_seconds']),
                                         acc=self.plan['accelerator'])
        if response.error:
            phase = 'QUOTA_EXHAUSTED' if quota_error(response.error) or self.quota_exhausted() else 'BLOCKED'
            self.update(phase, active=None, rejected_ref=active['ref'], note='Kaggle rejected the submission')
            return
        if response.ref != ref or response.version_number < 1:
            raise ValueError('The push response did not identify the intended notebook version')
        active['version'] = response.version_number
        if response.invalid_dataset_sources or response.invalid_kernel_sources:
            self.update('BLOCKED', active=active, note='Kaggle rejected an input attachment')
            return
        self.update('MONITORING', active=active, kaggle_status='SUBMITTED')

    def download(self, version, directory, names):
        prefix = self.case_path.as_posix()
        pattern = rf'^{re.escape(prefix)}/' + '(?:' + '|'.join(re.escape(name) for name in sorted(names)) + ')$'
        self.api.kernels_output(version, str(directory), file_pattern=pattern, quiet=True, page_size=100)

    def output_names(self, version):
        """Files published by a finished notebook version: its session output, not its source files."""
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

        owner, slug, number = self.api.parse_kernel_string(version)
        names, token = set(), None
        with self.api.build_kaggle_client() as kaggle:
            while True:
                request = ApiListKernelSessionOutputRequest()
                request.user_name = owner
                request.kernel_slug = slug
                if number:
                    request.version_label = self.api._kernel_version_label(number)
                self.api._set_paging(request, 100, token)
                response = kaggle.kernels.kernels_api_client.list_kernel_session_output(request)
                names.update(item.file_name for item in response.files or [])
                token = response.next_page_token
                if not token:
                    return names

    def verify_inventory(self, version, receipt):
        # The listing has names only; sizes and hashes are verified on download and by the next segment.
        names = self.output_names(version)
        for name in receipt['files']:
            if (self.case_path / name).as_posix() not in names:
                raise FileNotFoundError(f'Kaggle output inventory is incomplete: {name}')

    def backup(self, segment, receipt=None):
        version = f'{segment["ref"]}/{segment["version"]}'
        destination = self.directory / 'outputs' / segment['ref'].split('/')[1] / str(segment['version'])
        case_directory = destination / self.case_path
        if receipt is None:
            if digest(case_directory / MANIFEST) != segment['manifest_sha256']:
                raise ValueError('The locally verified segment manifest changed')
            receipt = read_json(case_directory / MANIFEST)
        bytes_needed = 0
        for name, entry in receipt['files'].items():
            path = (case_directory / name).resolve()
            if not path.is_relative_to(case_directory.resolve()):
                raise ValueError(f'Invalid backup path: {name}')
            existing = path.stat().st_size if path.is_file() else 0
            bytes_needed += max(0, entry['bytes'] - existing)
        if bytes_needed > shutil.disk_usage(case_directory).free:
            raise InsufficientBackupSpace(f'Backup needs {bytes_needed:,} available bytes')
        self.download(version, destination, receipt['files'])
        for name, entry in receipt['files'].items():
            path = (case_directory / name).resolve()
            if (not path.is_relative_to(case_directory.resolve()) or not path.is_file()
                    or path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']):
                raise ValueError(f'Artifact failed backup verification: {name}')
        return str(case_directory)

    def accept(self, active, version):
        destination = self.directory / 'outputs' / active['ref'].split('/')[1] / str(active['version'])
        self.download(version, destination, {MANIFEST})
        case_directory = destination / self.case_path
        manifest = case_directory / MANIFEST
        receipt = read_json(manifest)
        end = active['end_round']
        complete = end == FINAL_ROUND
        expected = (self.plan['identity'], active['ref'], self.plan['case_id'], active['start_round'], end,
                    'COMPLETE' if complete else 'PAUSED')
        keys = ('identity', 'ref', 'case', 'start_round', 'end_round', 'state')
        required = required_files(end)
        if complete:
            required.add(f'reports/{self.plan["settings"]["ARM"]}/Trust-IoV_Federated_Report.xlsx')
        if (tuple(receipt[key] for key in keys) != expected or not required <= receipt['files'].keys()
                or receipt['elapsed_s'] <= 0):
            raise ValueError('Published output does not match the planned segment')
        self.verify_inventory(version, receipt)
        backup = self.backup(active, receipt) if complete else None
        parent = dict(active, manifest_sha256=digest(manifest), elapsed_s=receipt['elapsed_s'])
        self.update('COMPLETE' if complete else 'READY', completed_round=end, parent=parent, active=None,
                    confirmed=[*self.state['confirmed'], parent], limit=None, note=None, backup=backup)

    def poll(self):
        active = self.state['active']
        version = f'{active["ref"]}/{active.get("version", 1)}'
        response = self.api.kernels_status(version)
        status, message = response.status.name, response.failure_message
        if self.state['phase'] == 'SUBMITTING':
            # The plan owns a fresh slug. Only recover an observed first version, never submit it twice.
            active['version'] = 1
        if self.state['phase'] == 'SUBMITTING' or status != self.state.get('kaggle_status'):
            self.update('MONITORING', active=active, kaggle_status=status)
        if status == 'COMPLETE':
            self.accept(active, version)
        elif status in ('ERROR', 'CANCEL_ACKNOWLEDGED'):
            span = active['end_round'] - active['start_round']
            if quota_error(message) or self.quota_exhausted():
                self.update('QUOTA_EXHAUSTED', note='Kaggle ended the segment because the GPU quota is exhausted')
            elif timed_out(message) and span > 1:
                self.update('READY', active=None, limit=max(1, span // 2), note='Retry with fewer rounds')
            else:
                self.update('BLOCKED', note='Check the exact Kaggle version in state.json for the failure reason')
        elif status not in ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED'):
            self.update('BLOCKED', note=f'Unexpected Kaggle session status: {status}')

    def run(self, requests):
        read_failures = 0
        while self.state['phase'] in ('READY', 'SUBMITTING', 'MONITORING'):
            try:
                if self.state['phase'] == 'READY':
                    self.submit()
                else:
                    self.poll()
                read_failures = 0
            except InsufficientBackupSpace as error:
                self.update('WAITING_FOR_SPACE', note=str(error))
            except (requests.RequestException, ValueError, KeyError, OSError) as error:
                response = getattr(error, 'response', None)
                status_code = getattr(response, 'status_code', None)
                if response is not None and quota_error(response.text):
                    changes = {}
                    if self.state['phase'] == 'SUBMITTING' and status_code in (403, 429):
                        changes = dict(active=None, rejected_ref=self.state['active']['ref'])
                    self.update('QUOTA_EXHAUSTED', note='Kaggle denied the operation due to the GPU quota', **changes)
                elif self.state['phase'] == 'SUBMITTING':
                    # Only inspect the intended slug after an uncertain write.
                    if time.time() - self.state['submitted_at'] > 20 * 60:
                        self.update('BLOCKED', note='Submission outcome uncertain; inspect the recorded notebook slug')
                elif isinstance(error, (requests.ConnectionError, requests.Timeout, FileNotFoundError)) or (
                        status_code in (429, 500, 502, 503, 504)):
                    read_failures += 1
                    if read_failures >= 8:
                        self.update('BLOCKED', note=f'Repeated read failures ({type(error).__name__})')
                else:
                    self.update('BLOCKED', note=f'Verification or Kaggle request failed ({type(error).__name__})')
            if self.state['phase'] in ('MONITORING', 'SUBMITTING') or (
                    self.state['phase'] == 'READY' and read_failures):
                time.sleep(POLL_SECONDS)

    def retry_after_quota(self):
        if self.quota_exhausted():
            return
        active = self.state['active']
        if active is not None:
            if 'version' not in active:
                raise ValueError('Inspect the unresolved Kaggle submission before resuming this plan')
            response = self.api.kernels_status(f'{active["ref"]}/{active["version"]}')
            if response.status.name in ('QUEUED', 'RUNNING', 'COMPLETE', 'CANCEL_REQUESTED'):
                self.update('MONITORING', quota_notified=False, note=None)
                return
            if response.status.name not in ('ERROR', 'CANCEL_ACKNOWLEDGED'):
                raise ValueError('Unexpected status for the previous Kaggle version')
        self.update('READY', active=None, quota_notified=False, note=None)


class InsufficientBackupSpace(Exception):
    pass


def execute(controller, requests, resume_after_quota=False):
    if controller.state['phase'] == 'WAITING_FOR_SPACE':
        controller.update('MONITORING', note=None)
    if controller.state['phase'] == 'QUOTA_EXHAUSTED' and resume_after_quota:
        controller.retry_after_quota()
    controller.run(requests)
    if controller.state['phase'] == 'QUOTA_EXHAUSTED' and not controller.state.get('quota_notified'):
        try:
            if controller.state['parent']:
                path = controller.backup(controller.state['parent'])
                controller.update('QUOTA_EXHAUSTED', backup=path)
        except (requests.RequestException, OSError, ValueError, InsufficientBackupSpace) as error:
            controller.update('QUOTA_EXHAUSTED', backup_error=type(error).__name__)
        controller.update('QUOTA_EXHAUSTED', quota_notified=True)
        notify_quota(controller.directory, controller.plan['owner'])
    return controller.state['phase']


def notify_quota(directory, owner):
    message = f'Kaggle GPU quota exhausted for {owner}. Progress is saved in {directory}.'
    if os.name == 'nt' and not os.environ.get('DACN_KAGGLE_NO_DIALOG'):
        from ctypes import windll

        windll.user32.MessageBoxW(None, message, 'DACN Kaggle', 0x00040040)
    else:
        print(message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    create = actions.add_parser('prepare')
    create.add_argument('--directory', type=Path, required=True)
    create.add_argument('--owner', required=True)
    create.add_argument('--dataset', required=True)
    create.add_argument('--accelerator', default='NvidiaTeslaT4', choices=('NvidiaTeslaT4', 'NvidiaL4'))
    create.add_argument('--fleet', choices=('homogeneous', 'mixed'), default='homogeneous')
    create.add_argument('--clients', type=int, default=100)
    create.add_argument('--backbone', choices=tuple(SPEC['backbones']))
    create.add_argument('--alpha', choices=SPEC['alphas'], default='0.01')
    create.add_argument('--seed', type=int, choices=SPEC['seeds'], default=42)
    create.add_argument('--arm', choices=('control', 'generator'), default='generator')
    status = actions.add_parser('status')
    status.add_argument('--directory', type=Path, required=True)
    run = actions.add_parser('run')
    run.add_argument('--directory', type=Path, required=True)
    run.add_argument('--submit', action='store_true', required=True, help='Authorize the recorded plan and its continuations')
    run.add_argument('--resume-after-quota', action='store_true', help='Retry after the same account regains quota')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args)
    elif args.action == 'status':
        print(json.dumps(read_json(args.directory / 'state.json'), indent=2))
    else:
        if not os.environ.get('KAGGLE_API_TOKEN'):
            parser.error('Enter your Kaggle token in the current PowerShell session before starting')
        import requests
        from kaggle import api

        with exclusive(args.directory):
            controller = Controller(args.directory, api)
            phase = execute(controller, requests, args.resume_after_quota)
            print(f'Final controller state: {phase}')
            if phase in ('BLOCKED', 'WAITING_FOR_SPACE'):
                raise SystemExit(1)


if __name__ == '__main__':
    main()
