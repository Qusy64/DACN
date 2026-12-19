"""Submit the 108 FedCD Trust-IoV episode cases serially through the single-case controller.

One Kaggle account runs a suite at a time. When its GPU quota is exhausted, the next
account holder signs in on this computer and runs `handoff`, which moves the remaining
cases and the verified checkpoint of the unfinished case to their own account.

Several suites prepared side by side (sibling directories) can run in parallel on
different accounts. Each case is claimed once in the shared claims directory, so no
case runs twice.
"""
import argparse
from contextlib import contextmanager
from itertools import product
import json
import os
from pathlib import Path
import re
import shutil
import time

import automate as single

ROTATION = 'rotation.json'
DATASET_READY_SECONDS = 4 * 3600
INPUT_SLUG = 'fedcd-trustiov-inputs'
INPUT_FOLDER = Path(__file__).resolve().parents[2] / 'kaggle_upload' / INPUT_SLUG
CLAIMS = 'FedCD_Trust_claims'


@contextmanager
def locked(directory):
    manager = single.exclusive(directory)
    try:
        manager.__enter__()
    except OSError:
        raise SystemExit(f'Another controller is using {directory}. Stop it (Ctrl+C in its window) and try again.')
    try:
        yield
    finally:
        manager.__exit__(None, None, None)


def cases(models=single.BACKBONES, client_counts=single.CLIENT_COUNTS):
    # Backbone, client count, alpha, then seed: the three seeds of one cell finish together.
    return [
        dict(model=model, clients=clients, alpha=alpha, seed=seed,
             case_id=single.case_name(model, clients, alpha, seed))
        for model, clients, alpha, seed in product(models, client_counts, single.ALPHAS, single.SEEDS)
    ]


def check_reference(owner, dataset):
    if not re.fullmatch(r'[a-z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9_-]+/[a-z0-9_-]+', dataset):
        raise ValueError('Enter the Kaggle owner and dataset reference (owner/slug)')


def prepare(args):
    check_reference(args.owner, args.dataset)
    models = tuple(model for model in single.BACKBONES if model in (args.models or single.BACKBONES))
    client_counts = tuple(k for k in single.CLIENT_COUNTS if k in (args.clients or single.CLIENT_COUNTS))
    plan_cases = cases(models, client_counts)
    expected = len(models) * len(client_counts) * 9
    if not plan_cases or len({case['case_id'] for case in plan_cases}) != expected:
        raise ValueError(f'Expected {expected} unique FedCD Trust-IoV cases')
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=False)
    notebook = directory / 'benchmark.ipynb'
    notebook.write_bytes(single.NOTEBOOK.read_bytes())
    plan = dict(owner=args.owner, dataset=args.dataset, accelerator=args.accelerator,
                notebook_sha256=single.digest(notebook), cases=plan_cases)
    single.write_json(directory / 'suite_plan.json', plan)
    single.write_json(directory / 'suite_status.json', dict(
        phase='READY', completed=0, total=len(plan_cases), active_case=None, updated=single.timestamp(),
        plan_sha256=single.digest(directory / 'suite_plan.json'),
        owner=args.owner, dataset=args.dataset, handoffs=[]))
    # Order in which people take over, by any name the team uses; never credentials.
    single.write_json(directory / ROTATION, dict(order=[]))
    print(f'Prepared locally: {len(plan_cases)} cases on {args.owner}, one case at a time, {args.accelerator}.')
    print(f'Case list: {directory / "suite_plan.json"}')
    print(f'List the people in turn order, starting with the current one, in {directory / ROTATION}.')


def load(directory):
    plan_path = directory / 'suite_plan.json'
    state_path = directory / 'suite_status.json'
    plan, state = single.read_json(plan_path), single.read_json(state_path)
    if (single.digest(plan_path) != state['plan_sha256']
            or single.digest(directory / 'benchmark.ipynb') != plan['notebook_sha256']):
        raise ValueError('The frozen suite plan or notebook changed')
    if not 0 <= state['completed'] <= state['total'] == len(plan['cases']):
        raise ValueError('Suite progress does not match its plan')
    # Suites prepared before handoffs and claims existed record less state.
    state.setdefault('owner', plan['owner'])
    state.setdefault('dataset', plan['dataset'])
    state.setdefault('handoffs', [])
    if 'done' not in state:
        state['done'] = [case['case_id'] for case in plan['cases'][:state['completed']]]
    if 'active_index' not in state:
        ids = [case['case_id'] for case in plan['cases']]
        state['active_index'] = ids.index(state['active_case']) if state.get('active_case') else None
    return plan, state


def claims_directory(directory):
    return directory.resolve().parent / CLAIMS


def claim(directory, case_id, suite=None):
    """Atomically reserve a case for one suite. True if this suite holds the claim."""
    suite = suite or directory.resolve().name
    folder = claims_directory(directory)
    folder.mkdir(exist_ok=True)
    path = folder / f'{case_id}.json'
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            return single.read_json(path)['suite'] == suite
        except (ValueError, KeyError):
            raise ValueError(f'Unreadable claim file {path}; inspect it before continuing')
    with os.fdopen(handle, 'w', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(suite=suite, at=single.timestamp())) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return True


def claim_sibling_work(directory, notebook_sha256):
    """Record cases that sibling suites already finished or are running, including suites prepared before claims."""
    for status_path in directory.resolve().parent.glob('*/suite_status.json'):
        sibling = status_path.parent
        if sibling == directory.resolve():
            continue
        try:
            plan, state = load(sibling)
        except (ValueError, KeyError, OSError):
            continue
        if plan.get('notebook_sha256') != notebook_sha256:
            continue  # a different experiment
        busy = list(state['done'])
        if state['active_index'] is not None:
            busy.append(plan['cases'][state['active_index']]['case_id'])
        for case_id in busy:
            claim(directory, case_id, suite=sibling.name)


def active_case_directory(directory, state):
    if state['active_index'] is None:
        return None
    return directory / 'cases' / f'{state["active_index"] + 1:03d}'


def next_owner(directory, handoffs):
    """The person after the current holder: position = number of handoffs so far + 1."""
    path = directory / ROTATION
    order = single.read_json(path)['order'] if path.exists() else []
    position = len(handoffs) + 1
    return order[position] if position < len(order) else None


def retire(directory):
    """Stop using this suite: free its unfinished case for sibling suites. Finished cases stay recorded."""
    with locked(directory):
        plan, state = load(directory)
        if state['phase'] == 'RETIRED':
            raise ValueError('This suite is already retired')
        released = None
        if state['active_index'] is not None:
            released = plan['cases'][state['active_index']]['case_id']
            path = claims_directory(directory) / f'{released}.json'
            if path.exists() and single.read_json(path)['suite'] == directory.resolve().name:
                path.unlink()
        state.update(phase='RETIRED', active_case=None, active_index=None, updated=single.timestamp(),
                     retired=dict(at=single.timestamp(), released_case=released))
        single.write_json(directory / 'suite_status.json', state)
    print(f'Retired {directory}. Finished cases kept: {len(state["done"])}. '
          f'Released for other suites: {released or "none"}.')
    if released:
        print('Stop its Kaggle session on the notebook page if it is still queued or running.')


def run(directory, api, requests, resume_after_quota):
    plan, state = load(directory)
    state_path = directory / 'suite_status.json'
    if state['phase'] == 'RETIRED':
        raise ValueError(f'{directory} was retired; prepare a new suite directory instead')
    owner, dataset = state['owner'], state['dataset']
    if api.get_config_value('username') != owner:
        raise ValueError(f'The authenticated Kaggle account is not the current suite owner ({owner}). '
                         'A new account holder must run handoff first.')
    (directory / 'cases').mkdir(exist_ok=True)
    claim_sibling_work(directory, plan['notebook_sha256'])
    order = list(range(len(plan['cases'])))
    if state['active_index'] is not None:
        order.remove(state['active_index'])
        order.insert(0, state['active_index'])
    for index in order:
        case = plan['cases'][index]
        if case['case_id'] in state['done'] or not claim(directory, case['case_id']):
            continue
        case_directory = directory / 'cases' / f'{index + 1:03d}'
        if not case_directory.exists():
            single.prepare(argparse.Namespace(
                directory=case_directory, owner=owner, dataset=dataset,
                accelerator=plan['accelerator'], **case), notebook=directory / 'benchmark.ipynb', announce=False)
        with single.exclusive(case_directory):
            controller = single.Controller(case_directory, api)
            expected = dict(case_id=case['case_id'], owner=owner, dataset=dataset,
                            accelerator=plan['accelerator'], benchmark_sha256=plan['notebook_sha256'])
            if any(controller.plan[key] != value for key, value in expected.items()):
                raise ValueError(f'Case directory differs from the suite plan: {case_directory}')
            state.update(phase='RUNNING', active_case=case['case_id'], active_index=index,
                         updated=single.timestamp())
            single.write_json(state_path, state)
            print(f'Case {index + 1} of {state["total"]} ({len(state["done"])} done by this suite): '
                  f'{case["case_id"]}', flush=True)
            phase = single.execute(controller, requests, resume_after_quota)
        if phase != 'COMPLETE':
            state.update(phase=phase, updated=single.timestamp())
            if phase == 'QUOTA_EXHAUSTED':
                state['next_owner'] = next_owner(directory, state['handoffs'])
            single.write_json(state_path, state)
            return phase
        state['done'] = [*state['done'], case['case_id']]
        state.update(phase='READY', completed=len(state['done']), active_case=None, active_index=None,
                     updated=single.timestamp())
        single.write_json(state_path, state)
    # Nothing left that this suite may claim; other suites may still be finishing theirs.
    state.update(phase='COMPLETE', updated=single.timestamp())
    single.write_json(state_path, state)
    return 'COMPLETE'


def verified_checkpoint(case_directory, controller):
    """Return the local copy of the last completed segment after checking every file hash."""
    parent = controller.state['parent']
    root = (case_directory / 'outputs' / parent['ref'].split('/')[1] / str(parent['version'])
            / controller.case_path)
    manifest = root / single.MANIFEST
    if not manifest.is_file() or single.digest(manifest) != parent['manifest_sha256']:
        raise ValueError(f'No verified local checkpoint in {root}. The previous account holder must sign in '
                         'again and run the controller once so it can back up the last segment.')
    receipt = single.read_json(manifest)
    for name, entry in receipt['files'].items():
        path = (root / name).resolve()
        if (not path.is_relative_to(root.resolve()) or not path.is_file()
                or path.stat().st_size != entry['bytes'] or single.digest(path) != entry['sha256']):
            raise ValueError(f'Local checkpoint file failed verification: {path}')
    return root, receipt


def dataset_ready(api, ref):
    """True once Kaggle serves the dataset. A new dataset answers 403/404 while it is being processed."""
    try:
        status = api.dataset_status(ref)
        if status == 'error':
            raise ValueError(f'Kaggle failed to process the dataset {ref}')
        return status == 'ready'
    except ValueError:
        raise
    except Exception:  # noqa: BLE001 - HTTP errors while processing or for an unknown dataset
        pass
    try:
        listing = api.dataset_list_files(ref)
        return bool(getattr(listing, 'files', None))
    except Exception:  # noqa: BLE001
        return False


def wait_until_ready(api, ref):
    started = time.time()
    while not dataset_ready(api, ref):
        waited = time.time() - started
        if waited > DATASET_READY_SECONDS:
            raise ValueError(f'The dataset {ref} is not ready yet; run the same command again later')
        print(f'Waiting for Kaggle to process {ref} ({waited / 60:.0f} min)', flush=True)
        time.sleep(30)


def link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def upload_checkpoint(api, case_directory, controller, owner, number):
    root, receipt = verified_checkpoint(case_directory, controller)
    ref = f'{owner}/fedcd-{controller.plan["identity"]}-h{number:02d}'
    folder = case_directory / 'handoffs' / f'h{number:02d}-{owner}'
    if folder.exists():
        shutil.rmtree(folder)
    case_folder = folder / controller.plan['case_id']
    for name in [*receipt['files'], single.MANIFEST]:
        link_or_copy(root / name, case_folder / name)
    single.write_json(folder / 'dataset-metadata.json', dict(
        title=f'fedcd {controller.plan["identity"]} h{number:02d}', id=ref, licenses=[dict(name='other')]))
    print(f'Uploading the verified checkpoint as private dataset {ref}', flush=True)
    response = api.dataset_create_new(str(folder), public=False, quiet=True, dir_mode='zip')
    error = getattr(response, 'error', None)
    if error and 'already' not in str(error).lower():
        raise ValueError(f'Kaggle rejected the checkpoint dataset {ref}: {error}')
    wait_until_ready(api, ref)
    return ref


def handoff(directory, api, owner, dataset, abandon_active):
    check_reference(owner, dataset)
    if api.get_config_value('username') != owner:
        raise ValueError(f'Sign in to Kaggle as {owner} in this PowerShell session first')
    with locked(directory):
        plan, state = load(directory)
        previous = state['owner']
        if owner == previous:
            raise ValueError(f'{owner} already owns this suite')
        if state['phase'] == 'COMPLETE':
            raise ValueError('The suite is already complete')
        number = len(state['handoffs']) + 1
        record = dict(number=number, from_owner=previous, to_owner=owner, dataset=dataset,
                      at=single.timestamp(), completed_cases=state['completed'], case=None)
        case_directory = active_case_directory(directory, state)
        if case_directory is not None and (case_directory / 'state.json').exists():
            with locked(case_directory):
                case_plan = single.read_json(case_directory / 'plan.json')
                if case_plan['owner'] != previous:
                    raise ValueError('The unfinished case belongs to an unexpected account')
                api_view = type('PreviousOwner', (), {'get_config_value': lambda self, name: previous})()
                controller = single.Controller(case_directory, api_view)
                case_state = controller.state
                if case_state['phase'] in ('SUBMITTING', 'MONITORING') and not abandon_active:
                    raise ValueError(f'A segment may still be running on {previous}. Let it finish, or rerun '
                                     'handoff with --abandon-active to discard it.')
                parent = case_state['parent']
                if parent and case_state['phase'] != 'COMPLETE':
                    parent = dict(parent, dataset=upload_checkpoint(api, case_directory, controller, owner, number))
                case_plan.update(owner=owner, dataset=dataset)
                single.write_json(case_directory / 'plan.json', case_plan)
                handoffs = [*case_state.get('handoffs', []), dict(record, discarded=case_state['active'])]
                phase = 'COMPLETE' if case_state['phase'] == 'COMPLETE' else 'READY'
                case_state.update(phase=phase, parent=parent, active=None, limit=None, note='Handed off',
                                  quota_notified=False, handoffs=handoffs, updated=single.timestamp(),
                                  plan_sha256=single.digest(case_directory / 'plan.json'))
                single.write_json(case_directory / 'state.json', case_state)
                record.update(case=case_plan['case_id'], resume_round=case_state['completed_round'],
                              checkpoint=parent.get('dataset') if parent else None)
        state.update(owner=owner, dataset=dataset, phase='READY', next_owner=None,
                     handoffs=[*state['handoffs'], record], updated=single.timestamp())
        single.write_json(directory / 'suite_status.json', state)
    print(json.dumps(record, indent=2))
    print(f'Handoff complete: this suite now runs on {owner}.')


def upload_inputs(api, source):
    """Create the signed-in account's private copy of the input dataset, unless it already exists."""
    owner = api.get_config_value('username')
    ref = f'{owner}/{INPUT_SLUG}'
    if dataset_ready(api, ref):
        print(f'Input dataset already present: {ref}')
        return ref
    single.write_json(source / 'dataset-metadata.json', dict(
        title='FedCD Trust-IoV episode inputs', id=ref, licenses=[dict(name='other')]))
    print(f'Uploading {source} as private dataset {ref}', flush=True)
    try:
        response = api.dataset_create_new(str(source), public=False, quiet=False, dir_mode='zip')
        error = getattr(response, 'error', None)
    except Exception as failure:  # noqa: BLE001 - a repeated create of an existing dataset
        error = str(failure)
        if 'already' not in error.lower() and '409' not in error:
            raise
    if error and 'already' not in str(error).lower():
        raise ValueError(f'Kaggle rejected the input dataset {ref}: {error}')
    wait_until_ready(api, ref)
    print(f'Input dataset ready: {ref}')
    return ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    create = actions.add_parser('prepare')
    create.add_argument('--directory', type=Path, required=True)
    create.add_argument('--owner', help='Defaults to the signed-in Kaggle account')
    create.add_argument('--dataset', help=f'Defaults to <owner>/{INPUT_SLUG}')
    create.add_argument('--accelerator', choices=('NvidiaTeslaT4', 'NvidiaL4'), default='NvidiaTeslaT4')
    create.add_argument('--models', nargs='+', choices=single.BACKBONES,
                        help='Backbones to include (default: all six)')
    create.add_argument('--clients', nargs='+', type=int, choices=single.CLIENT_COUNTS,
                        help='Client counts to include (default: 10 and 100)')
    actions.add_parser('whoami', help='Show the Kaggle username of the token in this session')
    inputs = actions.add_parser('upload-inputs', help='Upload the input dataset to the signed-in account')
    inputs.add_argument('--source', type=Path, default=INPUT_FOLDER)
    inputs.add_argument('--submit', action='store_true', required=True,
                        help='Authorize creating a private dataset on the signed-in account')
    status = actions.add_parser('status')
    status.add_argument('--directory', type=Path, required=True)
    execute = actions.add_parser('run')
    execute.add_argument('--directory', type=Path, required=True)
    execute.add_argument('--submit', action='store_true', required=True,
                         help='Authorize running the saved plan on the current owner account')
    execute.add_argument('--resume-after-quota', action='store_true')
    transfer = actions.add_parser('handoff')
    transfer.add_argument('--directory', type=Path, required=True)
    transfer.add_argument('--owner', help='Defaults to the signed-in Kaggle account')
    transfer.add_argument('--dataset', help=f"The new owner's input dataset; defaults to <owner>/{INPUT_SLUG}")
    transfer.add_argument('--submit', action='store_true', required=True,
                          help='Authorize uploading the verified checkpoint as a private dataset of the new owner')
    transfer.add_argument('--abandon-active', action='store_true')
    stop = actions.add_parser('retire', help='Stop using a suite and free its unfinished case (local only)')
    stop.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare' and args.owner and args.dataset:
        prepare(args)
    elif args.action == 'retire':
        retire(args.directory)
    elif args.action == 'status':
        _, state = load(args.directory)
        state.pop('done')
        case_directory = active_case_directory(args.directory, state)
        if case_directory is not None and (case_directory / 'state.json').exists():
            state['current_case_status'] = single.read_json(case_directory / 'state.json')
        claims = claims_directory(args.directory)
        if claims.exists():
            owners = [single.read_json(path)['suite'] for path in claims.glob('*.json')]
            state['claimed_by_suite'] = {name: owners.count(name) for name in sorted(set(owners))}
        print(json.dumps(state, indent=2))
    else:
        if not os.environ.get('KAGGLE_API_TOKEN'):
            parser.error('Enter your Kaggle token in the current PowerShell session before starting')
        import requests
        from kaggle import api

        signed_in = api.get_config_value('username')
        if args.action == 'whoami':
            print(signed_in)
            return
        if args.action == 'upload-inputs':
            upload_inputs(api, args.source)
            return
        if args.action in ('prepare', 'handoff'):
            args.owner = args.owner or signed_in
            args.dataset = args.dataset or f'{args.owner}/{INPUT_SLUG}'
        if args.action == 'prepare':
            prepare(args)
            return
        if args.action == 'handoff':
            handoff(args.directory, api, args.owner, args.dataset, args.abandon_active)
            return
        with locked(args.directory):
            phase = run(args.directory, api, requests, args.resume_after_quota)
        print(f'Final suite state: {phase}')
        if phase in ('BLOCKED', 'WAITING_FOR_SPACE'):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
