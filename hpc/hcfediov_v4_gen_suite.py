"""Adapt the frozen V4 suite coordinator to paired, resumable dataset/fleet jobs."""
import json
import shutil


def patch_suite(stage, patch, template):
    spec_path = stage / 'suite.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    spec['datasets']['trustiov']['train_stride'] = 1
    spec['augmentation'] = {'ratio': 0.5, 'loss_weight': 1.0, 'covariance_shrinkage': 0.1,
                            'covariance_jitter': 1e-6}
    spec_path.write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8', newline='\n')
    shutil.copyfile(template / 'submit.sh', stage / 'submit.sh')
    shutil.copyfile(template / 'run.sbatch', stage / 'jobs/run.sbatch')

    text = (stage / 'suite.py').read_text(encoding='utf-8')
    start, end = text.index('    cases = [dict'), text.index('    return spec, cases')
    patch(stage / 'suite.py', [
        ('Prepare, submit, or execute the 18-case mixed-fleet HC-FedIoV V4 benchmark.',
         'Prepare, submit, or execute the paired HC-FedIoV V4 window-generator benchmark.'),
        ("PARTITION = 'small'", """PARTITION = 'normal'
EXPERIMENT = 'HC-FedIoV V4 window generator'
FLEETS = ('homogeneous', 'mixed')"""),
        ('def campaign(root):', 'def campaign(root, dataset_filter=None, fleet_filter=None):'),
        (text[start:end], """    cases = []
    for dataset, settings in spec['datasets'].items():
        if dataset_filter and dataset_filter != dataset:
            continue
        for fleet in FLEETS:
            if fleet_filter and fleet_filter != fleet:
                continue
            models = assignment if fleet == 'mixed' else ['StandardMLP'] * 100
            batches = batch_sizes if dataset == 'ciciov' else dict.fromkeys(batch_sizes, 64)
            for seed in spec['seeds']:
                for alpha in spec['alphas']:
                    for arm in ('control', 'generator'):
                        case_id = f'{dataset}_{fleet}_{arm}_k100_alpha_{alpha}_seed{seed}'
                        cases.append(dict(base, id=case_id, dataset=dataset, alpha=alpha, seed=seed, fleet=fleet,
                                          arm=arm, assignment=models, batch_sizes=batches, **settings,
                                          augmentation=dict(spec['augmentation'], enabled=arm == 'generator')))
    expected = 18 * (1 if dataset_filter else 2) * (1 if fleet_filter else 2)
    if len(cases) != expected or len({case['id'] for case in cases}) != expected:
        raise ValueError(f'Expected {expected} unique paired benchmark cases')
"""),
        ('def submit(root, resume, hours, dry_run):\n    spec, cases = campaign(root)',
         """def submit(root, resume, dry_run, dataset, fleet):
    spec, cases = campaign(root, dataset, fleet)
    hours = 72
    job_name = f"hcfg_{dataset}_{fleet[:3]}" """.rstrip()),
        ("    plan = {'method': spec['method'], 'cases': len(cases), 'seeds': spec['seeds'], 'partition': PARTITION,\n"
         "            'gpu': '1g.18gb', 'cpus': 4, 'ram': '16G', 'wall_hours': hours, 'resume': resume}",
         """    plan = {'method': EXPERIMENT, 'dataset': dataset, 'fleet': fleet, 'cases': len(cases),
            'seeds': spec['seeds'], 'partition': PARTITION, 'gpu': '2g.35gb', 'cpus': 8,
            'ram': '32G', 'wall_hours': hours, 'resume': resume}"""),
        ("-n', 'hcfv4_mix3'", "-n', job_name"),
        ("raise ValueError('An HC-FedIoV V4 mixed-fleet job is already queued or running')",
         "raise ValueError('This generator benchmark job is already queued or running')"),
        ("                                  and not (path.parent / 'status.json').is_file()",
         """                                  and read_json(path).get('plan', {}).get('dataset') == dataset
                                  and read_json(path).get('plan', {}).get('fleet') == fleet
                                  and not (path.parent / 'status.json').is_file()"""),
        ("            if not metadata.get('suite') or metadata.get('method') != 'HC-FedIoV V4':\n"
         "                raise ValueError('Run ID does not identify an HC-FedIoV V4 submission')",
         """            if (not metadata.get('suite') or metadata.get('method') != EXPERIMENT
                    or metadata['plan']['dataset'] != dataset or metadata['plan']['fleet'] != fleet):
                raise ValueError('Resume requires the original dataset and fleet')"""),
        ("('suite.py', 'suite.json', 'PACKAGE_MANIFEST.json', 'jobs/run.sbatch')",
         "('suite.py', 'suite.json', 'paired_reports.py', 'CRITERIA.md', 'PACKAGE_MANIFEST.json', 'jobs/run.sbatch')"),
        ("metadata = {'suite': True, 'method': 'HC-FedIoV V4',",
         "metadata = {'suite': True, 'method': EXPERIMENT,"),
        ("['sbatch', '--parsable', '--account', account, '--chdir', str(root),",
         "['sbatch', '--parsable', '--job-name', job_name, '--account', account, '--chdir', str(root),"),
        ("str(directory / 'source/run.sbatch'), directory.name]", "str(directory / 'source/run.sbatch'), directory.name, dataset, fleet]"),
        ("""def execute(root, directory, pilot, rounds, threads):
    from src.export_reports import export_reports

    spec, cases = campaign(root)""",
         """def execute(root, directory, pilot, rounds, threads, dataset, fleet, pilot_alpha):
    from paired_reports import export_completed

    spec, cases = campaign(root, dataset, fleet)
    if pilot:
        cases = [case for case in cases if case['seed'] == spec['seeds'][0] and case['alpha'] == pilot_alpha]
    else:
        plan = read_json(directory / 'submission.json')['plan']
        if (plan['dataset'], plan['fleet']) != (dataset, fleet):
            raise ValueError('Slurm run does not match the submitted dataset and fleet')"""),
        ("    identity = {'pilot_windows_per_client': pilot, 'pilot_rounds': rounds if pilot else 0,",
         """    identity = {'pilot_windows_per_client': pilot, 'pilot_rounds': rounds if pilot else 0,
                'dataset': dataset, 'fleet': fleet, 'pilot_alpha': pilot_alpha if pilot else None,"""),
        ("    status = {'state': 'RUNNING', 'method': 'HC-FedIoV V4', 'seeds': spec['seeds'], 'total': len(cases)}",
         """    status = {'state': 'RUNNING', 'method': EXPERIMENT, 'dataset': dataset, 'fleet': fleet,
              'seeds': spec['seeds'][:1] if pilot else spec['seeds'], 'total': len(cases)}"""),
        ("        export_reports(directory / 'reports', completed, spec['seeds'])",
         "        export_completed(directory / 'reports', completed, spec['seeds'], case['arm'], case['fleet'])"),
        ("    parser.add_argument('--hours', type=int, choices=range(1, 73), default=48, metavar='1..72')",
         """    parser.add_argument('--dataset', choices=('ciciov', 'trustiov'))
    parser.add_argument('--fleet', choices=FLEETS)
    parser.add_argument('--pilot-alpha', choices=('0.01', '0.1', '0.5'), default='0.01')"""),
        ("    if args.action == 'plan':\n        _, cases = campaign(root)",
         """    if args.action in ('submit', 'run', 'local') and not (args.dataset and args.fleet):
        parser.error('Specify both --dataset and --fleet')
    if args.action == 'plan':
        _, cases = campaign(root, args.dataset, args.fleet)"""),
        ("        submit(root, args.resume, args.hours, args.dry_run)",
         "        submit(root, args.resume, args.dry_run, args.dataset, args.fleet)"),
        ("                args.pilot_rounds, args.threads)",
         "                args.pilot_rounds, args.threads, args.dataset, args.fleet, args.pilot_alpha)"),
    ])
    patch(stage / 'src/export_reports.py', [
        ("""            sheet.append([f'{display_name} | HC-FedIoV V4 | Mixed fleet{pilot}'])""",
         """            config = cases[0]['config']
            sheet.append([f'{display_name} | HC-FedIoV V4 | {config["fleet"].title()} fleet | '
                          f'{config["arm"].title()}{pilot}'])"""),
        ("""        overview.append(['Each client deploys its architecture-group model fused with the shared auxiliary model, '
                         'each with its server-calibrated head; final-round metrics average the client scores.'])""",
         """        prediction = ('Architecture-group and shared auxiliary models are fused'
                      if cases[0]['config']['fleet'] == 'mixed' else 'The shared architecture model is used')
        overview.append([f'{prediction} with calibrated heads. Fleet metrics average the client scores.'])"""),
    ])
