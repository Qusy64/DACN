"""Write separate arm workbooks and matched-seed final-round comparisons."""
from statistics import mean, stdev

from src.export_reports import export_reports
from tools.manage import write_json


def trajectory_summary(history):
    values = [record['fleet']['macro_f1'] for record in history]
    changes = [current - previous for previous, current in zip(values, values[1:])]
    return {'decreasing_rounds': sum(delta < 0 for delta in changes),
            'largest_round_decrease': max([0.0, *(-delta for delta in changes)])}


def export_completed(directory, completed, seeds, arm, fleet):
    export_reports(directory / arm, [result for result in completed if result['config']['arm'] == arm], seeds)
    cells = {}
    for result in completed:
        config = result['config']
        alpha = config['alpha']
        history = result['round_history']
        cell = cells.setdefault(alpha, {}).setdefault(config['seed'], {})
        cell[config['arm']] = {'macro_f1': history[-1]['fleet']['macro_f1'], 'round': history[-1]['round'],
                               **trajectory_summary(history)}
    comparison = {}
    for alpha, by_seed in cells.items():
        pairs = {}
        for seed, outcomes in by_seed.items():
            if set(outcomes) != {'control', 'generator'}:
                continue
            control, generator = outcomes['control'], outcomes['generator']
            if control['round'] != generator['round']:
                raise ValueError('Paired cases ended at different rounds')
            pairs[seed] = dict(outcomes, delta=generator['macro_f1'] - control['macro_f1'])
        stats = None
        if set(pairs) == set(seeds):
            control = [pair['control']['macro_f1'] for pair in pairs.values()]
            generator = [pair['generator']['macro_f1'] for pair in pairs.values()]
            deltas = [pair['delta'] for pair in pairs.values()]
            stats = {'control_mean': mean(control), 'control_sample_sd': stdev(control),
                     'generator_mean': mean(generator), 'generator_sample_sd': stdev(generator),
                     'delta_mean': mean(deltas), 'delta_sample_sd': stdev(deltas)}
        comparison[alpha] = {'paired_seeds': pairs, 'all_three_seeds': stats}
    write_json(directory / 'paired_final.json', {'dataset': completed[0]['config']['dataset'],
               'fleet': fleet, 'pilot': completed[0]['pilot'], 'expected_seeds': seeds, 'alphas': comparison})
