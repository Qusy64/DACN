"""Build fixed episode assignments using only the official Trust-IoV training file."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def main(package, clients, out):
    project = Path(sys.argv[4]).resolve()
    sys.path.insert(0, str(project / 'scratch/hcfediov_v2'))
    from harness import SlidingWindowDataset, dirichlet_partitioner, episode_windows

    directory = out; directory.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(package / 'data/processed/trust_iov_train.csv', low_memory=False)
    target = 'multiclass_attack_type'
    frame[target] = frame[target].astype(str).str.strip().replace({
        'ON_OFF_SELF_PROMOTING': 'SELF_PROMOTING', 'SELF_PROMO': 'SELF_PROMOTING',
    })
    encoder = LabelEncoder().fit(frame[target])
    names = encoder.classes_.tolist()
    if names != ['BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING']:
        raise ValueError(f'Unexpected taxonomy: {names}')
    # Episode grouping uses Trustor and time as metadata. The window object only
    # supplies positions and label codes here, so no input features are required.
    full = SlidingWindowDataset(frame, [], target, 16, 1, encoder)
    episodes, labels = episode_windows(frame, full, encoder, 3)
    if sorted(index for _, indices in episodes for index in indices) != list(range(len(full))):
        raise ValueError('Episodes must cover every window exactly once')
    if any(not (labels[indices] == code).all() for code, indices in episodes):
        raise ValueError('An episode contains conflicting class labels')
    partition = dirichlet_partitioner()
    for alpha in ('0.01', '0.1', '0.5'):
        assignment = partition(np.array([code for code, _ in episodes]), names, num_clients=clients,
                               alpha=float(alpha), window_size=1, seed=42)
        owners = sorted(episode for owned in assignment.values() for episode in owned)
        if owners != list(range(len(episodes))):
            raise ValueError(f'Alpha {alpha} episodes need exactly one owner each')
        data = dict(format='episode_windows_v1', label='multi', classes=names, window_size=16, stride=1,
                    episode_len=3, seed=42, alpha=alpha, num_clients=clients, train_rows=len(frame),
                    windows=len(full), episodes=len(episodes), clients={}, label_counts={})
        covered = np.zeros(len(frame), dtype=np.int16)
        for client_id in range(clients):
            indices = sorted(index for episode in assignment[client_id] for index in episodes[episode][1])
            if not indices:
                raise ValueError(f'Alpha {alpha}: empty client {client_id}')
            starts = full.starts[indices]
            data['clients'][str(client_id)] = starts.tolist()
            data['label_counts'][str(client_id)] = np.bincount(labels[indices], minlength=len(names)).tolist()
            own = np.zeros(len(frame), dtype=bool)
            for start in starts:
                own[start:start + 16] = True
            covered += own
        data['rows_shared_across_clients'] = int(np.count_nonzero(covered > 1))
        data['rows_covered'] = int(np.count_nonzero(covered))
        data['clients_with_one_class'] = sum(
            sum(count > 0 for count in counts) == 1 for counts in data['label_counts'].values())
        path = directory / f'client_windows_dirichlet_alpha_{alpha}.json'
        path.write_text(json.dumps(data, separators=(',', ':')) + '\n', encoding='utf-8')
        print(f"Trust-IoV alpha {alpha}: {len(episodes)} episodes, {len(full)} windows, "
              f"{data['rows_shared_across_clients']} rows shared across clients")


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
