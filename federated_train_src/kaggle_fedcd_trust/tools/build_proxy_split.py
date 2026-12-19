"""Carve the FedCD server proxy out of the Trust-IoV episode window maps.

Episode analogue of Data_Clients/generate_proxy_partitions.py: every client gives
one contiguous 5% block of its own sorted training windows to the server as an
unlabeled proxy set and trains on the remaining 95%. One generator seeded 42 per
(client count, alpha) map, clients visited in ascending order.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RATIO = 0.05
SEED = 42


def split(source):
    spec = json.loads(source.read_text(encoding='utf-8'))
    if spec.get('format') != 'episode_windows_v1':
        raise ValueError(f'{source.name}: not an episode window map')
    rng = np.random.default_rng(SEED)
    clients, proxy = {}, []
    for client_id in range(spec['num_clients']):
        starts = sorted(spec['clients'][str(client_id)])
        count = len(starts)
        length = max(16, int(count * RATIO))
        if length >= count:
            length = max(1, int(count * RATIO))
        last = max(0, count - length)
        offset = int(rng.integers(0, last + 1)) if last > 0 else 0
        proxy.extend(starts[offset:offset + length])
        clients[str(client_id)] = starts[:offset] + starts[offset + length:]
        if not clients[str(client_id)]:
            raise ValueError(f'{source.name}: client {client_id} keeps no training windows')
    owned = sorted(index for starts in clients.values() for index in starts) + []
    if sorted(owned + proxy) != sorted(index for starts in spec['clients'].values() for index in starts):
        raise ValueError(f'{source.name}: proxy and client windows must partition the map')
    return dict(format='episode_proxy_split_v1', source=source.name,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), ratio=RATIO, seed=SEED,
                num_clients=spec['num_clients'], alpha=spec['alpha'], window_size=spec['window_size'],
                stride=spec['stride'], train_rows=spec['train_rows'], classes=spec['classes'],
                proxy=sorted(proxy), clients=clients)


def main(root):
    for directory in sorted(root.glob('trustiov/k*')):
        for source in sorted(directory.glob('client_windows_dirichlet_alpha_*.json')):
            data = split(source)
            target = directory / source.name.replace('client_windows_', 'proxy_split_')
            target.write_text(json.dumps(data, separators=(',', ':')) + '\n', encoding='utf-8')
            sizes = sorted(len(starts) for starts in data['clients'].values())
            print(f"{directory.name} alpha {data['alpha']}: proxy {len(data['proxy'])} windows "
                  f"({len(data['proxy']) / (len(data['proxy']) + sum(sizes)):.2%}), client windows min {sizes[0]} max {sizes[-1]}")


if __name__ == '__main__':
    main(Path(sys.argv[1]))
