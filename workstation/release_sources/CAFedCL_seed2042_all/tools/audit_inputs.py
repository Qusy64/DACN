"""Read-only audit of the unchanged processed CSVs and client index maps."""
import argparse
import csv
import json
from pathlib import Path
from manage import digest, write_json


def audit(root):
    root = Path(root)
    result = {'datasets': {}, 'partitions': [], 'training_performed': False}
    for dataset, prefix, target, stride, features, classes in [
        ('ciciov', 'ciciov2024', 'specific_class', 4, [f'DATA_{i}' for i in range(8)],
         {'BENIGN', 'DoS', 'GAS', 'RPM', 'SPEED', 'STEERING_WHEEL'}),
        ('trustiov', 'trust_iov', 'multiclass_attack_type', 2,
         ['Trustor', 'Trustee', 'Experience of Interaction', 'Frequency of Interaction',
          'Timeliness of Interaction', 'Quality of Received Message', 'Total Trust'],
         {'BENIGN', 'ON_OFF', 'OPPORTUNISTIC', 'SELF_PROMOTING'})]:
        data = {}
        for split in ['train', 'test']:
            path = root / 'processed' / f'{prefix}_{split}.csv'
            counts = {}
            with path.open(newline='', encoding='utf-8-sig') as stream:
                reader = csv.DictReader(stream)
                if not set(features + [target]).issubset(reader.fieldnames or []):
                    raise ValueError(f'Missing expected columns: {path}')
                rows = 0
                for row in reader:
                    label = row[target].strip()
                    counts[label] = counts.get(label, 0) + 1
                    rows += 1
            if set(counts) != classes:
                raise ValueError(f'Unexpected taxonomy: {path}: {counts}')
            data[split] = dict(rows=rows, classes=counts, bytes=path.stat().st_size, sha256=digest(path),
                               test_windows=max(0, rows - 15) if split == 'test' else None)
        result['datasets'][dataset] = data
        size = data['train']['rows']
        for k in [10, 100]:
            for alpha in ['0.5', '0.1', '0.01']:
                path = root / 'federated_partitions_proxy' / dataset / f'k{k}' / f'client_indices_dirichlet_alpha_{alpha}.json'
                maps = json.loads(path.read_text())
                if set(maps) != {str(i) for i in range(k)}:
                    raise ValueError(f'Unexpected client IDs: {path}')
                seen = bytearray(size)
                windows = []
                for indices in maps.values():
                    for index in indices:
                        if type(index) is not int or index < 0 or index >= size or seen[index]:
                            raise ValueError(f'Duplicate or out-of-range row: {path}: {index}')
                        seen[index] = 1
                    windows.append(max(0, (len(indices) - 16) // stride + 1))
                proxy = path.with_name(path.name.replace('client_indices_', 'proxy_indices_', 1))
                proxy_rows = json.loads(proxy.read_text())
                if len(proxy_rows) < 17:
                    raise ValueError(f'Insufficient held-out proxy rows: {proxy}')
                for index in proxy_rows:
                    if type(index) is not int or index < 0 or index >= size or seen[index]:
                        raise ValueError(f'Duplicate, overlapping or out-of-range proxy row: {proxy}: {index}')
                    seen[index] = 1
                if sum(seen) != size:
                    raise ValueError(f'Client and proxy indices do not cover the training data: {path}')
                result['proxy_sets'] = result.get('proxy_sets', []) + [dict(
                    dataset=dataset, clients=k, alpha=alpha, rows=len(proxy_rows),
                    windows=(len(proxy_rows) - 16) // stride + 1, sha256=digest(proxy))]
                result['partitions'].append(dict(dataset=dataset, clients=k, alpha=alpha,
                     indexed_rows=size, clients_with_windows=sum(x > 0 for x in windows),
                     train_windows=sum(windows), minimum_client_windows=min(windows), sha256=digest(path)))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = audit(args.data_root)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))
