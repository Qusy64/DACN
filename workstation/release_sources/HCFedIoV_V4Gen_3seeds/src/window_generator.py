"""Train-only Gaussian window generation and its one-time logical payload."""
from time import perf_counter

import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def fit_generators(sources, class_count, settings):
    started = perf_counter()
    totals = {}
    uploads = []
    for source in sources:
        local = {}
        for x, y in DataLoader(source, batch_size=4096):
            flat = x.flatten(1).double()
            dimension = flat.shape[1]
            for label in y.unique().tolist():
                values = flat[y == label]
                stats = local.setdefault(label, [
                    0, flat.new_zeros(dimension), flat.new_zeros(dimension, dimension),
                ])
                stats[0] += len(values)
                stats[1].add_(values.sum(0))
                stats[2].add_(values.T @ values)
        if not local:
            raise ValueError('Generator input includes an empty client')
        for label, (count, first, second) in local.items():
            if label not in totals:
                totals[label] = [count, first, second]
            else:
                totals[label][0] += count
                totals[label][1].add_(first)
                totals[label][2].add_(second)
        values_per_class = dimension + dimension * (dimension + 1) // 2
        uploads.append(len(local) * (4 + 8 * values_per_class))
    if set(totals) != set(range(class_count)):
        raise ValueError('Train windows must collectively cover all generator classes')

    means, factors, supports = [], [], []
    shrinkage = settings['covariance_shrinkage']
    jitter = settings['covariance_jitter'] * torch.eye(dimension, dtype=torch.float64)
    for label in range(class_count):
        count, first, second = totals[label]
        mu = first / count
        cov = second / count - torch.outer(mu, mu)
        cov = (1 - shrinkage) * cov + shrinkage * cov.diag().diag() + jitter
        means.append(mu.float())
        factors.append(torch.linalg.cholesky(cov).float())
        supports.append(count)
    download = class_count * values_per_class * 4
    metadata = {
        'window_values': dimension,
        'class_supports': supports,
        'client_upload_bytes': uploads,
        'fleet_upload_bytes': sum(uploads),
        'download_bytes_per_client': download,
        'fleet_download_bytes_unicast': len(uploads) * download,
        'setup_elapsed_s': perf_counter() - started,
        'payload_definition': '32-bit count, FP64 input moments, FP32 mean and triangular factor; excludes headers',
    }
    return (torch.stack(means), torch.stack(factors)), metadata


def sample_batch(x, y, generators, absent, ratio, rng):
    count = max(1, round(ratio * len(y)))
    labels = absent[torch.randint(len(absent), (count,), generator=rng)]
    means, factors = generators
    noise = torch.randn(count, means.shape[1], 1, generator=rng)
    samples = (means[labels] + torch.bmm(factors[labels], noise).squeeze(-1)).reshape(count, *x.shape[1:])
    return torch.cat((x, samples)), torch.cat((y, labels))
