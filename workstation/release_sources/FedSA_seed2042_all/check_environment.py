"""Read-only dependency validation; GPU checks run only inside an allocation."""
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent


def check(gpu=False):
    if sys.version_info < (3,12):
        raise RuntimeError('Python 3.12 or later is required')
    expected=json.loads((ROOT/'provenance/environment_versions.json').read_text())['packages']
    actual={name:importlib.metadata.version(name) for name in expected}
    for name, value in expected.items():
        if actual[name].split('+')[0] != value.split('+')[0]:
            raise RuntimeError(f'Environment mismatch: {name}: expected {value}, got {actual[name]}')
        importlib.import_module('sklearn' if name=='scikit-learn' else name)
    import torch
    result=dict(python=sys.version,interpreter=sys.executable,packages=actual,cuda_build=torch.version.cuda)
    if gpu:
        if not os.environ.get('SLURM_JOB_ID','').isdigit():
            raise RuntimeError('GPU preflight requires the intended Slurm allocation')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; CPU fallback is disabled')
        result.update(gpu=torch.cuda.get_device_name(0),vram_bytes=torch.cuda.get_device_properties(0).total_memory)
        if torch.ones(8,device='cuda').sum().item()!=8:
            raise RuntimeError('CUDA execution check failed')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',action='store_true')
    a=p.parse_args()
    print(json.dumps(check(a.gpu),indent=2))
