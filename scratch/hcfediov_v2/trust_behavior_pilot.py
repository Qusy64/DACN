"""Run the predeclared Trust-IoV behavior and consensus pilot cases on CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
from sklearn.preprocessing import LabelEncoder
import torch

import harness
from src.benchmark import preprocess_trust_iov_df


ROOT = Path(__file__).resolve().parent
CASES = {
    "behavior_control": (True, 0.0, False),
    "behavior_generator": (True, 1.0, False),
    "identity_control": (False, 0.0, False),
    "identity_generator": (False, 1.0, False),
    "consensus_control": (True, 0.0, True),
    "consensus_generator": (True, 1.0, True),
}


def load_validation_data(dataset, train_csv, _test_csv):
    """Fit transforms on the same training prefix used by the episode builder."""
    if dataset != "trustiov":
        raise ValueError("This pilot is scoped to Trust-IoV")
    frame = pd.read_csv(train_csv, low_memory=False)
    target = "multiclass_attack_type"
    frame[target] = frame[target].astype(str).str.strip().replace(
        {"ON_OFF_SELF_PROMOTING": "SELF_PROMOTING", "SELF_PROMO": "SELF_PROMOTING"}
    )
    columns = [
        "Trustor",
        "Trustee",
        "Experience of Interaction",
        "Frequency of Interaction",
        "Timeliness of Interaction",
        "Quality of Received Message",
        "Total Trust",
    ]
    validation_start = int(len(frame) * 0.8)
    reference = frame.iloc[: validation_start - 16]
    encoder = LabelEncoder().fit(reference[target])
    classes = encoder.classes_.tolist()
    if classes != ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]:
        raise ValueError(f"Unexpected training taxonomy: {classes}")
    processed = preprocess_trust_iov_df(frame, reference_df=reference)
    # The fixed validation mode builds its evaluation set from the original
    # training file's tail. The consensus transform accepts an empty test frame.
    return processed, processed.iloc[:0].copy(), columns, target, encoder, classes


def run_case(case):
    drop_ids, generator_weight, consensus = CASES[case]
    overrides = {
        "cb": True,
        "compress": "int8_topk",
        "compress_down": "int8_topk",
        "ema": 0.0,
        "calibrate": True,
        "proto_fraction": 0.25,
        "partition": "episode",
        "episode_len": 3,
        "drop_ids": drop_ids,
        "consensus": consensus,
        "local_batch": 64,
        "train_stride": 1,
        "eval_private": "none",
        "gen": generator_weight,
        "gen_ratio": 0.5,
        "gen_shrink": 0.1,
    }
    torch.set_num_threads(1)
    harness.load_data = load_validation_data
    args = argparse.Namespace(
        method="fednh",
        overrides=json.dumps(overrides),
        dataset="trustiov",
        clients=100,
        alpha="0.01",
        model="StandardMLP",
        mode="valtail",
        seed=42,
        rounds=30,
        max_train=0,
        eval_stride=10,
        threads=1,
        device="cpu",
        preprocessing="training_prefix_only",
        out=str(ROOT / "trust_behavior_pilot" / f"{case}.json"),
    )
    harness.run(args)


def launch(case):
    directory = ROOT / "trust_behavior_pilot"
    directory.mkdir(exist_ok=True)
    output = directory / f"{case}.json"
    if output.exists():
        result = json.loads(output.read_text(encoding="utf-8"))
        drop_ids, generator_weight, consensus = CASES[case]
        if (
            len(result["history"]) != 30
            or result["args"].get("preprocessing") != "training_prefix_only"
            or result["config"]["drop_ids"] != drop_ids
            or result["config"]["gen"] != generator_weight
            or result["config"]["consensus"] != consensus
        ):
            raise ValueError(f"Unexpected existing result: {output}")
        print(f"{case}: verified existing result", flush=True)
        return
    with output.with_suffix(".log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, "-B", "-u", __file__, "--case", case],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(f"{case}: complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", choices=CASES)
    selection.add_argument("--consensus", action="store_true", help="Run only the consensus pilot pair")
    options = parser.parse_args()
    if options.case:
        run_case(options.case)
    else:
        cases = [name for name, (_, _, consensus) in CASES.items() if consensus == options.consensus]
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(launch, cases))
