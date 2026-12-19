

# =============================================================================
# 8E. TRUST-IOV EPISODE ADAPTER (data path and resumable case runner)
# =============================================================================
# Everything above this banner is copied verbatim from the frozen FedCD notebook
# (federated_train_src/Src/FedCD.ipynb). This section replaces only the data path
# (behavior features, episode maps, episode proxy split) and adds exact resume
# between Kaggle sessions. The training round reproduces run_fedcd_simulation.
import hashlib
import random
from contextlib import redirect_stdout
from importlib.metadata import version as package_version
import shutil
import traceback
from tempfile import TemporaryDirectory

from torch.utils.data import Subset

TARGET = "multiclass_attack_type"
TRUST_FEATURES = [
    "Experience of Interaction",
    "Frequency of Interaction",
    "Timeliness of Interaction",
    "Quality of Received Message",
    "Total Trust",
]
TRUST_CLASSES = ["BENIGN", "ON_OFF", "OPPORTUNISTIC", "SELF_PROMOTING"]
BACKBONES = ("StandardMLP", "Standard1DCNN", "StandardGRU", "LightweightBERT", "EXLSTM", "DAGSNet")
CLIENT_COUNTS = (10, 100)
ALPHAS = ("0.01", "0.1", "0.5")
SEEDS = (42, 1042, 2042)
ROUNDS = 30
WINDOW = 16
TRAIN_STRIDE = 1
TEST_STRIDE = 1
CLIENT_BATCH = 64
EVAL_BATCH = 1024
LEARNING_RATE = 1e-3
DISTILL_STEPS = 15
RUN_ROOT = "fedcd_trustiov"


def proxy_batch(model_name: str) -> int:
    """Server distillation batch of the frozen Trust-IoV FedCD runs (DAGSNet used 64)."""
    return 64 if model_name == "DAGSNet" else 512


def case_name(model_name: str, clients: int, alpha: str, seed: int) -> str:
    return f"fedcd_trustiov_k{clients}_{model_name.lower()}_alpha_{alpha}_seed{seed}"


def make_case(model_name: str, clients: int, alpha: str, seed: int) -> dict:
    if model_name not in BACKBONES or clients not in CLIENT_COUNTS or alpha not in ALPHAS or seed not in SEEDS:
        raise ValueError(f"Not a campaign case: {model_name}, K={clients}, alpha={alpha}, seed={seed}")
    return dict(id=case_name(model_name, clients, alpha, seed), method="FedCD", dataset="trustiov",
                model=model_name, clients=clients, alpha=alpha, seed=seed, rounds=ROUNDS,
                window_size=WINDOW, train_stride=TRAIN_STRIDE, test_stride=TEST_STRIDE,
                client_batch=CLIENT_BATCH, proxy_batch=proxy_batch(model_name), lr=LEARNING_RATE,
                distill_steps=DISTILL_STEPS, features=TRUST_FEATURES, classes=TRUST_CLASSES,
                partition="episode_windows_v1 length 3 seed 42",
                proxy="episode_proxy_split_v1 5% contiguous per client seed 42")


def campaign() -> list[dict]:
    return [make_case(model_name, clients, alpha, seed)
            for model_name in BACKBONES for clients in CLIENT_COUNTS for alpha in ALPHAS for seed in SEEDS]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def input_names(clients: int, alpha: str) -> dict:
    partitions = f"federated_partitions/trustiov/k{clients}"
    return {
        "train": "processed/trust_iov_train.csv",
        "test": "processed/trust_iov_test.csv",
        "windows": f"{partitions}/client_windows_dirichlet_alpha_{alpha}.json",
        "proxy": f"{partitions}/proxy_split_dirichlet_alpha_{alpha}.json",
    }


def locate_inputs(root: Path, manifest: dict, clients: int, alpha: str) -> tuple[dict, dict]:
    """Find each required input exactly once under root and check its recorded SHA-256."""
    paths, expected = {}, {}
    for key, name in input_names(clients, alpha).items():
        matches = [path for path in root.rglob(Path(name).name) if path.as_posix().endswith(name)]
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected exactly one {name} under {root}, found {len(matches)}")
        if file_sha256(matches[0]) != manifest[name]:
            raise ValueError(f"Input differs from the recorded checksum: {name}")
        paths[key], expected[name] = matches[0], manifest[name]
    return paths, expected


def load_trust_frames(train_path: Path, test_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = [pd.read_csv(path, low_memory=False) for path in (train_path, test_path)]
    for frame in frames:
        frame[TARGET] = frame[TARGET].astype(str).str.strip().replace({
            "ON_OFF_SELF_PROMOTING": "SELF_PROMOTING",
            "SELF_PROMO": "SELF_PROMOTING",
        })
    selected = [frame[[*TRUST_FEATURES, TARGET]] for frame in frames]
    for frame in selected:
        if frame[TRUST_FEATURES].isna().any().any():
            raise ValueError("Behavior features contain missing values")
        if sorted(frame[TARGET].unique()) != TRUST_CLASSES:
            raise ValueError(f"Unexpected Trust-IoV taxonomy: {sorted(frame[TARGET].unique())}")
    train = preprocess_trust_iov_df(selected[0], reference_df=selected[0])
    test = preprocess_trust_iov_df(selected[1], reference_df=selected[0])
    return train, test


def window_view(full: SlidingWindowDataset, starts) -> SlidingWindowDataset:
    view = copy.copy(full)  # shares X and y; only the window starts differ
    view.starts = np.asarray(starts, dtype=np.int64)
    return view


def load_episode_data(paths: dict, clients: int):
    """Client training views, the unlabeled server proxy view and the test set."""
    encoder = LabelEncoder()
    encoder.fit(TRUST_CLASSES)
    train, test = load_trust_frames(paths["train"], paths["test"])
    full = SlidingWindowDataset(train, TRUST_FEATURES, TARGET, WINDOW, TRAIN_STRIDE, encoder)
    spec = read_json(paths["windows"])
    split = read_json(paths["proxy"])
    if (spec.get("format"), spec.get("episode_len"), spec.get("seed")) != ("episode_windows_v1", 3, 42):
        raise ValueError("Not a length-3, seed-42 episode window map")
    if (spec["classes"], spec["window_size"], spec["stride"], spec["train_rows"], spec["num_clients"]) != (
            TRUST_CLASSES, WINDOW, TRAIN_STRIDE, len(full.X), clients):
        raise ValueError("Episode map does not match the data, window or client count")
    if (split.get("format"), split.get("source_sha256"), split.get("num_clients")) != (
            "episode_proxy_split_v1", file_sha256(paths["windows"]), clients):
        raise ValueError("Proxy split was not derived from this episode map")
    if set(spec["clients"]) != {str(cid) for cid in range(clients)} or set(split["clients"]) != set(spec["clients"]):
        raise ValueError(f"Expected exactly client IDs 0 through {clients - 1}")
    labels = full.y[full.starts + WINDOW - 1]
    for cid in range(clients):
        starts = np.asarray(spec["clients"][str(cid)], dtype=np.int64)
        counts = np.bincount(labels[starts], minlength=len(TRUST_CLASSES)).tolist()
        if counts != spec["label_counts"][str(cid)]:
            raise ValueError(f"Client {cid}: window labels differ from the map")
    owned = np.sort(np.concatenate([np.asarray(v, dtype=np.int64) for v in split["clients"].values()]
                                   + [np.asarray(split["proxy"], dtype=np.int64)]))
    if not np.array_equal(owned, full.starts):
        raise ValueError("Client and proxy windows must cover every training window exactly once")
    views = [window_view(full, sorted(split["clients"][str(cid)])) for cid in range(clients)]
    proxy = window_view(full, sorted(split["proxy"]))
    test_set = SlidingWindowDataset(test, TRUST_FEATURES, TARGET, WINDOW, TEST_STRIDE, encoder)
    return views, proxy, test_set


def pilot_subset(dataset, count: int):
    return Subset(dataset, np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int).tolist())


def pilot_test(test_set: SlidingWindowDataset, count: int):
    labels = test_set.y[test_set.starts + test_set.window_size - 1]
    keep = sorted(int(index) for label in range(len(TRUST_CLASSES)) for index in np.flatnonzero(labels == label)[:count])
    return Subset(test_set, keep)


def build_fedcd_models(model_name: str, num_features: int, num_classes: int):
    """Same constructors and fusion widths as run_fedcd_simulation."""
    window_size = WINDOW
    if model_name == "StandardMLP":
        in_dim = num_features * window_size
        global_model = StandardMLP(in_features=in_dim, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=256, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "Standard1DCNN":
        global_model = Standard1DCNN(window_size=window_size, n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=128, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "StandardGRU":
        global_model = StandardGRU(n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=224, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "LightweightBERT":
        global_model = LightweightBERT(window_size=window_size, n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=256, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "EXLSTM":
        global_model = EXLSTM(window_size=window_size, n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=128, dim_m=128, fused_dim=128, num_components_J=3)
    elif model_name == "DAGSNet":
        global_model = DAGSNet(window_size=window_size, n_features=num_features, n_classes=num_classes)
        fusion_gmm = FedCDFeatureFusionAndGMM(dim_l=global_model.feature_dims[0], dim_m=128, fused_dim=128, num_components_J=3)
    else:
        raise ValueError(f"Unknown model architecture: {model_name}")
    return global_model, fusion_gmm


def rng_state(device: torch.device) -> dict:
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None)


def restore_rng(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if device.type == "cuda":
        if state["cuda"] is None:
            raise ValueError("A CUDA run cannot resume from a CPU segment")
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(content, path: Path) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(content, temp)
    temp.replace(path)


def run_case(directory: Path, case: dict, paths: dict, device: str, pilot: int, rounds: int, stop_after: int) -> None:
    model_name, num_clients, seed = case["model"], case["clients"], case["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_classes = len(TRUST_CLASSES)
    label_names = TRUST_CLASSES

    views, proxy_dataset, test_dataset = load_episode_data(paths, num_clients)
    if pilot:
        views = [pilot_subset(view, pilot) for view in views]
        proxy_dataset = pilot_subset(proxy_dataset, pilot * 4)
        test_dataset = pilot_test(test_dataset, pilot)

    print(f"\n{'=' * 80}", flush=True)
    print(f"  RUNNING FEDCD: {model_name.upper()} | TRUSTIOV EPISODE | K={num_clients} | ALPHA {case['alpha']}", flush=True)
    print(f"  Rounds: {rounds} | Client Batch: {CLIENT_BATCH} | Proxy Batch: {case['proxy_batch']}", flush=True)
    print(f"  Distillation Setup: GMM Components J=3 | MMD lambda=0.1 | Temperature tau=2.0", flush=True)
    print(f"  Device: {device}", flush=True)
    print(f"{'=' * 80}", flush=True)

    global_model, fusion_gmm = build_fedcd_models(model_name, len(TRUST_FEATURES), num_classes)
    latent_dim = global_model.latent_dim
    test_loader = DataLoader(test_dataset, batch_size=EVAL_BATCH, shuffle=False, drop_last=False,
                             pin_memory=(device == "cuda"))
    proxy_loader = DataLoader(proxy_dataset, batch_size=case["proxy_batch"], shuffle=True, drop_last=False,
                              pin_memory=(device == "cuda"))
    clients = []
    for cid, view in enumerate(views):
        if len(view) > 0:
            clients.append(FedCDClient(cid, view, batch_size=CLIENT_BATCH, lr=case["lr"], device=device))
    if len(clients) != num_clients:
        raise ValueError("Every client must keep at least one training window")

    print(f"  Active Clients: {len(clients)} | Model: {model_name} (Latent Dim d={latent_dim})", flush=True)
    print(f"  Train Windows: {sum(len(c.dataset) for c in clients):,} | Proxy Windows: {len(proxy_dataset):,} | Test Windows: {len(test_dataset):,}", flush=True)

    server = FedCDServer(global_model, fusion_gmm, proxy_loader, lr=case["lr"], device=device)

    ckpt_dir = directory / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path = ckpt_dir / "server_state_latest.pt"
    if model_name == "DAGSNet":
        with open(ckpt_dir / "classifier_config.json", "w") as f:
            json.dump(DAGSNET_CONFIG, f, indent=2)

    round_history, start = [], 0
    if state_path.is_file():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        if saved["case_id"] != case["id"] or saved["pilot"] != pilot:
            raise ValueError("Resume state belongs to another case")
        start = saved["round"]
        server.global_model.load_state_dict(saved["model_state_dict"])
        server.fusion_gmm.load_state_dict(saved["fusion_gmm_state_dict"])
        server.optimizer.load_state_dict(saved["optimizer_state_dict"])
        round_history = saved["round_history"]
        restore_rng(saved["rng"], server.device)
        print(f"  Resumed after round {start}", flush=True)
    if not start < stop_after <= rounds:
        raise ValueError(f"Segment must advance from round {start} to at most {rounds}")

    for r in range(start + 1, stop_after + 1):
        t0 = time.time()
        client_models = []
        client_weights = []
        round_train_loss = 0.0

        # 1. Local Client Training (Private D_k)
        for client in clients:
            local_model = copy.deepcopy(server.global_model)
            loss_epoch = client.train_epoch(local_model)
            if model_name == "DAGSNet":
                # CPU teacher storage preserves FP32 weights and full participation.
                local_model.zero_grad(set_to_none=True)
                local_model.cpu()
            client_models.append(local_model)
            client_weights.append(len(client.dataset))
            round_train_loss += loss_epoch

        # 2. Server Parameter Aggregation (Eq. 2)
        server.aggregate_parameters(client_models, client_weights)

        # 3. Server Consolidated Distillation on Proxy Dataset P (Eq. 3, 11, 12)
        distill_loss, feat_loss, logit_loss = server.distill_on_proxy(client_models, max_steps=DISTILL_STEPS)
        del client_models

        # 4. Global Evaluation on Master Test Set
        test_loss, test_acc, eval_metrics = evaluate_model(
            server.global_model, test_loader, num_classes, label_names, server.device
        )
        elapsed = time.time() - t0
        train_loss = round_train_loss / max(1, len(clients))

        eval_metrics["round"] = r
        eval_metrics["train_loss"] = float(train_loss)
        eval_metrics["distill_loss"] = float(distill_loss)
        eval_metrics["elapsed_s"] = float(elapsed)
        round_history.append(eval_metrics)

        # Save per-round sequential trajectory checkpoint strictly for audit
        atomic_save({
            "round": r,
            "seed": seed,
            "model_name": model_name,
            "dataset": "trustiov",
            "mode": f"dirichlet_alpha_{case['alpha']}",
            "num_clients": num_clients,
            "model_state_dict": {k: v.cpu().clone() for k, v in server.global_model.state_dict().items()},
            "fusion_gmm_state_dict": {k: v.cpu().clone() for k, v in server.fusion_gmm.state_dict().items()},
            "eval_metrics": eval_metrics,
            "class_names": label_names,
            **({"method": "FedCD", "classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if model_name == "DAGSNet" else {}),
        }, ckpt_dir / f"round_{r:02d}.pt")
        if model_name == "DAGSNet" and r == rounds:
            packed = server.global_model.compressed_state_dict()
            packed.update(seed=seed, round=r)
            atomic_save(packed, ckpt_dir / f"classifier_int8_round_{r:02d}.pt")
        atomic_save({
            "case_id": case["id"], "pilot": pilot, "round": r,
            "model_state_dict": server.global_model.state_dict(),
            "fusion_gmm_state_dict": server.fusion_gmm.state_dict(),
            "optimizer_state_dict": server.optimizer.state_dict(),
            "round_history": round_history,
            "rng": rng_state(server.device),
        }, state_path)

        print(
            f"  Round {r:>2}/{rounds} ({elapsed:.1f}s) | "
            f"Loss: {eval_metrics['loss']:.4f} | "
            f"Acc: {eval_metrics['accuracy']*100:.2f}% | "
            f"Macro-F1: {eval_metrics['macro_f1']:.4f} | "
            f"Distill: {distill_loss:.4f} | "
            f"MCC: {eval_metrics['mcc']:.4f}",
            flush=True,
        )

    if stop_after == rounds:
        write_json(directory / "results.json", {
            "config": case, "pilot": pilot, "class_names": label_names, "method": "FedCD",
            "client_windows": [len(c.dataset) for c in clients], "proxy_windows": len(proxy_dataset),
            "test_windows": len(test_dataset), "round_history": round_history,
            "final_metrics": round_history[-1], "final_macro_f1": round_history[-1]["macro_f1"],
            **({"classifier_extension": copy.deepcopy(DAGSNET_CONFIG)} if model_name == "DAGSNet" else {}),
        })


# =============================================================================
# 9E. CASE COMMAND LINE (one case per call; Kaggle sessions chain segments)
# =============================================================================

def code_identity() -> dict:
    return {"runner": file_sha256(Path(__file__).resolve())}


def read_bundle(directory: Path, case: dict, identity: dict) -> dict:
    status = read_json(directory / "status.json")
    if status["state"] not in ("COMPLETE", "PAUSED") or status["case_id"] != case["id"] \
            or read_json(directory / "configuration.json") != case:
        raise ValueError(f"Not a committed segment of {case['id']}: {directory}")
    if read_json(directory / "run_identity.json") != identity:
        raise ValueError(f"Source, inputs or execution settings changed: {directory}")
    number = status["completed_round"]
    checkpoints = directory / "checkpoints"
    missing = [r for r in range(1, number + 1) if not (checkpoints / f"round_{r:02d}.pt").is_file()]
    if missing or not (checkpoints / "server_state_latest.pt").is_file():
        raise ValueError(f"Missing checkpoints in {directory}: {missing}")
    return status


def import_segment(source: Path, directory: Path) -> None:
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary) / "segment"
        staging.mkdir()
        shutil.copytree(source / "checkpoints", staging / "checkpoints")
        for name in ("configuration.json", "run_identity.json", "status.json", "case.log"):
            shutil.copyfile(source / name, staging / name)
        staging.replace(directory)


class CaseLog:
    def __init__(self, stream):
        self.stream = stream
        self.console = sys.stdout

    def write(self, message):
        self.console.write(message)
        return self.stream.write(message)

    def flush(self):
        self.console.flush()
        self.stream.flush()


def execute(args, case: dict) -> None:
    manifest = read_json(Path(args.inputs_manifest))
    paths, expected = locate_inputs(Path(args.data_root), manifest, case["clients"], case["alpha"])
    if args.pilot and (args.device != "cpu" or args.pilot < 2):
        raise ValueError("Use a CPU pilot with at least two windows per client")
    if not args.pilot and args.device != "cuda":
        raise ValueError("A formal case requires CUDA")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU accelerator before running a formal case")
    rounds = args.pilot_rounds if args.pilot else ROUNDS
    target = args.stop_after if args.stop_after is not None else rounds
    if not 1 <= target <= rounds:
        raise ValueError(f"Segment must end at a round between 1 and {rounds}")
    directory = Path(args.output) / ("pilots" if args.pilot else "runs") / case["id"]
    identity = dict(source=code_identity(), inputs=expected, pilot=args.pilot, rounds=rounds, device=args.device,
                    threads=args.threads,
                    versions={name: package_version(name) for name in ("torch", "numpy", "pandas", "scikit-learn")})
    directory.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume_from:
        previous = read_bundle(Path(args.resume_from), case, identity)
        start = previous["completed_round"]
        if previous["state"] != "PAUSED" or start >= target:
            raise ValueError("Requested end round must advance the resumed case")
        import_segment(Path(args.resume_from), directory)
    else:
        directory.mkdir(exist_ok=False)
    torch.set_num_threads(args.threads)
    write_json(directory / "configuration.json", case)
    write_json(directory / "run_identity.json", identity)
    status = dict(case_id=case["id"], state="RUNNING", completed_round=start, final_round=rounds, pilot=args.pilot,
                  resumed_from=str(args.resume_from) if args.resume_from else None,
                  gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None)
    write_json(directory / "status.json", status)
    with (directory / "case.log").open("a", encoding="utf-8", buffering=1) as stream:
        with redirect_stdout(CaseLog(stream)):
            print(f"  {case['id']} | {args.device} | rounds {start + 1}-{target}/{rounds}", flush=True)
            try:
                run_case(directory, case, paths, args.device, args.pilot, rounds, target)
            except Exception:
                traceback.print_exc(file=stream)
                write_json(directory / "status.json", dict(status, state="FAILED"))
                raise
    state = "COMPLETE" if target == rounds else "PAUSED"
    write_json(directory / "status.json", dict(status, state=state, completed_round=target))
    print(f"{state}: {directory} (round {target}/{rounds})", flush=True)


def main():
    parser = argparse.ArgumentParser(description="FedCD on Trust-IoV episode partitions, one case per call")
    parser.add_argument("action", choices=("audit", "run", "plan"))
    parser.add_argument("--model", choices=BACKBONES, default="StandardMLP")
    parser.add_argument("--clients", type=int, choices=CLIENT_COUNTS, default=100)
    parser.add_argument("--alpha", choices=ALPHAS, default="0.01")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--data-root", default="/kaggle/input")
    parser.add_argument("--inputs-manifest", required=True)
    parser.add_argument("--output", default=f"/kaggle/working/{RUN_ROOT}")
    parser.add_argument("--resume-from")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4, 8), default=4)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--pilot-rounds", type=int, default=2)
    args = parser.parse_args()
    if args.action == "plan":
        cases = campaign()
        if len({case["id"] for case in cases}) != 108:
            raise ValueError("Expected 108 unique cases")
        print(json.dumps(cases, indent=2))
        return
    case = make_case(args.model, args.clients, args.alpha, args.seed)
    manifest = read_json(Path(args.inputs_manifest))
    paths, _ = locate_inputs(Path(args.data_root), manifest, case["clients"], case["alpha"])
    print(f"Inputs verified for {case['id']}: " + ", ".join(f"{key}={path}" for key, path in paths.items()), flush=True)
    if args.action == "run":
        execute(args, case)


if __name__ == "__main__":
    main()
