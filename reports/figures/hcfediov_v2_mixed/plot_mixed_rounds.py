"""Round-by-round Macro-F1 of HC-FedIoV V2 in the K=100 mixed fleet.

Reads the workstation backups under HPC_Backups and writes, next to this script:
  - fig1_v2_vs_baselines.png : deployed V2 vs V1 and the five mixed baselines
  - fig2_v2_scopes.png       : deployed V2 vs its group-only and shared-aux-only scopes
  - mixed_rounds.csv         : the plotted values (table view)
Every line is the mean over seeds 42, 1042 and 2042; V2 lines carry a +/-1 SD band.
"""
import csv
import glob
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
BACKUPS = ROOT / "HPC_Backups"
OUT = Path(__file__).resolve().parent
SEEDS = (42, 1042, 2042)
DATASETS = (("ciciov", "CIC-IoV2024"), ("trustiov", "Trust-IoV"))
ALPHAS = ("0.5", "0.1", "0.01")
METHODS = {
    "HC-FedIoV V2": "HCFedIoV_V2_mixed_3seeds/runs",
    "HC-FedIoV V1": "HCFedIoV_mixed_3seeds",
    "FedMRL": "FedMRL_mixed_3seeds_r2",
    "FedTGP": "FedTGP_mixed_3seeds",
    "FedKD": "FedKD_mixed_3seeds",
    "FedSA": "FedSA_mixed_3seeds",
    "FedProto": "FedProto_mixed_3seeds",
}
BASELINES = ("FedMRL", "FedTGP", "FedKD", "FedSA", "FedProto")

# Reference palette, light mode (dataviz references/palette.md).
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
CONTEXT = "#b3b3b3"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"


def history(method, dataset, alpha, seed):
    pattern = str(BACKUPS / METHODS[method] / "*" / "runs" / f"{dataset}_k100_alpha_{alpha}_seed{seed}" / "results.json")
    files = glob.glob(pattern)
    if len(files) != 1:
        raise FileNotFoundError(f"{method} {dataset} alpha={alpha} seed={seed}: {len(files)} matches")
    return json.loads(Path(files[0]).read_text(encoding="utf-8"))["round_history"]


def series(method, dataset, alpha, scope="deployed"):
    runs = []
    for seed in SEEDS:
        h = history(method, dataset, alpha, seed)
        if scope == "deployed":
            runs.append([r["fleet"]["macro_f1"] for r in h])
        elif scope == "group_only":
            runs.append([r["diagnostic_group_model_only"]["fleet"]["macro_f1"] for r in h])
        elif scope == "aux_only":
            runs.append([r["diagnostic_shared_aux_only"]["macro_f1"] for r in h])
    rounds = list(range(1, len(runs[0]) + 1))
    mean = [st.mean(v) for v in zip(*runs)]
    sd = [st.stdev(v) for v in zip(*runs)]
    return rounds, mean, sd


def style_axis(ax, title, rounds, ymax):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left", pad=6)
    ax.set_xlim(1, rounds[-1])
    ax.set_ylim(0, ymax)
    step = 1 if rounds[-1] <= 10 else 5
    ax.set_xticks([1] + list(range(step, rounds[-1] + 1, step))[1 if step == 1 else 0:])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)


def place_end_labels(ax, labels, ymax):
    """Draw final-round labels at the right edge, nudged apart so they never overlap."""
    gap = 0.045 * ymax
    labels = sorted(labels, key=lambda t: t[1])
    placed = []
    for x, y, text in labels:
        yy = y if not placed or y - placed[-1][1] >= gap else placed[-1][1] + gap
        placed.append((x, yy, text, y))
    for x, yy, text, y in placed:
        ax.annotate(text, (x, y), xytext=(x, yy), textcoords="data", va="center", fontsize=8, color=TEXT,
                    annotation_clip=False, ha="left")
        ax.texts[-1].set_x(x + 0.012 * x)


def figure(kind, rows):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=SURFACE, sharey="row")
    for i, (ds, ds_name) in enumerate(DATASETS):
        ymax = 0.8 if ds == "ciciov" else 0.6
        for j, alpha in enumerate(ALPHAS):
            ax = axes[i, j]
            if kind == "baselines":
                for b in BASELINES:
                    r, m, _ = series(b, ds, alpha)
                    ax.plot(r, m, color=CONTEXT, linewidth=1.2, zorder=1)
                    rows.append((ds_name, alpha, b, "deployed", r, m, None))
                lines = [("HC-FedIoV V1", "deployed", S2, "V1"), ("HC-FedIoV V2", "deployed", S1, "V2")]
            else:
                lines = [
                    ("HC-FedIoV V2", "group_only", S2, "Group only"),
                    ("HC-FedIoV V2", "aux_only", S3, "Aux only"),
                    ("HC-FedIoV V2", "deployed", S1, "Deployed"),
                ]
            ends = []
            for method, scope, color, label in lines:
                r, m, sd = series(method, ds, alpha, scope)
                if method == "HC-FedIoV V2":
                    ax.fill_between(r, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=color, alpha=0.15, linewidth=0, zorder=2)
                ax.plot(r, m, color=color, linewidth=2, zorder=3, solid_capstyle="round")
                ax.scatter([r[-1]], [m[-1]], s=22, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)
                if kind == "scopes" or method == "HC-FedIoV V2":
                    ends.append((r[-1], m[-1], f"{m[-1]:.3f}"))
                if method == "HC-FedIoV V2" or kind == "scopes":
                    rows.append((ds_name, alpha, method, scope, r, m, sd))
                else:
                    rows.append((ds_name, alpha, method, scope, r, m, None))
            style_axis(ax, f"{ds_name}  ·  α = {alpha}", r, ymax)
            place_end_labels(ax, ends, ymax)
            if j == 0:
                ax.set_ylabel("Fleet Macro-F1", color=TEXT_2, fontsize=9)
            if i == 1:
                ax.set_xlabel("Communication round", color=TEXT_2, fontsize=9)
    if kind == "baselines":
        handles = [
            plt.Line2D([], [], color=S1, linewidth=2, label="HC-FedIoV V2 (deployed, ±1 SD band)"),
            plt.Line2D([], [], color=S2, linewidth=2, label="HC-FedIoV V1"),
            plt.Line2D([], [], color=CONTEXT, linewidth=1.2, label="Baselines: FedMRL, FedTGP, FedKD, FedSA, FedProto"),
        ]
        title = "HC-FedIoV V2 vs V1 and baselines, mixed fleet K = 100"
    else:
        handles = [
            plt.Line2D([], [], color=S1, linewidth=2, label="Deployed (group + aux, 0.5 / 0.5)"),
            plt.Line2D([], [], color=S2, linewidth=2, label="Group model only"),
            plt.Line2D([], [], color=S3, linewidth=2, label="Shared aux MLP only"),
        ]
        title = "HC-FedIoV V2 evaluation scopes, mixed fleet K = 100"
    fig.suptitle(title, x=0.06, y=0.985, ha="left", fontsize=13, color=TEXT)
    fig.text(0.06, 0.945, "Mean over seeds 42, 1042, 2042; shaded band = ±1 SD across seeds; end labels give the final-round mean.",
             fontsize=9, color=TEXT_2)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.935), ncol=3, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0.02, 0.0, 0.97, 0.90))
    return fig


def main():
    rows = []
    figure("baselines", rows).savefig(OUT / "fig1_v2_vs_baselines.png", dpi=200, facecolor=SURFACE)
    figure("scopes", rows).savefig(OUT / "fig2_v2_scopes.png", dpi=200, facecolor=SURFACE)
    seen = set()
    with open(OUT / "mixed_rounds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "alpha", "method", "scope", "round", "macro_f1_mean", "macro_f1_sd"])
        for ds, alpha, method, scope, r, m, sd in rows:
            key = (ds, alpha, method, scope)
            if key in seen:
                continue
            seen.add(key)
            for k, x in enumerate(r):
                w.writerow([ds, alpha, method, scope, x, f"{m[k]:.6f}", "" if sd is None else f"{sd[k]:.6f}"])


if __name__ == "__main__":
    main()
