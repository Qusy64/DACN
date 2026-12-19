"""HC-FedIoV V4 (calibrated) on Trust-IoV: binary IsAttacking label vs the 4-class label.

Homogeneous fleet, seed 42, 36 cells (6 backbones x K in {10, 100} x alpha in {0.5, 0.1, 0.01}).
Reads the workstation backups and writes, next to this script:
  - fig1_rounds_macro_f1.png : round-by-round Macro-F1, mean over the six backbones (+/-1 SD band),
                               with the all-BENIGN Macro-F1 floor of each label
  - fig2_final_per_cell.png  : final-round Macro-F1 and MCC of every cell, 4-class vs binary
  - binary_vs_multiclass.csv : the plotted final values (table view)
The all-BENIGN floor is the Macro-F1 of predicting every window BENIGN on the test set.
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
RUNS = {"4-class": "HCFedIoV_V4_seed42_all", "binary": "HCFedIoV_V4_binary_seed42_all"}
BACKBONES = {"standardmlp": "MLP", "standard1dcnn": "1D-CNN", "standardgru": "GRU",
             "lightweightbert": "LightweightBERT", "exlstm": "EXLSTM", "dagsnet": "DAGSNet"}
KS, ALPHAS = ("10", "100"), ("0.5", "0.1", "0.01")

SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
FLOOR = "#9c9c9c"
COLOR = {"4-class": "#257de0", "binary": "#f47230"}
LABEL = {"4-class": "4-class label (derived)", "binary": "Binary label (IsAttacking)"}


def load(pkg):
    cells, floors = {}, set()
    for f in glob.glob(str(BACKUPS / pkg / "*" / "runs" / "*_trustiov_*" / "results" / "*.json")):
        case = Path(f).parents[1].name
        model, _, k, _, alpha = case.split("_")
        rec = next(iter(json.loads(Path(f).read_text(encoding="utf-8")).values()))
        h = rec["round_history"]
        if len(h) != 30:
            raise RuntimeError(f"{pkg} {case}: {len(h)} rounds")
        support = {c: v["support"] for c, v in h[-1]["per_class"].items()}
        p = support["BENIGN"] / sum(support.values())
        floors.add(round(2 * p / (1 + p) / len(support), 6))
        cells[(model, k[1:], alpha)] = dict(f1=[r["macro_f1"] for r in h], mcc=h[-1]["mcc"],
                                             attack_recall=h[-1]["per_class"].get("ATTACK", {}).get("recall"))
    if len(cells) != 36 or len(floors) != 1:
        raise RuntimeError(f"{pkg}: {len(cells)} cells, floors {floors}")
    return cells, floors.pop()


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left", pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)


def fig_rounds(data, floors):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=SURFACE, sharey=True)
    rounds = list(range(1, 31))
    for i, k in enumerate(KS):
        for j, alpha in enumerate(ALPHAS):
            ax = axes[i, j]
            style(ax, f"K = {k}  ·  α = {alpha}")
            ax.set_xlim(1, 30)
            ax.set_ylim(0, 1)
            ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
            ends = []
            for name in ("4-class", "binary"):
                ax.axhline(floors[name], color=FLOOR, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
                runs = [data[name][(m, k, alpha)]["f1"] for m in BACKBONES]
                mean = [st.mean(v) for v in zip(*runs)]
                sd = [st.stdev(v) for v in zip(*runs)]
                ax.fill_between(rounds, [a - b for a, b in zip(mean, sd)], [a + b for a, b in zip(mean, sd)],
                                color=COLOR[name], alpha=0.13, linewidth=0, zorder=2)
                ax.plot(rounds, mean, color=COLOR[name], linewidth=2, zorder=3, solid_capstyle="round")
                ax.scatter([30], [mean[-1]], s=22, color=COLOR[name], edgecolor=SURFACE, linewidth=1.5, zorder=4)
                ends.append(mean[-1])
            for y in ends:
                ax.annotate(f"{y:.3f}", (30, y), xytext=(30.4, y), va="center", fontsize=8, color=TEXT,
                            annotation_clip=False)
            if j == 2:
                for name in ("4-class", "binary"):
                    ax.annotate(f"floor {floors[name]:.3f}", (30, floors[name]), xytext=(30.4, floors[name] - 0.035),
                                va="center", fontsize=7, color=TEXT_2, annotation_clip=False)
    for i in range(2):
        axes[i, 0].set_ylabel("Macro-F1 (mean of 6 backbones)", color=TEXT_2, fontsize=9)
    for j in range(3):
        axes[1, j].set_xlabel("Communication round", color=TEXT_2, fontsize=9)
    fig.suptitle("HC-FedIoV V4 on Trust-IoV: binary vs 4-class label, homogeneous fleet, seed 42",
                 x=0.06, y=0.985, ha="left", fontsize=13, color=TEXT)
    fig.text(0.06, 0.945, "Calibrated model, test set. Band = ±1 SD across the six backbones. "
             "Dotted line = Macro-F1 of predicting every window BENIGN.", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=COLOR[n], linewidth=2, label=LABEL[n]) for n in ("4-class", "binary")]
    handles.append(plt.Line2D([], [], color=FLOOR, linewidth=1, linestyle=(0, (3, 3)), label="All-BENIGN floor"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.935), ncol=3, frameon=False,
               fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0.02, 0.0, 0.96, 0.90))
    fig.savefig(OUT / "fig1_rounds_macro_f1.png", dpi=180, facecolor=SURFACE)
    plt.close(fig)


def fig_cells(data, floors):
    order = [(m, k, a) for m in BACKBONES for k in KS for a in ALPHAS]
    labels = [f"{BACKBONES[m]}  K{k}  α{a}" for m, k, a in order]
    y = list(range(len(order)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 11), facecolor=SURFACE, sharey=True)
    for ax, metric, title in ((axes[0], "f1", "Final Macro-F1"), (axes[1], "mcc", "Final MCC")):
        style(ax, title)
        ax.title.set_position((0, 1.0))
        ax.set_title(title, color=TEXT, fontsize=10, loc="left", pad=34)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        for yy, cell in zip(y, order):
            a = data["4-class"][cell]["f1"][-1] if metric == "f1" else data["4-class"][cell]["mcc"]
            b = data["binary"][cell]["f1"][-1] if metric == "f1" else data["binary"][cell]["mcc"]
            ax.plot([a, b], [yy, yy], color="#cfcfcf", linewidth=2, zorder=1, solid_capstyle="round")
            ax.scatter([a], [yy], s=40, color=COLOR["4-class"], edgecolor=SURFACE, linewidth=1.5, zorder=3)
            ax.scatter([b], [yy], s=40, color=COLOR["binary"], edgecolor=SURFACE, linewidth=1.5, zorder=3)
        if metric == "f1":
            ax.set_xlim(0, 1)
            for name in ("4-class", "binary"):
                ax.axvline(floors[name], color=FLOOR, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
                ax.annotate(f"all-BENIGN floor\n{floors[name]:.3f}", (floors[name], len(order) - 0.3),
                            ha="center", va="bottom", fontsize=7, color=TEXT_2, annotation_clip=False)
        else:
            ax.set_xlim(-0.1, 1)
            ax.axvline(0, color=FLOOR, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
            ax.annotate("chance\n0", (0, len(order) - 0.3), ha="center", va="bottom", fontsize=7, color=TEXT_2,
                        annotation_clip=False)
        for sep in range(6, len(order), 6):
            ax.axhline(len(order) - sep - 0.5, color=GRID, linewidth=1)
        mean_a = st.mean((data["4-class"][c]["f1"][-1] if metric == "f1" else data["4-class"][c]["mcc"]) for c in order)
        mean_b = st.mean((data["binary"][c]["f1"][-1] if metric == "f1" else data["binary"][c]["mcc"]) for c in order)
        ax.set_xlabel(f"mean: 4-class {mean_a:.3f}  ·  binary {mean_b:.3f}", color=TEXT_2, fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8, color=TEXT)
    axes[0].set_ylim(-0.7, len(order) - 0.3)
    fig.suptitle("Final round, every cell: 4-class vs binary label (HC-FedIoV V4 calibrated, seed 42)",
                 x=0.03, y=0.99, ha="left", fontsize=13, color=TEXT)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=COLOR[n], label=LABEL[n])
               for n in ("4-class", "binary")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.025, 0.972), ncol=2, frameon=False,
               fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(OUT / "fig2_final_per_cell.png", dpi=180, facecolor=SURFACE)
    plt.close(fig)
    with (OUT / "binary_vs_multiclass.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["backbone", "K", "alpha", "macro_f1_4class", "macro_f1_binary", "gap", "mcc_4class",
                    "mcc_binary", "attack_recall_binary"])
        for c in order:
            a, b = data["4-class"][c], data["binary"][c]
            w.writerow([BACKBONES[c[0]], c[1], c[2], f"{a['f1'][-1]:.4f}", f"{b['f1'][-1]:.4f}",
                        f"{b['f1'][-1] - a['f1'][-1]:+.4f}", f"{a['mcc']:.4f}", f"{b['mcc']:.4f}",
                        f"{b['attack_recall']:.4f}"])


def main():
    data, floors = {}, {}
    for name, pkg in RUNS.items():
        data[name], floors[name] = load(pkg)
    fig_rounds(data, floors)
    fig_cells(data, floors)
    print("floors", floors)


if __name__ == "__main__":
    main()
