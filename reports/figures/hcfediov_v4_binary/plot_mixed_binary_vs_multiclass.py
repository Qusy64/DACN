"""HC-FedIoV V4 (calibrated) on Trust-IoV, mixed fleet K=100: binary IsAttacking label vs the 4-class label.

9 cases per label (alpha in {0.5, 0.1, 0.01} x seeds {42, 1042, 2042}); fleet metrics = mean over the 100 clients.
Writes, next to this script:
  - fig3_mixed_rounds_macro_f1.png : round-by-round fleet Macro-F1, mean of 3 seeds (+/-1 SD band), all-BENIGN floors
  - fig4_mixed_final_per_case.png  : final-round Macro-F1 and MCC of every case, 4-class vs binary
  - mixed_binary_vs_multiclass.csv : the plotted final values (table view)
"""
import csv
import glob
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_binary_vs_multiclass import BACKUPS, COLOR, FLOOR, GRID, LABEL, OUT, SURFACE, TEXT, TEXT_2, style

RUNS = {"4-class": "HCFedIoV_V4_mixed_3seeds", "binary": "HCFedIoV_V4_binary_mixed_3seeds"}
ALPHAS, SEEDS = ("0.5", "0.1", "0.01"), ("42", "1042", "2042")


def load(pkg):
    cases, floors = {}, set()
    for f in glob.glob(str(BACKUPS / pkg / "*" / "runs" / "trustiov_k100_*" / "results.json")):
        _, _, _, alpha, seed = Path(f).parent.name.split("_")
        h = json.loads(Path(f).read_text(encoding="utf-8"))["round_history"]
        if len(h) != 30:
            raise RuntimeError(f"{pkg} {f}: {len(h)} rounds")
        last = h[-1]["fleet"]
        support = {c: v["support"] for c, v in last["per_class"].items()}
        p = support["BENIGN"] / sum(support.values())
        floors.add(round(2 * p / (1 + p) / len(support), 6))
        attack = [c for c in last["per_class"] if c != "BENIGN"]
        cases[(alpha, seed[4:])] = dict(f1=[r["fleet"]["macro_f1"] for r in h], mcc=last["mcc"],
                                        attack_recall=st.mean(last["per_class"][c]["recall"] for c in attack))
    if len(cases) != 9 or len(floors) != 1:
        raise RuntimeError(f"{pkg}: {len(cases)} cases, floors {floors}")
    return cases, floors.pop()


def fig_rounds(data, floors):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor=SURFACE, sharey=True)
    rounds = list(range(1, 31))
    for ax, alpha in zip(axes, ALPHAS):
        style(ax, f"Mixed fleet K = 100  ·  α = {alpha}")
        ax.set_xlim(1, 30)
        ax.set_ylim(0, 1)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ends = []
        for name in ("4-class", "binary"):
            ax.axhline(floors[name], color=FLOOR, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
            runs = [data[name][(alpha, s)]["f1"] for s in SEEDS]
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
        ax.set_xlabel("Communication round", color=TEXT_2, fontsize=9)
    for name in ("4-class", "binary"):
        axes[2].annotate(f"floor {floors[name]:.3f}", (30, floors[name]), xytext=(30.4, floors[name] - 0.035),
                         va="center", fontsize=7, color=TEXT_2, annotation_clip=False)
    axes[0].set_ylabel("Fleet Macro-F1 (mean of 3 seeds)", color=TEXT_2, fontsize=9)
    fig.suptitle("HC-FedIoV V4 on Trust-IoV: binary vs 4-class label, mixed fleet (K = 100), seeds 42/1042/2042",
                 x=0.06, y=0.98, ha="left", fontsize=13, color=TEXT)
    fig.text(0.06, 0.905, "Calibrated model, test set, mean over 100 clients. Band = ±1 SD across seeds. "
             "Dotted line = Macro-F1 of predicting every window BENIGN.", fontsize=9, color=TEXT_2)
    handles = [plt.Line2D([], [], color=COLOR[n], linewidth=2, label=LABEL[n]) for n in ("4-class", "binary")]
    handles.append(plt.Line2D([], [], color=FLOOR, linewidth=1, linestyle=(0, (3, 3)), label="All-BENIGN floor"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.89), ncol=3, frameon=False,
               fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0.02, 0.0, 0.96, 0.86))
    fig.savefig(OUT / "fig3_mixed_rounds_macro_f1.png", dpi=180, facecolor=SURFACE)
    plt.close(fig)


def fig_cases(data, floors):
    order = [(a, s) for a in ALPHAS for s in SEEDS]
    labels = [f"α{a}  seed {s}" for a, s in order]
    y = list(range(len(order)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=SURFACE, sharey=True)
    value = lambda name, c, metric: data[name][c]["f1"][-1] if metric == "f1" else data[name][c]["mcc"]
    for ax, metric, title in ((axes[0], "f1", "Final fleet Macro-F1"), (axes[1], "mcc", "Final fleet MCC")):
        style(ax, title)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left", pad=34)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        for yy, c in zip(y, order):
            a, b = value("4-class", c, metric), value("binary", c, metric)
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
        for sep in (3, 6):
            ax.axhline(len(order) - sep - 0.5, color=GRID, linewidth=1)
        ma = st.mean(value("4-class", c, metric) for c in order)
        mb = st.mean(value("binary", c, metric) for c in order)
        ax.set_xlabel(f"mean: 4-class {ma:.3f}  ·  binary {mb:.3f}", color=TEXT_2, fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8, color=TEXT)
    axes[0].set_ylim(-0.7, len(order) - 0.3)
    fig.suptitle("Final round, every case: 4-class vs binary label (HC-FedIoV V4 calibrated, mixed fleet K = 100)",
                 x=0.03, y=0.985, ha="left", fontsize=13, color=TEXT)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=COLOR[n], label=LABEL[n])
               for n in ("4-class", "binary")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.025, 0.94), ncol=2, frameon=False,
               fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(OUT / "fig4_mixed_final_per_case.png", dpi=180, facecolor=SURFACE)
    plt.close(fig)
    with (OUT / "mixed_binary_vs_multiclass.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["alpha", "seed", "macro_f1_4class", "macro_f1_binary", "gap", "mcc_4class", "mcc_binary",
                    "attack_recall_4class_mean_of_3", "attack_recall_binary"])
        for c in order:
            a, b = data["4-class"][c], data["binary"][c]
            w.writerow([c[0], c[1], f"{a['f1'][-1]:.4f}", f"{b['f1'][-1]:.4f}", f"{b['f1'][-1] - a['f1'][-1]:+.4f}",
                        f"{a['mcc']:.4f}", f"{b['mcc']:.4f}", f"{a['attack_recall']:.4f}",
                        f"{b['attack_recall']:.4f}"])


def main():
    data, floors = {}, {}
    for name, pkg in RUNS.items():
        data[name], floors[name] = load(pkg)
    fig_rounds(data, floors)
    fig_cases(data, floors)
    print("floors", floors)


if __name__ == "__main__":
    main()
