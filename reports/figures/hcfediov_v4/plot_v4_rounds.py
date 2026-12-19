"""Round-by-round Macro-F1 of HC-FedIoV V4 against V3 and the baselines, in the style of hcfediov_v2_mixed/plot_mixed_rounds.py.

Reads the workstation backups under HPC_Backups and writes, next to this script:
  - fig1_v4_mixed_vs_baselines.png : mixed fleet K=100, mean over seeds 42/1042/2042, V4 with a +/-1 SD band
  - fig2_v4_homog_k10.png          : homogeneous fleet K=10, seed 42, mean over the six backbones
  - fig3_v4_homog_k100.png         : homogeneous fleet K=100, seed 42, mean over the six backbones
  - v4_rounds.csv                  : the plotted values (table view)
V4 (calibrated) is the headline score; V4 (anchor head) is the same run without server calibration.
V3 is the approved no-EMA score (diagnostic_raw_global) of the V3 runs; EMA was dropped from the method.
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
CURVES = OUT / "homog_baseline_curves_seed42.json"  # baseline round curves extracted from the seed-42 workbooks
SEEDS = (42, 1042, 2042)
DATASETS = (("ciciov", "CIC-IoV2024"), ("trustiov", "Trust-IoV"))
ALPHAS = ("0.5", "0.1", "0.01")
BACKBONES = {"StandardMLP": "MLP", "Standard1DCNN": "CNN", "StandardGRU": "GRU",
             "LightweightBERT": "BERT", "EXLSTM": "EXLSTM", "DAGSNet": "DAGSNet"}
MIXED = {
    "V4": "HCFedIoV_V4_mixed_3seeds",
    "HC-FedIoV V3": "HCFedIoV_V3_mixed_3seeds",
    "FedMRL": "FedMRL_mixed_3seeds_r2",
    "FedTGP": "FedTGP_mixed_3seeds",
    "FedKD": "FedKD_mixed_3seeds",
    "FedSA": "FedSA_mixed_3seeds",
    "FedProto": "FedProto_mixed_3seeds",
}
MIXED_BASELINES = ("FedMRL", "FedTGP", "FedKD", "FedSA", "FedProto")
# Homogeneous baselines that ran all six backbones at seed 42 (TFL excluded: broken run).
HOMOG_BASELINES = ("FedNH", "FedLSA", "CAFedCL", "FedPLVM", "FedSA", "FedMRL", "FedTGP")

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
CONTEXT = "#b3b3b3"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"


# ---------------------------------------------------------------- mixed fleet
def mixed_history(method, dataset, alpha, seed):
    pattern = str(BACKUPS / MIXED[method] / "*" / "runs" / f"{dataset}_k100_alpha_{alpha}_seed{seed}" / "results.json")
    files = glob.glob(pattern)
    if len(files) != 1:
        raise FileNotFoundError(f"{method} {dataset} alpha={alpha} seed={seed}: {len(files)} matches")
    return json.loads(Path(files[0]).read_text(encoding="utf-8"))["round_history"]


def mixed_series(method, dataset, alpha, scope="deployed"):
    runs = []
    for seed in SEEDS:
        h = mixed_history(method, dataset, alpha, seed)
        if scope == "anchor":
            runs.append([r["diagnostic_anchor_head"]["fleet"]["macro_f1"] for r in h])
        elif scope == "raw":
            runs.append([r["diagnostic_raw_global"]["fleet"]["macro_f1"] for r in h])
        else:
            runs.append([r["fleet"]["macro_f1"] for r in h])
    rounds = list(range(1, len(runs[0]) + 1))
    return rounds, [st.mean(v) for v in zip(*runs)], [st.stdev(v) for v in zip(*runs)]


# ---------------------------------------------------------- homogeneous fleet
def homog_v3():
    """V3 no-EMA curves, keyed like homog_v4."""
    res = {}
    for f in glob.glob(str(BACKUPS / "HCFedIoV_V3_seed42_all" / "*" / "runs" / "*" / "results" / "*.json")):
        for mode, rec in json.loads(Path(f).read_text(encoding="utf-8")).items():
            key = ("CIC-IoV2024" if rec["dataset"] == "ciciov" else "Trust-IoV", BACKBONES[rec["model"]],
                   str(rec["num_clients"]), mode.split("_")[-1])
            res[key] = [r["diagnostic_raw_global"]["macro_f1"] for r in rec["round_history"]]
    if len(res) != 72:
        raise RuntimeError(f"expected 72 V3 homogeneous cells, found {len(res)}")
    return res


def homog_v4():
    res = {}
    for f in glob.glob(str(BACKUPS / "HCFedIoV_V4_seed42_all" / "*" / "runs" / "*" / "results" / "*.json")):
        for mode, rec in json.loads(Path(f).read_text(encoding="utf-8")).items():
            key = ("CIC-IoV2024" if rec["dataset"] == "ciciov" else "Trust-IoV", BACKBONES[rec["model"]],
                   str(rec["num_clients"]), mode.split("_")[-1])
            h = rec["round_history"]
            res[key] = {"cal": [r["macro_f1"] for r in h], "anchor": [r["diagnostic_anchor_head"]["macro_f1"] for r in h]}
    if len(res) != 72:
        raise RuntimeError(f"expected 72 V4 homogeneous cells, found {len(res)}")
    return res


def homog_series(curves, dataset, k, alpha):
    """Mean over the six backbones for V4 (cal, anchor) and each full-coverage baseline."""
    out = {}
    names = [("V4 cal", None), ("V4 anchor", None), ("V3", None)] + [(b, b) for b in HOMOG_BASELINES]
    for name, base in names:
        runs = []
        for mod in BACKBONES.values():
            if name == "V3":
                runs.append(curves["v3"][(dataset, mod, k, alpha)])
            elif base is None:
                runs.append(curves["v4"][(dataset, mod, k, alpha)]["cal" if name == "V4 cal" else "anchor"])
            else:
                runs.append(curves["base"][f"{dataset}|{base}|{mod}|{k}|{alpha}"])
        if len({len(r) for r in runs}) != 1:
            raise RuntimeError(f"{name} {dataset} K={k} alpha={alpha}: unequal round counts")
        out[name] = (list(range(1, len(runs[0]) + 1)), [st.mean(v) for v in zip(*runs)], [st.stdev(v) for v in zip(*runs)])
    return out


# ------------------------------------------------------------------- drawing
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


def draw_line(ax, r, m, color, sd=None, dashed=False):
    if sd is not None:
        ax.fill_between(r, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=color, alpha=0.15, linewidth=0, zorder=2)
    # V3 is drawn dashed on top: it nearly coincides with the V4 anchor head and would otherwise be hidden.
    ax.plot(r, m, color=color, linewidth=2, zorder=5 if dashed else 3, solid_capstyle="round",
            linestyle=(0, (4, 2.5)) if dashed else "-")
    ax.scatter([r[-1]], [m[-1]], s=22, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)


def finish(fig, axes, title, subtitle, handles):
    for i in range(2):
        axes[i, 0].set_ylabel("Fleet Macro-F1" if "mixed" in title else "Macro-F1", color=TEXT_2, fontsize=9)
    for j in range(3):
        axes[1, j].set_xlabel("Communication round", color=TEXT_2, fontsize=9)
    fig.suptitle(title, x=0.06, y=0.985, ha="left", fontsize=13, color=TEXT)
    fig.text(0.06, 0.945, subtitle, fontsize=9, color=TEXT_2)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.935), ncol=4, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0.02, 0.0, 0.97, 0.90))
    return fig


def mixed_figure(rows):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=SURFACE, sharey="row")
    for i, (ds, ds_name) in enumerate(DATASETS):
        ymax = 0.9 if ds == "ciciov" else 0.6
        for j, alpha in enumerate(ALPHAS):
            ax = axes[i, j]
            for b in MIXED_BASELINES:
                r, m, sd = mixed_series(b, ds, alpha)
                ax.plot(r, m, color=CONTEXT, linewidth=1.2, zorder=1)
                rows.append(("mixed", ds_name, "100", alpha, b, r, m, sd))
            ends = []
            for method, scope, color, label, band in (("HC-FedIoV V3", "raw", S3, "HC-FedIoV V3", False),
                                                      ("V4", "anchor", S2, "HC-FedIoV V4 (anchor)", True),
                                                      ("V4", "deployed", S1, "HC-FedIoV V4 (cal)", True)):
                r, m, sd = mixed_series(method, ds, alpha, scope)
                draw_line(ax, r, m, color, sd if band else None, dashed=method == "HC-FedIoV V3")
                if method == "V4":
                    ends.append((r[-1], m[-1], f"{m[-1]:.3f}"))
                rows.append(("mixed", ds_name, "100", alpha, label, r, m, sd))
            style_axis(ax, f"{ds_name}  ·  α = {alpha}", r, ymax)
            place_end_labels(ax, ends, ymax)
    handles = [
        plt.Line2D([], [], color=S1, linewidth=2, label="HC-FedIoV V4 (calibrated, ±1 SD band)"),
        plt.Line2D([], [], color=S2, linewidth=2, label="HC-FedIoV V4 (anchor head, ±1 SD band)"),
        plt.Line2D([], [], color=S3, linewidth=2, linestyle=(0, (4, 2.5)), label="HC-FedIoV V3 (no EMA)"),
        plt.Line2D([], [], color=CONTEXT, linewidth=1.2, label="Baselines: FedMRL, FedTGP, FedKD, FedSA, FedProto"),
    ]
    return finish(fig, axes, "HC-FedIoV V4 vs V3 and baselines, mixed fleet K = 100",
                  "Mean over seeds 42, 1042, 2042; shaded band = ±1 SD across seeds; end labels give the final-round mean of V4.", handles)


def homog_figure(curves, k, rows):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=SURFACE, sharey="row")
    for i, (_, ds_name) in enumerate(DATASETS):
        for j, alpha in enumerate(ALPHAS):
            ax = axes[i, j]
            s = homog_series(curves, ds_name, k, alpha)
            for b in HOMOG_BASELINES:
                r, m, sd = s[b]
                ax.plot(r, m, color=CONTEXT, linewidth=1.2, zorder=1)
                rows.append(("homogeneous", ds_name, k, alpha, b, r, m, sd))
            ends = []
            for name, color, label in (("V3", S3, "HC-FedIoV V3"), ("V4 anchor", S2, "HC-FedIoV V4 (anchor)"),
                                       ("V4 cal", S1, "HC-FedIoV V4 (cal)")):
                r, m, sd = s[name]
                draw_line(ax, r, m, color, dashed=name == "V3")
                ends.append((r[-1], m[-1], f"{m[-1]:.3f}"))
                rows.append(("homogeneous", ds_name, k, alpha, label, r, m, sd))
            style_axis(ax, f"{ds_name}  ·  α = {alpha}", r, 1.0)
            place_end_labels(ax, ends, 1.0)
    handles = [
        plt.Line2D([], [], color=S1, linewidth=2, label="HC-FedIoV V4 (calibrated)"),
        plt.Line2D([], [], color=S2, linewidth=2, label="HC-FedIoV V4 (anchor head)"),
        plt.Line2D([], [], color=S3, linewidth=2, linestyle=(0, (4, 2.5)), label="HC-FedIoV V3 (no EMA)"),
        plt.Line2D([], [], color=CONTEXT, linewidth=1.2, label="Baselines: " + ", ".join(HOMOG_BASELINES)),
    ]
    return finish(fig, axes, f"HC-FedIoV V4 vs V3 and baselines, homogeneous fleet K = {k}",
                  "Seed 42; each line is the mean over the six backbones (MLP, CNN, GRU, BERT, EXLSTM, DAGSNet); "
                  "only baselines that ran all six are shown.", handles)


def main():
    curves = {"v4": homog_v4(), "v3": homog_v3(), "base": json.loads(Path(CURVES).read_text(encoding="utf-8"))}
    rows = []
    mixed_figure(rows).savefig(OUT / "fig1_v4_mixed_vs_baselines.png", dpi=200, facecolor=SURFACE)
    homog_figure(curves, "10", rows).savefig(OUT / "fig2_v4_homog_k10.png", dpi=200, facecolor=SURFACE)
    homog_figure(curves, "100", rows).savefig(OUT / "fig3_v4_homog_k100.png", dpi=200, facecolor=SURFACE)
    with open(OUT / "v4_rounds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fleet", "dataset", "K", "alpha", "method", "round", "macro_f1_mean", "macro_f1_sd"])
        for fleet, ds, k, alpha, method, r, m, sd in rows:
            for x in range(len(r)):
                w.writerow([fleet, ds, k, alpha, method, r[x], f"{m[x]:.6f}", f"{sd[x]:.6f}"])


if __name__ == "__main__":
    main()
