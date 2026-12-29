import json
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "figures" / "data"
OUT = ROOT / "figures"
RES = ROOT / "results"

BLUE = "#0070C0"
ORANGE = "#ED7D31"
GREEN = "#00B050"
RED = "#C00000"
LBLUE = "#8FAADC"
GRAY = "#A6A6A6"
DARK = "#222222"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def frame(ax, grid=True):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(0.9)
    ax.set_facecolor("white")
    if grid:
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E4E4E4", linewidth=0.6, linestyle="-")
        ax.xaxis.grid(False)


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


def main():
    d = pd.read_csv(DATA / "fig1_class_dist.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    bars = ax.bar(d["Class"], d["Count"], color=BLUE, edgecolor="black", linewidth=0.7, width=0.62)
    ax.bar_label(bars, fmt="%d", fontsize=9, padding=2)
    ax.set_ylabel("Number of training images")
    ax.set_xlabel("Lesion class")
    ax.set_ylim(0, 5400)
    ax.set_yticks(np.arange(0, 5400, 1000))
    frame(ax)
    save(fig, "fig1_class_distribution")

    labels = ["MBv3", "EffNet", "Dense", "D+BS", "LA-Net", "LA-KD", "KD-256", "Ours+TTA"]
    tags = ["base_mobilenetv3_focal", "base_efficientnet_b0_ce", "base_densenet121_ce",
            "base_densenet121_focal", "msa_focal_noms", "kd_best", "kd_best256", "kd_best256_tta"]
    means, stds = [], []
    for tag in tags:
        if tag == "kd_best256_tta":
            vs = [json.loads(open(f, encoding="utf-8").read())["macro_f1"]
                  for f in glob.glob(str(RES / "kd_best256" / "tta_seed*.json"))]
        else:
            vs = [json.loads(open(f, encoding="utf-8").read())["test"]["macro_f1"]
                  for f in glob.glob(str(RES / tag / "seed*.json"))]
        means.append(np.mean(vs)); stds.append(np.std(vs, ddof=1) if len(vs) > 1 else 0.0)
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    colors = [GRAY, GRAY, GRAY, LBLUE, LBLUE, BLUE, BLUE, ORANGE]
    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=colors, edgecolor="black", linewidth=0.7, width=0.62,
                  yerr=stds, error_kw=dict(ecolor="black", capsize=3, elinewidth=0.9, capthick=0.8))
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + max(stds) + 0.004, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Test macro-F1")
    ax.set_xlabel("Method")
    ax.set_ylim(0.60, 0.77)
    ax.set_yticks(np.arange(0.60, 0.78, 0.04))
    frame(ax)
    save(fig, "fig2_main_comparison")

    d = pd.read_csv(DATA / "fig3_kd_temp.csv")
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(d["Temperature"], d["MacroF1"], color=BLUE, linewidth=1.6, linestyle="-",
            marker="s", markersize=6.5, markerfacecolor=BLUE, markeredgecolor="black", markeredgewidth=0.7)
    for x0, y0 in zip(d["Temperature"], d["MacroF1"]):
        ax.annotate(f"{y0:.3f}", (x0, y0), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xlabel("Knowledge distillation temperature T")
    ax.set_ylabel("Test macro-F1")
    ax.set_xticks(d["Temperature"])
    ax.set_ylim(0.68, 0.755)
    ax.set_yticks(np.arange(0.68, 0.76, 0.02))
    frame(ax)
    save(fig, "fig3_kd_temperature")

    d = pd.read_csv(DATA / "fig4_alpha.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.plot(d["Alpha"], d["MacroF1"], color=BLUE, linewidth=1.6, linestyle="--",
            marker="s", markersize=6.5, markerfacecolor=BLUE, markeredgecolor="black", label="Macro-F1")
    ax.plot(d["Alpha"], d["Accuracy"], color=ORANGE, linewidth=1.6, linestyle=":",
            marker="o", markersize=6.5, markerfacecolor=ORANGE, markeredgecolor="black", label="Accuracy")
    for xx, y1, y2 in zip(d["Alpha"], d["MacroF1"], d["Accuracy"]):
        ax.annotate(f"{y1:.3f}", (xx, y1), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5)
        ax.annotate(f"{y2:.3f}", (xx, y2), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    ax.set_xlabel("Balanced sampling strength $\\alpha$")
    ax.set_ylabel("Score")
    ax.set_xticks(d["Alpha"]); ax.set_xticklabels(["0 (none)", "0.5", "1.0 (full)"])
    ax.set_ylim(0.65, 0.87)
    ax.set_yticks(np.arange(0.65, 0.88, 0.05))
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=1.0, edgecolor="black")
    frame(ax)
    save(fig, "fig4_sampler_alpha")

    d = pd.read_csv(DATA / "fig5_tta.csv")

    before_s, after_s = [], []
    for t in ["msa_focal", "msa_focal_noms", "msa_focal_noattn", "kd_best", "kd_best256"]:
        b = [json.loads(open(f, encoding="utf-8").read())["test"]["macro_f1"]
             for f in glob.glob(str(RES / t / "seed*.json"))]
        a = [json.loads(open(f, encoding="utf-8").read())["macro_f1"]
             for f in glob.glob(str(RES / t / "tta_seed*.json"))]
        before_s.append(np.std(b, ddof=1)); after_s.append(np.std(a, ddof=1))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(d["Model"])); w = 0.34
    b1 = ax.bar(x - w / 2, d["Before"], w, color=LBLUE, edgecolor="black", linewidth=0.7,
                yerr=before_s, error_kw=dict(ecolor="black", capsize=3, elinewidth=0.8), label="Single view")
    b2 = ax.bar(x + w / 2, d["After"], w, color=BLUE, edgecolor="black", linewidth=0.7,
                yerr=after_s, error_kw=dict(ecolor="black", capsize=3, elinewidth=0.8), label="3-view TTA")
    ax.set_xticks(x); ax.set_xticklabels(d["Model"])
    ax.set_ylabel("Test macro-F1")
    ax.set_xlabel("Model")
    ax.set_ylim(0.69, 0.745)
    ax.set_yticks(np.arange(0.69, 0.75, 0.01))
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=1.0, edgecolor="black", ncol=2)
    frame(ax)
    save(fig, "fig5_tta_effect")

    d = pd.read_csv(DATA / "fig6_perclass.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(d["Class"])); w = 0.36
    ax.bar(x - w / 2, d["Ours"], w, color=ORANGE, edgecolor="black", linewidth=0.7, label="LA-Net + KD (ours)")
    ax.bar(x + w / 2, d["DenseNet"], w, color=LBLUE, edgecolor="black", linewidth=0.7, label="DenseNet121 + Focal/BS")
    ax.set_xticks(x); ax.set_xticklabels(d["Class"])
    ax.set_ylabel("Per-class recall")
    ax.set_xlabel("Lesion class")
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=1.0, edgecolor="black")
    frame(ax)
    save(fig, "fig6_per_class_recall")

    d = pd.read_csv(DATA / "fig7_curves.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.plot(d["Epoch"], d["ValAcc"], color=ORANGE, linestyle="-", linewidth=1.6,
            marker="o", markevery=2, markersize=4.5, markerfacecolor=ORANGE, markeredgecolor="black",
            label="Validation accuracy")
    ax.plot(d["Epoch"], d["ValF1"], color=BLUE, linestyle="--", linewidth=1.6,
            marker="s", markevery=2, markersize=4.5, markerfacecolor=BLUE, markeredgecolor="black",
            label="Validation macro-F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation score")
    ax.set_xlim(1, 24); ax.set_xticks(np.arange(1, 25, 4))
    ax.set_ylim(0.40, 1.0); ax.set_yticks(np.arange(0.4, 1.01, 0.1))
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=1.0, edgecolor="black")
    frame(ax)
    save(fig, "fig7_training_curves")

    cm = np.array(json.load(open(RES / "kd_best256" / "seed42.json", encoding="utf-8"))["test"]["confusion"])
    cn = json.load(open(r"D:\msa_net_data\data\ham10000\splits\class_names.json", encoding="utf-8"))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(cn))); ax.set_xticklabels(cn, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(cn))); ax.set_yticklabels(cn)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    for i in range(len(cn)):
        for j in range(len(cn)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_linewidth(0.8)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("black"); s.set_linewidth(0.8)
    save(fig, "fig8_confusion_matrix")

    print("ALL SVIP-STYLE FIGURES DONE")


if __name__ == "__main__":
    main()
