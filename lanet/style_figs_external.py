import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures"

BLUE = "#0070C0"
ORANGE = "#ED7D31"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})


def load(tag):
    fs = sorted(glob.glob(str(RES / f"pad_external_{tag}_seed*.json")))
    return [json.load(open(f, encoding="utf-8"))["masked5"] for f in fs]


def frame(ax, grid=True):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.9)
    if grid:
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E4E4E4", linewidth=0.6)


def main():
    cls = ["akiec", "bcc", "bkl", "mel", "nv"]
    kd = load("kd_best256")
    dn = load("base_densenet121_focal")

    def recall_stats(js):
        m = np.array([[j["per_class_recall"][c] for c in cls] for j in js])
        return m.mean(0), m.std(0, ddof=1) if len(js) > 1 else np.zeros(len(cls))

    km, ks = recall_stats(kd)
    dm, ds = recall_stats(dn)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.25, 1.0]})

    ax = axes[0]
    x = np.arange(len(cls))
    w = 0.36
    b1 = ax.bar(x - w / 2, km, w, yerr=ks, capsize=2.5, color=BLUE, edgecolor="black",
                linewidth=0.6, error_kw={"elinewidth": 0.9, "capthick": 0.9}, label="LA-Net+KD@256")
    b2 = ax.bar(x + w / 2, dm, w, yerr=ds, capsize=2.5, color=ORANGE, edgecolor="black",
                linewidth=0.6, error_kw={"elinewidth": 0.9, "capthick": 0.9}, label="DenseNet121+Focal/BS")
    for bars, errs in ((b1, ks), (b2, ds)):
        for rect, e in zip(bars, errs):
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + e + 0.025, f"{h:.2f}", ha="center",
                    va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(cls)
    ax.set_xlabel("Class (PAD-UFES-20, masked five-class task)")
    ax.set_ylabel("Per-class recall")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", pad=1.5)
    frame(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=1.0,
              edgecolor="black", borderpad=0.35, handlelength=1.2, borderaxespad=0.3)
    ax.text(-0.13, 1.02, "(a)", transform=ax.transAxes, fontsize=10, fontweight="bold")

    cms = np.array([np.array(j["confusion"], dtype=float) /
                    np.array(j["confusion"], dtype=float).sum(1, keepdims=True) for j in kd])
    cm = cms.mean(0)
    ax = axes[1]
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(cls)))
    ax.set_xticklabels(cls, rotation=40, ha="right")
    ax.set_yticks(np.arange(len(cls)))
    ax.set_yticklabels(cls)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(cls)):
        for j in range(len(cls)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.8,
                    color="white" if cm[i, j] > 0.55 else "black")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.8)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_linewidth(0.7)
    ax.text(-0.30, 1.02, "(b)", transform=ax.transAxes, fontsize=10, fontweight="bold")

    fig.tight_layout(w_pad=1.2)
    path = OUT / "fig9_pad_external.png"
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)

    np.savez(OUT / "data" / "fig9_pad_stats.npz", cls=np.array(cls), km=km, ks=ks, dm=dm, ds=ds, cm=cm)


if __name__ == "__main__":
    main()
