import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures"
DATA = OUT / "data"

BLUE = "#0070C0"
ORANGE = "#ED7D31"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def frame(ax):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.9)
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E4E4E4", linewidth=0.6)
    ax.xaxis.grid(False)


def stats(tag, n_expect=5):
    fs = sorted(glob.glob(str(RES / tag / "seed*.json")))
    vals = [json.load(open(f, encoding="utf-8")) for f in fs]
    if len(vals) < n_expect:
        return None
    f1 = np.array([v["test"]["macro_f1"] for v in vals])
    acc = np.array([v["test"]["acc"] for v in vals])
    return dict(n=len(vals), f1=f1.mean(), f1_sd=f1.std(ddof=1), acc=acc.mean(), acc_sd=acc.std(ddof=1))


def main():
    configs = [("kd_temp05", 0.5), ("kd_best", 1.0), ("kd_noms", 2.0), ("kd_temp4", 4.0)]
    rows = []
    for tag, T in configs:
        s = stats(tag)
        if s is None:
            print("skip incomplete", tag)
            continue
        rows.append(dict(T=T, **s))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if len(df) < 4:
        print("temperature sweep incomplete; existing figure kept")
        return
    df.to_csv(DATA / "fig3_kd_temp.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.9, 3.2))
    ax.errorbar(df["T"], df["f1"], yerr=df["f1_sd"], color=BLUE, marker="s", markersize=6.5,
                markerfacecolor=BLUE, markeredgecolor="black", markeredgewidth=0.7,
                linewidth=1.5, linestyle="-", capsize=3.2, elinewidth=1.0, label="Macro-F1")
    for _, r in df.iterrows():
        ax.annotate(f"{r['f1']:.3f}", (r["T"], r["f1"] + r["f1_sd"]), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Knowledge distillation temperature $T$")
    ax.set_ylabel("Test macro-F1")
    ax.set_xticks([0.5, 1.0, 2.0, 4.0])
    ax.set_xticklabels(["0.5", "1.0", "2.0", "4.0"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.45, 4.45)
    lo = min(df["f1"] - df["f1_sd"]) - 0.006
    hi = max(df["f1"] + df["f1_sd"]) + 0.032
    ax.set_ylim(lo, hi)
    frame(ax)
    save(fig, "fig3_kd_temperature")

    configs = [("msa_focal_nosamp", 0.0), ("msa_focal_pow05", 0.5), ("msa_focal", 1.0)]
    rows = []
    for tag, a in configs:
        s = stats(tag)
        if s is None:
            print("skip incomplete", tag)
            continue
        rows.append(dict(alpha=a, **s))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if len(df) == 3:
        df.to_csv(DATA / "fig4_sampler_alpha.csv", index=False)
    else:
        print("alpha sweep incomplete; leaving the existing single-seed figure untouched")
        return

    fig, ax = plt.subplots(figsize=(4.9, 3.2))
    ax.errorbar(df["alpha"], df["acc"], yerr=df["acc_sd"], color=ORANGE, marker="o", markersize=6.5,
                markerfacecolor=ORANGE, markeredgecolor="black", markeredgewidth=0.7,
                linewidth=1.5, linestyle=":", capsize=3.2, elinewidth=1.0, label="Accuracy")
    ax.errorbar(df["alpha"], df["f1"], yerr=df["f1_sd"], color=BLUE, marker="s", markersize=6.5,
                markerfacecolor=BLUE, markeredgecolor="black", markeredgewidth=0.7,
                linewidth=1.5, linestyle="--", capsize=3.2, elinewidth=1.0, label="Macro-F1")
    for _, r in df.iterrows():
        ax.annotate(f"{r['f1']:.3f}", (r["alpha"], r["f1"]), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=9)
        ax.annotate(f"{r['acc']:.3f}", (r["alpha"], r["acc"]), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9)
    ax.set_xlabel("Balanced sampling strength $\\alpha$")
    ax.set_ylabel("Score")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0 (none)", "0.5", "1.0 (full)"])
    allv = np.concatenate([df["f1"] - df["f1_sd"], df["acc"] + df["acc_sd"]])
    ax.set_ylim(np.floor((df["f1"] - df["f1_sd"]).min() * 50) / 50 - 0.01,
                np.ceil((df["acc"] + df["acc_sd"]).max() * 50) / 50 + 0.01)
    frame(ax)
    leg = ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=1.0,
                    edgecolor="black", borderpad=0.4, handlelength=1.8, borderaxespad=0.4)
    leg.get_frame().set_linewidth(0.9)
    save(fig, "fig4_sampler_alpha")


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
