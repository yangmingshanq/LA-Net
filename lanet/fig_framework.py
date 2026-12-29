from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

BLUE_F, BLUE_E = "#DEEBF7", "#0070C0"
ORG_F, ORG_E = "#FBE5D6", "#C55A11"
GRAY_F, GRAY_E = "#EDEDED", "#7F7F7F"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "font.size": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def box(ax, x, y, w, h, text, fc, ec, fs=8.0, bold=False, dashed=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9",
                           linewidth=1.0, edgecolor=ec, facecolor=fc,
                           linestyle=(0, (4, 2)) if dashed else "-", zorder=3)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", zorder=4, linespacing=1.22)


def arrow(ax, p1, p2, ls="-", lw=0.9, color="#333333", rad=0.0, ms=7.5, sa=0.8, sb=0.8):
    arr = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
                          linestyle=ls, color=color, zorder=2,
                          connectionstyle=f"arc3,rad={rad}", shrinkA=sa, shrinkB=sb)
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(7.4, 5.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(4, 97.5, "(a) Architecture of LA-Net", fontsize=9.6, fontweight="bold", va="top")
    ya, ha = 82, 11
    xa = [4, 20, 44, 61, 78]
    wa = [13, 21, 14, 14, 18]
    box(ax, xa[0], ya, wa[0], ha, "Input image\n$224^2$ / $256^2$", GRAY_F, GRAY_E)
    box(ax, xa[1], ya, wa[1], ha, "MobileNetV3-Large\nstage-5 features\n$960\\times H\\times W$ (stride 32)", BLUE_F, BLUE_E)
    box(ax, xa[2], ya, wa[2], ha, "$1\\times1$ Conv + BN\n+ SiLU\n(128 channels)", BLUE_F, BLUE_E)
    box(ax, xa[3], ya, wa[3], ha, "CBAM\nchannel $\\rightarrow$\nspatial attention", BLUE_F, BLUE_E)
    box(ax, xa[4], ya, wa[4], ha, "GAP $\\rightarrow$ Dropout\n$\\rightarrow$ FC (7)\n$\\rightarrow$ logits", BLUE_F, BLUE_E)
    ym = ya + ha / 2
    for i in range(4):
        arrow(ax, (xa[i] + wa[i] + 0.25, ym), (xa[i + 1] - 0.25, ym), ms=7.0)
    ax.text(50, 78.0, "3.08 M parameters   |   0.22 GFLOPs at $224^2$ (0.29 at $256^2$)",
            ha="center", va="top", fontsize=7.8, style="italic", color="#404040")

    ax.text(4, 70.0, "(b) Training: long-tailed objective + ensemble-to-single knowledge distillation",
            fontsize=9.6, fontweight="bold", va="top")

    y1, h1 = 52, 11
    xb = [4, 24.25, 44.5, 62.75, 79]
    wb = [17, 17, 15, 13, 17]
    box(ax, xb[0], y1, wb[0], h1, "HAM10000\ntraining set\n(7 classes, 58:1)", GRAY_F, GRAY_E)
    box(ax, xb[1], y1, wb[1], h1, "Class-balanced\nsampler ($\\alpha$=1)", GRAY_F, GRAY_E)
    box(ax, xb[2], y1, wb[2], h1, "LA-Net\n(student, 3.08 M)", BLUE_F, BLUE_E)
    box(ax, xb[3], y1, wb[3], h1, "Student\nlogits $z_s$", WHITE, BLUE_E)
    box(ax, xb[4], y1, wb[4], h1, "Focal loss\n$\\mathcal{L}_F$ ($\\gamma$=2)\n+ label $y$", ORG_F, ORG_E, fs=7.8)

    ym1 = y1 + h1 / 2
    for i in range(4):
        arrow(ax, (xb[i] + wb[i] + 0.25, ym1), (xb[i + 1] - 0.25, ym1), ms=7.0)

    y2, h2 = 34, 11
    box(ax, 4, y2, 44, h2,
        "Teacher ensemble (3 models, same split)\n"
        "MSA-Net full $\\cdot$ LA-Net $\\cdot$ MSA-Net w/o attn\n"
        "$p_T(x)=\\frac{1}{3}\\sum_{m=1}^{3}\\mathrm{softmax}(f_m(x))$",
        ORG_F, ORG_E, fs=7.4)
    box(ax, 79, y2, 17, h2, "KD loss\n$\\lambda T^2\\,\\mathrm{KL}(p_T\\,\\|\\,p_s^{T})$\n$T$=1.0, $\\lambda$=0.5", ORG_F, ORG_E, fs=7.4)

    arrow(ax, (48.25, y2 + h2 / 2), (78.75, y2 + h2 / 2), ms=7.5)

    x0 = (xb[3] + wb[3] / 2)
    x1 = (79 + 96) / 2
    ytop, ymid, ybot = y1 - 0.25, 49.0, y2 + h2 + 0.25
    ax.plot([x0, x0, x1], [ytop, ymid, ymid], color="#333333", lw=0.9, zorder=2,
            solid_capstyle="projecting", solid_joinstyle="miter")
    arrow(ax, (x1, ymid), (x1, ybot), ms=7.5, sa=0.0, sb=0.0)

    ax.text(50, 27.5, "Total loss:  $\\mathcal{L}=\\mathcal{L}_F+\\lambda T^2\\,\\mathrm{KL}(p_T\\,\\|\\,p_s^{T})$",
            ha="center", va="center", fontsize=8.0, style="italic", color="#404040")

    ax.text(4, 20.5, "(c) Inference: 3-view flip TTA with the trained student",
            fontsize=9.6, fontweight="bold", va="top")
    y3, h3 = 2.5, 10
    xc = [10.5, 28.0, 50.0, 74.5]
    wc = [14, 18, 21, 14]
    box(ax, xc[0], y3, wc[0], h3, "Test image\n$256^2$", GRAY_F, GRAY_E)
    box(ax, xc[1], y3, wc[1], h3, "LA-Net (student)\n3.08 M (same weights)", BLUE_F, BLUE_E)
    box(ax, xc[2], y3, wc[2], h3, "3-view TTA\n$\\{$I, H-flip, V-flip$\\}$\naverage softmax", BLUE_F, BLUE_E)
    box(ax, xc[3], y3, wc[3], h3, "Prediction\n(7-way class)", WHITE, BLUE_E)
    ym3 = y3 + h3 / 2
    for i in range(3):
        arrow(ax, (xc[i] + wc[i] + 0.25, ym3), (xc[i + 1] - 0.25, ym3), ms=7.0)

    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / "fig0_framework.png", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print("saved", OUT / "fig0_framework.png")


if __name__ == "__main__":
    main()
