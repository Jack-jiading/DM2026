"""Draw the schematic of the unified cross-modal anomaly-detection framework
(Fig. framework in chapter 6 of the report).

Run:  python scripts/fig_framework.py
Out:  results/figures/extension/fig_framework.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dm2026.common import FIG_DIR, setup_matplotlib  # noqa: E402

plt = setup_matplotlib()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

fig, ax = plt.subplots(figsize=(7.2, 2.75))
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")
ax.grid(False)


def box(x0, y0, x1, y1, text, fc, ec, fs=6.2, lw=0.9, ls="-", bold=False, tc="black"):
    ax.add_patch(
        FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.0,rounding_size=1.2",
                       linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, mutation_aspect=0.55))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.25)


def arrow(x0, y0, x1, y1, color="#333333", lw=0.9, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, linewidth=lw, color=color,
                                 shrinkA=0, shrinkB=0))


c_img = "#e8f1fb"; e_img = "#3b6ea5"
c_tab = "#eaf5e9"; e_tab = "#3f8a4a"
c_neu = "#fff4e0"; e_neu = "#b07a1a"
c_dec = "#f3e8f6"; e_dec = "#7a4a8a"

# ---- inputs ---------------------------------------------------------------
box(1, 23, 17, 37, "Image input\nhazelnut / zipper\n1024×1024 RGB / gray", c_img, e_img, fs=5.8)
box(1, 3, 17, 17, "Tabular input\nthyroid, 6 features\n(standardised)", c_tab, e_tab, fs=5.8)

# ---- layer 1: modality adapters -------------------------------------------
box(21, 23, 42, 37, "Image adapter (modality-specific)\nfrozen ResNet50 embedding\n2048-d, L2-normalised\n(or fine-tuned CNN)", c_img, e_img, fs=5.6)
box(21, 3, 42, 17, "Tabular adapter (modality-specific)\nStandardScaler → 6-d\n(optional PowerTransform)", c_tab, e_tab, fs=5.6)

# ---- layer 2: shared normality encoder -------------------------------------
box(45, 3, 74, 37, "", "#fdf8ee", e_neu, lw=1.1)
ax.text(59.5, 34.8, "Layer 2 · Shared normality encoder (UniSVDD)", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#7a5410")
box(47, 24, 55.5, 31, "A$_{img}$\n2048→128", "#ffffff", e_neu, fs=5.6)
box(47, 9, 55.5, 16, "A$_{tab}$\n6→128", "#ffffff", e_neu, fs=5.6)
box(58.5, 17.5, 72.5, 27.5, "Shared trunk T\n128 → 128 → 32\n(shared by both modalities)", "#ffffff", e_neu, fs=5.4)
ax.text(65.8, 12.6, "center c (32-d, learned)\nscore  $s(x)=\\|T(A_m(x))-c\\|^2$", ha="center", va="center", fontsize=5.6, color="#5a3d08")
ax.text(59.5, 5.6, "trained on normal samples only\n(image 320, tabular 1471)", ha="center", va="center", fontsize=5.1, color="#7a5410")

# ---- layer 3: conformal decision layer -------------------------------------
box(77, 3, 99.5, 37, "", "#faf3fb", e_dec, lw=1.1)
ax.text(88.25, 34.8, "Layer 3 · Conformal decision layer", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#5a2f6a")
ax.text(88.25, 29.5, "held-out NORMAL calibration scores\ns$_1^{cal}$, …, s$_n^{cal}$  (modality-agnostic)", ha="center", va="center", fontsize=5.5)
ax.text(88.25, 22.8, "conformal p-value\np(s) = (1 + #{i : s$_i^{cal}$ ≥ s}) / (n+1)", ha="center", va="center", fontsize=5.6)
box(79.5, 13.0, 97.0, 18.2, "call anomaly  iff  p(s) ≤ α", "#ffffff", e_dec, fs=5.9, bold=True)
ax.text(88.25, 8.4, "one nominal α for BOTH modalities\nfinite-sample guarantee:  E[FPR] ≤ α", ha="center", va="center", fontsize=5.5, color="#4a2058")

# ---- arrows ---------------------------------------------------------------
arrow(17, 30, 21, 30)
arrow(17, 10, 21, 10)
arrow(42, 30, 47, 27.8)
arrow(42, 10, 47, 12.8)
arrow(55.5, 27.5, 58.5, 24.5)
arrow(55.5, 12.5, 58.5, 19.5)
arrow(74, 20.5, 77, 20.5, style="-|>")
ax.text(75.5, 22.2, "s(x)", ha="center", va="bottom", fontsize=5.4)

# ---- bottom brackets --------------------------------------------------------
ax.annotate("", xy=(1, 0.5), xytext=(42, 0.5), arrowprops=dict(arrowstyle="<->", lw=0.7, color="#555555"))
ax.text(21.5, -1.6, "modality-specific (representation)", ha="center", va="center", fontsize=5.4, color="#555555")
ax.annotate("", xy=(45, 0.5), xytext=(99.5, 0.5), arrowprops=dict(arrowstyle="<->", lw=0.7, color="#555555"))
ax.text(72.25, -1.6, "modality-agnostic (normality model + calibrated decision)", ha="center", va="center", fontsize=5.4, color="#555555")

fig.tight_layout(pad=0.2)
out = FIG_DIR / "extension" / "fig_framework.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=300)
print("saved", out)