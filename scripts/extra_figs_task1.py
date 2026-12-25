"""Re-draw two saturated Task-1 figures from the saved CSV/JSON (no re-training).

* fig_feature_comparison.png : best silhouette per feature family + noise margin sigma*
* fig_algorithm_comparison.png: internal indices & runtime of the five clustering algorithms

Run:  python scripts/extra_figs_task1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dm2026.common import FIG_DIR, RESULTS_DIR, setup_matplotlib  # noqa: E402

DISPLAY = {"pixel": "pixel", "hand": "hand", "resnet50": "ResNet50", "res_multi": "ResNet50-L34",
           "convnext_tiny": "ConvNeXt-T", "dinov2_vits14": "DINOv2-S", "res+dinov2": "ResNet+DINOv2"}
COLORS = {"pixel": "#7f7f7f", "hand": "#ff7f0e", "resnet50": "#2ca02c", "res_multi": "#d62728",
          "convnext_tiny": "#9467bd", "dinov2_vits14": "#8c564b", "res+dinov2": "#e377c2"}


def main():
    setup_matplotlib()
    base = RESULTS_DIR / "task1"
    figd = FIG_DIR / "task1"
    df = pd.read_csv(base / "expA_feature_kmeans.csv")
    m = json.load(open(base / "metrics.json", encoding="utf-8"))
    sig = {r["feature"]: r["sigma_crit_95"] for r in m["experiment_E_noise_margin"]["rows"]}

    fams = ["pixel", "hand", "resnet50", "res_multi", "res+dinov2", "convnext_tiny", "dinov2_vits14"]
    best = df.loc[df.groupby("feature")["silhouette"].idxmax()].set_index("feature").loc[fams]
    dims = best["dim"].astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9))
    ax = axes[0]
    labels = [f"{DISPLAY[f]}\n({d} d)" for f, d in zip(fams, dims)]
    vals = best["silhouette"].values
    bars = ax.barh(range(len(fams)), vals, color=[COLORS[f] for f in fams], height=0.62)
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Silhouette (KMeans, K=6, best preprocessing)")
    ax.set_xlim(0.55, 0.775)
    ax.set_title("(a) Cluster separation of each representation")
    for i, v in enumerate(vals):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.35)
    ax.set_axisbelow(True)

    ax = axes[1]
    sv = [sig[f] for f in fams]
    ax.barh(range(len(fams)), sv, color=[COLORS[f] for f in fams], height=0.62)
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([DISPLAY[f] for f in fams], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(r"Noise margin $\sigma^*$ (Gaussian noise, ACC$<$0.95)")
    ax.set_xlim(0, 0.36)
    ax.set_title("(b) Robustness to representation noise")
    for i, v in enumerate(sv):
        ax.text(v + 0.006, i, f"{v:.2f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figd / "fig_feature_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- algorithm comparison ------------------------------------------------
    da = pd.read_csv(base / "expB_algorithms.csv")
    names = da["algorithm"].tolist()
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
    ax = axes[0]
    ax.bar(x - 0.26, da["silhouette"], width=0.26, label="Silhouette", color="#1f77b4")
    ax.bar(x, da["CH"] / 1000.0, width=0.26, label=r"CH / $10^3$", color="#ff7f0e")
    ax.bar(x + 0.26, da["DB"], width=0.26, label="Davies-Bouldin", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax.set_title("(a) Internal indices")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)

    ax = axes[1]
    ax.bar(x - 0.18, da["ACC"], width=0.36, label="ACC", color="#1f77b4")
    ax.bar(x + 0.18, da["ARI"], width=0.36, label="ARI", color="#d62728")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_ylim(0.80, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax.set_title("(b) External agreement (ARI/ACC)")
    for i, v in enumerate(da["ACC"]):
        ax.text(i - 0.18, v + 0.003, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)

    ax = axes[2]
    ax.bar(x - 0.18, da["n_clusters_found"], width=0.36, label="clusters found", color="#9467bd")
    ax.bar(x + 0.18, da["time_s"], width=0.36, label="time (s)", color="#8c564b")
    ax.axhline(6, color="k", lw=0.6, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax.set_title("(c) Number of clusters found / runtime")
    for i, v in enumerate(da["n_clusters_found"]):
        ax.text(i - 0.18, v + 0.1, f"{int(v)}", ha="center", fontsize=7.5)
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figd / "fig_algorithm_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("saved", figd)


if __name__ == "__main__":
    main()