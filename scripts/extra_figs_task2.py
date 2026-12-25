"""Redraw three Task-2 figures from the saved results (no re-training, no sklearn):

  fig_method_comparison.png  CV vs test bars (macro over categories)
  fig_roc_pr.png             ROC and PR curves on the test set
  fig_score_distribution.png fused score distribution on the test set

Why a separate script: the figures produced inside task2_anomaly.py had cosmetic
issues (legend overlapping the lowest bar, clipped value labels, PR panels
labelled (d)/(e)).  This script only redraws them from
results/task2/{metrics.json, scores.npz}; the numbers are unchanged.

Run:  python scripts/extra_figs_task2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dm2026.common import DATA_DIR, FIG_DIR, RESULTS_DIR, setup_matplotlib  # noqa: E402

plt = setup_matplotlib()
CATS = ["hazelnut", "zipper"]
OUT = RESULTS_DIR / "task2"
FIGD = FIG_DIR / "task2"


def load_labels():
    base = DATA_DIR / "Image_Anomaly_Detection"
    lab = json.load(open(base / "image_anomaly_labels.json", encoding="utf-8"))
    y = {}
    for cat in CATS:
        fs = sorted((base / cat / "test").glob("*.png"))
        y[cat] = np.array([1 if lab[f"{cat}/test/{p.name}"]["label"] == "bad" else 0 for p in fs])
    return y


def roc_curve_np(y, s):
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tps = np.cumsum(ys)
    fps = np.cumsum(1 - ys)
    P, N = ys.sum(), len(ys) - ys.sum()
    # collapse tied scores: keep the last index of each distinct score
    s_sorted = s[order]
    keep = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]
    return np.r_[0, fps[keep] / N], np.r_[0, tps[keep] / P]


def pr_curve_np(y, s):
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    P = ys.sum()
    s_sorted = s[order]
    keep = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]
    prec = tp[keep] / (tp[keep] + fp[keep])
    rec = tp[keep] / P
    return np.r_[1, prec], np.r_[0, rec]


def main():
    m = json.load(open(OUT / "metrics.json", encoding="utf-8"))
    z = np.load(OUT / "scores.npz")
    yte = load_labels()
    cv, te = m["cv_metrics"], m["test_metrics"]

    # ---------------- Fig: method comparison ------------------------------------
    names_sorted = sorted(te, key=lambda k: te[k]["macro"]["AUROC"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    yy = np.arange(len(names_sorted))
    axes[0].barh(yy - 0.2, [cv[n]["macro"]["AUROC"] for n in names_sorted], height=0.4, color="#4c72b0", label="5-fold CV AUROC")
    axes[0].barh(yy + 0.2, [cv[n]["macro"]["F1"] for n in names_sorted], height=0.4, color="#dd8452", label="5-fold CV F1")
    axes[0].set_yticks(yy, names_sorted, fontsize=7)
    axes[0].set_xlim(0.4, 1.16)
    axes[0].set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axes[0].set_title("(a) Cross-validation on train (OOF)")
    axes[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    axes[1].barh(yy - 0.2, [te[n]["macro"]["AUROC"] for n in names_sorted], height=0.4, color="#55a868", label="Test AUROC")
    axes[1].barh(yy + 0.2, [te[n]["macro"]["AUPRC"] for n in names_sorted], height=0.4, color="#c44e52", label="Test AUPRC")
    axes[1].set_title("(b) Held-out test set (macro over categories)")
    axes[1].set_xlim(0, 1.16)
    axes[1].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    for i, n in enumerate(names_sorted):
        axes[1].text(te[n]["macro"]["AUROC"] + 0.008, i - 0.2, f"{te[n]['macro']['AUROC']:.3f}", va="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGD / "fig_method_comparison.png")
    plt.close(fig)

    # ---------------- Fig: ROC / PR on test --------------------------------------
    rep = ["kNN[resnet50]", "PaDiM", "LinProbe[resnet50]", "FT-ResNet18", "Hybrid(fused)"]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4))
    for j, cat in enumerate(CATS):
        y = yte[cat]
        ax = axes[0, j]
        for n in rep:
            fpr, tpr = roc_curve_np(y, z[f"{n}__{cat}__test"])
            ax.plot(fpr, tpr, lw=1.1, label=f"{n} ({te[n][cat]['AUROC']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6)
        ax.set_title(f"({chr(97 + j)}) {cat}: ROC on test")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=6.3, loc="lower right")
        ax = axes[1, j]
        for n in rep:
            pr, rc = pr_curve_np(y, z[f"{n}__{cat}__test"])
            ax.plot(rc, pr, lw=1.1, label=f"{n} ({te[n][cat]['AUPRC']:.3f})")
        ax.axhline(y.mean(), color="k", ls="--", lw=0.6)
        ax.set_title(f"({chr(99 + j)}) {cat}: PR on test")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=6.3, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGD / "fig_roc_pr.png")
    plt.close(fig)

    # ---------------- Fig: score distribution (fused) ----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.6))
    for j, cat in enumerate(CATS):
        y = yte[cat]
        s = z[f"Hybrid(fused)__{cat}__test"]
        ax = axes[j]
        bins = np.linspace(0, 1, 26)
        ax.hist(s[y == 0], bins=bins, color="#74c476", alpha=0.8, label="normal")
        ax.hist(s[y == 1], bins=bins, color="#d62728", alpha=0.65, label="anomalous")
        ax.axvline(0.5, color="k", ls="--", lw=0.8, label="decision threshold 0.5")
        ax.set_title(f"{cat}: fused anomaly score on test")
        ax.set_xlabel("score"); ax.set_ylabel("count"); ax.legend(fontsize=6.5)
        acc = te["Hybrid(fused)"][cat]["accuracy"]
        ax.text(0.02, 0.95, f"max={s.max():.2f}\nACC={acc:.3f}", transform=ax.transAxes, va="top", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGD / "fig_score_distribution.png")
    plt.close(fig)
    print("redrew 3 figures in", FIGD)


if __name__ == "__main__":
    main()