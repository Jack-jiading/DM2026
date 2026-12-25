"""Shared utilities for the DM2026 course project.

Directory layout (repository root = DM2026/):
    data/      raw datasets (not tracked by git)
    results/   metrics (json), logs, figures produced by the scripts
    src/       all experiment code (this package lives in src/dm2026/)
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SRC_DIR.parent
DATA_DIR = Path(os.environ.get("DM2026_DATA", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("DM2026_RESULTS", REPO_ROOT / "results"))
FIG_DIR = RESULTS_DIR / "figures"

RANDOM_SEED = 42


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:  # pragma: no cover
        pass


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"Not JSON serialisable: {type(o)}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_default)


def setup_matplotlib():
    """Times New Roman style, suitable for the two-column course report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 1.4,
        }
    )
    return plt


def binary_anomaly_metrics(y_true, scores, thr):
    """Image-level / sample-level binary anomaly-detection metrics.

    scores: higher = more anomalous.  y_true: 1 = anomalous (bad), 0 = normal.
    """
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score, roc_curve)

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores > thr).astype(int)
    fpr, tpr, _ = roc_curve(y_true, scores)
    tpr_at_5 = float(np.interp(0.05, fpr, tpr))
    fpr_at_95 = float(np.interp(0.95, tpr, fpr))
    order = np.argsort(-scores)
    ys = y_true[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / max(ys.sum(), 1)
    f1_curve = 2 * prec * rec / (prec + rec + 1e-12)
    k = int(np.argmax(f1_curve))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "AUROC": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan"),
        "AUPRC": float(average_precision_score(y_true, scores)),
        "TPR@FPR5%": tpr_at_5,
        "FPR@TPR95%": fpr_at_95,
        "threshold": float(thr),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "TP": int(cm[1, 1]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TN": int(cm[0, 0]),
        "bestF1_oracle": float(f1_curve[k]), "bestF1_thr": float(scores[order][k]),
    }


def bootstrap_auroc(y, s, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(np.asarray(y)[idx])) < 2:
            continue
        vals.append(roc_auc_score(np.asarray(y)[idx], np.asarray(s)[idx]))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.t0