"""Task 4: Unsupervised disease detection on the Thyroid dataset.

Protocol (as required by the assignment)
----------------------------------------
* training set  (1839 x 6): only healthy subjects (no label column);
* test set      (1933 x 6 + label): mixed healthy (0) / diseased (1);
* learn the pattern of healthy data on the training set, score every test
  record by its deviation from that pattern, then threshold.

Methods compared (all trained on the normal training set only)
---------------------------------------------------------------
Gaussian Mahalanobis distance, robust Mahalanobis (MinCovDet), kNN distance,
Local Outlier Factor, Isolation Forest, One-Class SVM (RBF), GMM negative
log-likelihood, PCA reconstruction error, Auto-Encoder reconstruction error
and a calibrated rank-average ensemble.  Power-transform variants test the
sensitivity to the heavy-tailed features.

Run:  python src/dm2026/task4_thyroid.py
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .common import DATA_DIR, FIG_DIR, RESULTS_DIR, RANDOM_SEED, ensure_dirs, save_json, set_seed, setup_matplotlib

TASK = "task4"
CONTAMINATION = 0.05   # prior fraction of anomalies used to set the threshold (no test labels used)
FEATURES = [f"feature_{i}" for i in range(1, 7)]


def _torch():
    import torch
    torch.set_num_threads(16)
    return torch


# ---------------------------------------------------------------------------
# Scores: higher = more anomalous
# ---------------------------------------------------------------------------
class AutoEncoderScorer:
    """MLP auto-encoder trained on normal records only; score = squared reconstruction error."""

    def __init__(self, dim=6, hidden=(16, 8), epochs=300, lr=1e-3, seeds=(0, 1, 2, 3, 4)):
        self.dim, self.hidden, self.epochs, self.lr, self.seeds = dim, hidden, epochs, lr, seeds

    def _one(self, Xtr, seed):
        torch = _torch()
        torch.manual_seed(seed)
        h1, h2 = self.hidden
        net = torch.nn.Sequential(
            torch.nn.Linear(self.dim, h1), torch.nn.ReLU(),
            torch.nn.Linear(h1, h2), torch.nn.ReLU(),
            torch.nn.Linear(h2, h1), torch.nn.ReLU(),
            torch.nn.Linear(h1, self.dim),
        )
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-5)
        X = torch.from_numpy(Xtr.astype(np.float32))
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = ((net(X) - X) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        return net

    def fit(self, Xtr):
        self.nets = [self._one(Xtr, s) for s in self.seeds]
        return self

    def score(self, X):
        torch = _torch()
        Xt = torch.from_numpy(X.astype(np.float32))
        with torch.no_grad():
            errs = [((net(Xt) - Xt) ** 2).sum(1).numpy() for net in self.nets]
        return np.mean(errs, axis=0)


def fit_methods(Xtr: np.ndarray, Xte: np.ndarray, quick=False):
    """Return dict name -> (score_train, score_test)."""
    from sklearn.covariance import MinCovDet
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
    from sklearn.svm import OneClassSVM

    out = {}

    # 1. Gaussian Mahalanobis distance
    mu = Xtr.mean(0)
    cov = np.cov(Xtr, rowvar=False)
    prec = np.linalg.inv(cov)
    md = lambda X: np.sqrt(np.einsum("ij,jk,ik->i", X - mu, prec, X - mu))
    out["Gaussian-MD"] = (md(Xtr), md(Xte))

    # 2. Robust Mahalanobis (minimum covariance determinant)
    mcd = MinCovDet(random_state=RANDOM_SEED, support_fraction=0.9).fit(Xtr)
    out["Robust-MD"] = (mcd.mahalanobis(Xtr), mcd.mahalanobis(Xte))

    # 3. kNN distance (k = 5, 10, 20)
    for k in (5, 10, 20):
        nn = NearestNeighbors(n_neighbors=k).fit(Xtr)
        dtr, _ = nn.kneighbors(Xtr, n_neighbors=k + 1)   # first neighbour is itself
        dte, _ = nn.kneighbors(Xte, n_neighbors=k)
        out[f"kNN(k={k})"] = (dtr[:, 1:].mean(1), dte.mean(1))

    # 4. LOF
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xtr)
    out["LOF"] = (-lof.score_samples(Xtr), -lof.score_samples(Xte))

    # 5. Isolation Forest
    iso = IsolationForest(n_estimators=500, random_state=RANDOM_SEED, n_jobs=8).fit(Xtr)
    out["IsolationForest"] = (-iso.score_samples(Xtr), -iso.score_samples(Xte))

    # 6. One-class SVM (RBF)
    oc = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Xtr)
    out["OneClassSVM"] = (-oc.decision_function(Xtr), -oc.decision_function(Xte))

    # 7. GMM negative log-likelihood (BIC over 1..4 components)
    best = None
    for k in range(1, 5):
        gm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-4, n_init=3, random_state=RANDOM_SEED).fit(Xtr)
        if best is None or gm.bic(Xtr) < best.bic(Xtr):
            best = gm
    out["GMM"] = (-best.score_samples(Xtr), -best.score_samples(Xte))
    out["_gmm_k"] = (int(best.n_components), int(best.n_components))

    # 8. PCA reconstruction error (components explaining 95% variance)
    pca = PCA(n_components=0.95, random_state=RANDOM_SEED).fit(Xtr)
    recon = lambda X: ((X - pca.inverse_transform(pca.transform(X))) ** 2).sum(1)
    out["PCA-Recon"] = (recon(Xtr), recon(Xte))
    out["_pca_k"] = (int(pca.n_components_), int(pca.n_components_))

    # 9. Auto-encoder reconstruction error (5 seeds averaged)
    if quick:
        ae = AutoEncoderScorer(epochs=20, seeds=(0,)).fit(Xtr)
    else:
        ae = AutoEncoderScorer(epochs=400, seeds=(0, 1, 2, 3, 4)).fit(Xtr)
    out["AutoEncoder"] = (ae.score(Xtr), ae.score(Xte))

    # 10. Tail-envelope score: for each feature the upper tail probability of the normal
    #     distribution is integrated over features via the Fisher/Simes combination
    #     (captures "extreme in any feature" anomalies that a quadratic form may dilute).
    q_hi = np.quantile(Xtr, 0.99, axis=0)
    q_lo = np.quantile(Xtr, 0.01, axis=0)
    iqr = np.quantile(Xtr, 0.75, axis=0) - np.quantile(Xtr, 0.25, axis=0)
    # robust z beyond the 1st/99th percentile of the training (normal) data
    def tail(X):
        z = np.maximum((X - q_hi) / iqr, (q_lo - X) / iqr)
        z = np.clip(z, 0, None)
        # combine: top-2 features (anomalies usually violate a few features strongly)
        s = np.sort(z, axis=1)
        return s[:, -1] + 0.5 * s[:, -2]
    out["TailScore"] = (tail(Xtr), tail(Xte))
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def evaluate(y_true, scores, thr):
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, precision_score, recall_score, roc_auc_score, roc_curve, matthews_corrcoef)

    y_pred = (scores > thr).astype(int)
    fpr, tpr, _ = roc_curve(y_true, scores)
    # TPR at FPR = 5 %
    tpr_at_5 = float(np.interp(0.05, fpr, tpr))
    fpr_at_95 = float(np.interp(0.95, tpr, fpr))
    # best F1 over all thresholds (threshold-free diagnostic)
    order = np.argsort(-scores)
    ys = y_true[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / ys.sum()
    f1_curve = 2 * prec * rec / (prec + rec + 1e-12)
    k = int(np.argmax(f1_curve))
    cm = confusion_matrix(y_true, y_pred)
    return {
        "AUROC": float(roc_auc_score(y_true, scores)),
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
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    ensure_dirs()
    set_seed()
    plt = setup_matplotlib()
    out = RESULTS_DIR / TASK
    out.mkdir(parents=True, exist_ok=True)
    figd = FIG_DIR / TASK
    figd.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(DATA_DIR / "thyroid" / "train-set.csv")
    te = pd.read_csv(DATA_DIR / "thyroid" / "test-set.csv")
    y = te["label"].values.astype(int)
    Xtr_raw = tr[FEATURES].values.astype(np.float64)
    Xte_raw = te[FEATURES].values.astype(np.float64)
    print(f"[task4] train {tr.shape}, test {te.shape}, positives {y.sum()} ({y.mean()*100:.2f}%)")

    # ---------------- EDA ---------------------------------------------------
    eda = {
        "train_describe": tr[FEATURES].describe().T.round(3).to_dict(orient="index"),
        "test_normal_describe": te.loc[y == 0, FEATURES].describe().T.round(3).to_dict(orient="index"),
        "test_abnormal_describe": te.loc[y == 1, FEATURES].describe().T.round(3).to_dict(orient="index"),
        "train_corr": tr[FEATURES].corr().round(3).values.tolist(),
        "n_test_pos": int(y.sum()), "n_test": int(len(y)), "n_train": int(len(tr)),
        "train_outside_3sigma": {f: int((np.abs(tr[f]) > 3).sum()) for f in FEATURES},
        "test_outside_3sigma_normal": {f: int((np.abs(te.loc[y == 0, f]) > 3).sum()) for f in FEATURES},
        "test_outside_3sigma_abnormal": {f: int((np.abs(te.loc[y == 1, f]) > 3).sum()) for f in FEATURES},
    }

    # ---------------- standardisation (fit on train only) ---------------------
    from sklearn.preprocessing import PowerTransformer, StandardScaler

    scaler = StandardScaler().fit(Xtr_raw)
    Xtr, Xte = scaler.transform(Xtr_raw), scaler.transform(Xte_raw)

    scores = fit_methods(Xtr, Xte, quick=args.quick)
    info = {"gmm_k": scores.pop("_gmm_k")[0], "pca_k": scores.pop("_pca_k")[0]}
    print("[task4] GMM components (BIC):", info["gmm_k"], " PCA components (95% var):", info["pca_k"])

    # ---------------- ensemble: percentile average ----------------------------
    names = list(scores.keys())
    pct_tr, pct_te = [], []
    for n in names:
        s_tr, s_te = scores[n]
        # empirical CDF of the training (normal) score distribution; smooth with interpolation
        grid = np.sort(s_tr)
        p_tr = np.searchsorted(grid, s_tr, side="right") / len(grid)
        p_te = np.searchsorted(grid, s_te, side="right") / len(grid)
        pct_tr.append(p_tr)
        pct_te.append(p_te)
    ens_tr = np.mean(pct_tr, axis=0)
    ens_te = np.mean(pct_te, axis=0)
    scores["Ensemble(rank-avg)"] = (ens_tr, ens_te)

    # ---------------- second fusion: robust z-score average -------------------
    # median/MAD standardisation of each member by its *training* normal scores,
    # then the average across the three best complementary detectors.
    z_members = ["Gaussian-MD", "kNN(k=20)", "IsolationForest"]
    ztr, zte = [], []
    for n in z_members:
        s_tr, s_te = scores[n]
        med = np.median(s_tr)
        mad = np.median(np.abs(s_tr - med)) * 1.4826 + 1e-9
        ztr.append((s_tr - med) / mad)
        zte.append((s_te - med) / mad)
    scores["Ensemble(z-avg)"] = (np.mean(ztr, axis=0), np.mean(zte, axis=0))

    # ---------------- thresholds & metrics ------------------------------------
    results = {}
    t0 = time.perf_counter()
    for n, (s_tr, s_te) in scores.items():
        thr = float(np.quantile(s_tr, 1 - CONTAMINATION))
        results[n] = evaluate(y, s_te, thr)
    print(f"[task4] evaluation time {time.perf_counter()-t0:.2f}s")

    # ---------------- sensitivity to the threshold prior ----------------------
    sens = {}
    for alpha in (0.02, 0.03, 0.05, 0.08, 0.10):
        sens[str(alpha)] = {n: {k: evaluate(y, scores[n][1], float(np.quantile(scores[n][0], 1 - alpha)))[k]
                                for k in ["F1", "precision", "recall", "balanced_acc"]} for n in ["Gaussian-MD", "kNN(k=10)", "IsolationForest", "AutoEncoder", "Ensemble(rank-avg)"]}

    # ---------------- ablation: power transform (Yeo-Johnson) -----------------
    pt = PowerTransformer(method="yeo-johnson").fit(Xtr_raw)
    Xtr_p, Xte_p = pt.transform(Xtr_raw), pt.transform(Xte_raw)
    sc2 = StandardScaler().fit(Xtr_p)
    Xtr_p, Xte_p = sc2.transform(Xtr_p), sc2.transform(Xte_p)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=10).fit(Xtr_p)
    dtr, _ = nn.kneighbors(Xtr_p, n_neighbors=11); dte, _ = nn.kneighbors(Xte_p, n_neighbors=10)
    s_tr_p, s_te_p = dtr[:, 1:].mean(1), dte.mean(1)
    pt_res = {"kNN(k=10)+PowerTransform": evaluate(y, s_te_p, float(np.quantile(s_tr_p, 1 - CONTAMINATION)))}

    # ---------------- kNN k-sensitivity ----------------------------------------
    ksens = {k: {"AUROC": results[f"kNN(k={k})"]["AUROC"], "AUPRC": results[f"kNN(k={k})"]["AUPRC"], "F1": results[f"kNN(k={k})"]["F1"]} for k in (5, 10, 20)}

    best_name = max(results, key=lambda n: results[n]["AUROC"])
    ci = bootstrap_auroc(y, scores[best_name][1])

    print("\n[task4] test results (threshold = 95% quantile of normal training scores)")
    for n, m in sorted(results.items(), key=lambda kv: -kv[1]["AUROC"]):
        print(f"  {n:22s} AUROC={m['AUROC']:.4f} AUPRC={m['AUPRC']:.4f} F1={m['F1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} ACC={m['accuracy']:.4f} balACC={m['balanced_acc']:.4f} TPR@FPR5={m['TPR@FPR5%']:.3f}")
    print("[task4] best:", best_name, "AUROC 95% CI", ci)
    print("[task4] power-transform ablation:", pt_res)

    save_json({"info": info, "n_test_pos": int(y.sum()), "n_test": int(len(y)), "n_train": int(len(tr)), "contamination": CONTAMINATION,
               "test_metrics": results, "threshold_sensitivity": sens, "power_transform_ablation": pt_res, "knn_k_sensitivity": ksens,
               "best_method": best_name, "best_auroc_ci95": ci, "eda": eda}, out / "metrics.json")
    # per-sample scores (used by the cross-modal extension experiment)
    np.savez_compressed(out / "scores.npz", y_test=y.astype(np.int64),
                        **{f"train__{n}": scores[n][0].astype(np.float64) for n in scores},
                        **{f"test__{n}": scores[n][1].astype(np.float64) for n in scores})

    # ======================================================================
    # Figures
    # ======================================================================
    # Fig 1: feature distributions train-normal vs test-normal vs test-abnormal
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.2))
    for i, f in enumerate(FEATURES):
        ax = axes[i // 3, i % 3]
        data = [tr[f].values, te.loc[y == 0, f].values, te.loc[y == 1, f].values]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True, flierprops=dict(marker=".", ms=2, alpha=0.5))
        for patch, c in zip(bp["boxes"], ["#9ecae1", "#c7e9c0", "#fcbba1"]):
            patch.set_facecolor(c)
        ax.set_xticks([1, 2, 3], ["Train\n(normal)", "Test\n(normal)", "Test\n(abnormal)"], fontsize=7)
        ax.set_title(f, fontsize=8.5)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("Distribution of the six (de-identified) features", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(figd / "fig_feature_boxplots.png")
    plt.close(fig)

    # Fig 2: PCA 2D scatter
    from sklearn.decomposition import PCA

    pca2 = PCA(n_components=2, random_state=RANDOM_SEED).fit(Xtr)
    Ztr, Zte = pca2.transform(Xtr), pca2.transform(Xte)
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.scatter(Ztr[:, 0], Ztr[:, 1], s=6, alpha=0.35, color="#9ecae1", label=f"Train normal (n={len(Ztr)})", lw=0)
    ax.scatter(Zte[y == 0, 0], Zte[y == 0, 1], s=6, alpha=0.35, color="#74c476", label=f"Test normal (n={(y==0).sum()})", lw=0)
    ax.scatter(Zte[y == 1, 0], Zte[y == 1, 1], s=16, alpha=0.9, color="#d62728", marker="^", label=f"Test abnormal (n={(y==1).sum()})", lw=0)
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("PCA projection of the standardised features")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(figd / "fig_pca_scatter.png")
    plt.close(fig)

    # Fig 3: ROC curves
    from sklearn.metrics import roc_curve, precision_recall_curve

    show = ["Gaussian-MD", "Robust-MD", "kNN(k=10)", "LOF", "IsolationForest", "OneClassSVM", "GMM", "AutoEncoder", "Ensemble(rank-avg)", "Ensemble(z-avg)"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    ax = axes[0]
    for n in show:
        fpr, tpr, _ = roc_curve(y, scores[n][1])
        ax.plot(fpr, tpr, lw=1.0, label=f"{n} ({results[n]['AUROC']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.6)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("(a) ROC curves on the test set")
    ax.legend(fontsize=5.8, loc="lower right")
    ax = axes[1]
    for n in show:
        pr, rc, _ = precision_recall_curve(y, scores[n][1])
        ax.plot(rc, pr, lw=1.0, label=f"{n} ({results[n]['AUPRC']:.3f})")
    ax.axhline(y.mean(), color="k", ls="--", lw=0.6)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("(b) Precision-Recall curves (baseline = prevalence)")
    ax.legend(fontsize=5.8, loc="upper right")
    fig.tight_layout()
    fig.savefig(figd / "fig_roc_pr.png")
    plt.close(fig)

    # Fig 4: score distribution (ensemble) + bar chart of AUROC / F1
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    s = scores["Ensemble(rank-avg)"][1]
    bins = np.linspace(0, 1, 51)
    ax.hist(s[y == 0], bins=bins, color="#74c476", alpha=0.75, label="Test normal", density=True)
    ax.hist(s[y == 1], bins=bins, color="#d62728", alpha=0.6, label="Test abnormal", density=True)
    ax.axvline(1 - CONTAMINATION, color="k", ls="--", lw=0.9, label="threshold (95% quantile)")
    ax.set_yscale("log")
    ax.set_xlabel("Ensemble anomaly score (mean percentile)")
    ax.set_ylabel("Density (log)")
    ax.set_title("(a) Score distribution of the ensemble")
    ax.legend(fontsize=6.5)
    ax = axes[1]
    order = sorted(results, key=lambda n: results[n]["AUROC"])
    yy = np.arange(len(order))
    ax.barh(yy - 0.2, [results[n]["AUROC"] for n in order], height=0.38, color="#4c72b0", label="AUROC")
    ax.barh(yy + 0.2, [results[n]["F1"] for n in order], height=0.38, color="#dd8452", label="F1 @5% threshold")
    ax.set_yticks(yy, order, fontsize=6.5)
    ax.set_xlim(0.3, 1.02)
    ax.axvline(0.5, color="k", ls=":", lw=0.6)
    ax.set_xlabel("Score")
    ax.set_title("(b) Method comparison")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(figd / "fig_scores_bar.png")
    plt.close(fig)

    # Fig 5: threshold sensitivity (F1 vs assumed contamination)
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    alphas = [0.02, 0.03, 0.05, 0.08, 0.10]
    for n in ["Gaussian-MD", "kNN(k=10)", "IsolationForest", "AutoEncoder", "Ensemble(rank-avg)"]:
        f1s = []
        for a in alphas:
            thr = float(np.quantile(scores[n][0], 1 - a))
            f1s.append(evaluate(y, scores[n][1], thr)["F1"])
        ax.plot([a * 100 for a in alphas], f1s, marker="o", ms=3, label=n)
    ax.set_xlabel("Assumed anomaly ratio in training scores (%)")
    ax.set_ylabel("Test F1")
    ax.set_title("Sensitivity of F1 to the threshold prior")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figd / "fig_threshold_sensitivity.png")
    plt.close(fig)

    print("[task4] done; figures ->", figd)


if __name__ == "__main__":
    main()