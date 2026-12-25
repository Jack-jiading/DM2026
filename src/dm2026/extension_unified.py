"""Extension 1: cross-modal anomaly detection (image + tabular).

The report chapter analyses the similarities / differences between the image
anomaly detection task (Task 2) and the tabular disease-detection task (Task 4)
and proposes one unified framework.  This script provides the two supporting
experiments:

E1  A shared normality encoder (Deep SVDD with modality adapters and a common
    trunk) trained jointly on the *normal* images of hazelnut/zipper and the
    normal thyroid records, compared with (i) the same architecture trained
    separately per modality and (ii) the best per-modality detectors of
    Task 2 / Task 4.

E2  A unified conformal decision layer: one nominal false-positive rate alpha
    is applied to both modalities through split-conformal p-values computed on
    held-out normal calibration data.  The table reports the realised FPR and
    the TPR at the same alpha for image and tabular detectors, showing that a
    single calibration protocol gives comparable, controllable error budgets
    across modalities.

Run:  python src/dm2026/extension_unified.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .common import (DATA_DIR, FIG_DIR, RESULTS_DIR, RANDOM_SEED, binary_anomaly_metrics, bootstrap_auroc, ensure_dirs,
                     save_json, set_seed, setup_matplotlib)
from .task2_anomaly import CATS, load_data as load_image_data
from .task4_thyroid import CONTAMINATION, FEATURES

TASK = "extension"
torch.set_num_threads(16)


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def load_all():
    img = load_image_data()
    # frozen ResNet50 (ImageNet) global embeddings, L2 normalised
    emb = {}
    for cat in CATS:
        z = np.load(RESULTS_DIR / "task2" / "features" / f"global_resnet50_{cat}.npz")
        Xtr, Xte = z["train"].astype(np.float32), z["test"].astype(np.float32)
        emb[cat] = (Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-8),
                    Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8))
    tr = pd.read_csv(DATA_DIR / "thyroid" / "train-set.csv")
    te = pd.read_csv(DATA_DIR / "thyroid" / "test-set.csv")
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(tr[FEATURES].values)
    Xtr_t = sc.transform(tr[FEATURES].values).astype(np.float32)
    Xte_t = sc.transform(te[FEATURES].values).astype(np.float32)
    y_te_t = te["label"].values.astype(int)
    return img, emb, Xtr_t, Xte_t, y_te_t


# ---------------------------------------------------------------------------
# Deep SVDD with modality adapters + shared trunk
# ---------------------------------------------------------------------------
class UniSVDD(torch.nn.Module):
    def __init__(self, d_img, d_tab, hid=128, out=32):
        super().__init__()
        self.ad_img = torch.nn.Sequential(torch.nn.Linear(d_img, hid), torch.nn.LayerNorm(hid), torch.nn.GELU())
        self.ad_tab = torch.nn.Sequential(torch.nn.Linear(d_tab, hid), torch.nn.LayerNorm(hid), torch.nn.GELU())
        self.trunk = torch.nn.Sequential(torch.nn.Linear(hid, hid), torch.nn.GELU(), torch.nn.Linear(hid, out))
        self.center = torch.nn.Parameter(torch.zeros(out))

    def enc_img(self, x):
        return self.trunk(self.ad_img(x))

    def enc_tab(self, x):
        return self.trunk(self.ad_tab(x))

    def forward(self, x, mod):
        return self.enc_img(x) if mod == "img" else self.enc_tab(x)


def train_svdd(d_img, d_tab, Ximg, Xtab, mode="shared", steps=800, batch=128, lr=1e-3, wd=1e-4, seed=RANDOM_SEED, out=32):
    """mode: shared | img_only | tab_only.  Ximg / Xtab: torch tensors of normal data."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = UniSVDD(d_img, d_tab, out=out)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        opt.zero_grad()
        loss = 0.0
        if mode in ("shared", "img_only"):
            idx = torch.randint(0, len(Ximg), (batch,), generator=g)
            z = model.enc_img(Ximg[idx])
            loss = loss + ((z - model.center) ** 2).sum(1).mean()
        if mode in ("shared", "tab_only"):
            idx = torch.randint(0, len(Xtab), (batch,), generator=g)
            z = model.enc_tab(Xtab[idx])
            loss = loss + ((z - model.center) ** 2).sum(1).mean()
        loss.backward()
        opt.step()
    model.eval()
    return model


def svdd_scores(model, X, mod):
    with torch.no_grad():
        z = model.enc_img(X) if mod == "img" else model.enc_tab(X)
        return ((z - model.center) ** 2).sum(1).numpy()


# ---------------------------------------------------------------------------
# Conformal decision layer
# ---------------------------------------------------------------------------
def conformal_pvalues(s_cal, s_query):
    """Split-conformal p-value: fraction of calibration scores >= the query score."""
    cal = np.sort(np.asarray(s_cal))
    n = len(cal)
    # number of calibration scores >= s  (searchsorted on the sorted array)
    ge = n - np.searchsorted(cal, s_query, side="left")
    return (1 + ge) / (n + 1)


def conformal_report(s_cal, s_test, y_test, alphas=(0.05, 0.10)):
    p = conformal_pvalues(s_cal, s_test)
    out = {}
    for a in alphas:
        pred = p <= a
        out[f"alpha={a}"] = {
            "target_alpha": a,
            "realised_FPR": float(pred[y_test == 0].mean()),
            "TPR": float(pred[y_test == 1].mean()),
            "F1": float(binary_anomaly_metrics(y_test, s_test, np.quantile(s_cal, 1 - a))["F1"]),
        }
    return out


def main():
    ensure_dirs()
    set_seed()
    plt = setup_matplotlib()
    out = RESULTS_DIR / TASK
    out.mkdir(parents=True, exist_ok=True)
    figd = FIG_DIR / TASK
    figd.mkdir(parents=True, exist_ok=True)

    img, emb, Xtr_t, Xte_t, y_te_t = load_all()
    print(f"[ext] image: hazelnut train {emb['hazelnut'][0].shape}, zipper train {emb['zipper'][0].shape}; tabular train {Xtr_t.shape}, test {Xte_t.shape}")

    # ---------------- splits: fit / calibration for normal data ----------------
    rng = np.random.RandomState(RANDOM_SEED)
    img_fit, img_cal = [], []
    for cat in CATS:
        Xg = emb[cat][0][img[cat]["train_y"] == 0]          # 200 normal embeddings
        perm = rng.permutation(len(Xg))
        img_fit.append(Xg[perm[:160]]); img_cal.append(Xg[perm[160:]])
    img_fit, img_cal = np.concatenate(img_fit), np.concatenate(img_cal)
    perm = rng.permutation(len(Xtr_t))
    tab_fit, tab_cal = Xtr_t[perm[:1471]], Xtr_t[perm[1471:]]
    print(f"[ext] fit/cal splits: image {img_fit.shape}/{img_cal.shape}, tabular {tab_fit.shape}/{tab_cal.shape}")
    split_sizes = {"image_fit": int(len(img_fit)), "image_cal": int(len(img_cal)), "tabular_fit": int(len(tab_fit)), "tabular_cal": int(len(tab_cal))}

    t_img_fit, t_img_cal = torch.from_numpy(img_fit), torch.from_numpy(img_cal)
    t_tab_fit, t_tab_cal = torch.from_numpy(tab_fit), torch.from_numpy(tab_cal)

    # =========================================================================
    # E1: shared trunk vs separate encoders
    # =========================================================================
    seeds = [0, 1, 2]
    e1 = {"Shared-SVDD": {}, "Separate-SVDD": {}}
    per_seed = {"Shared-SVDD": [], "Separate-SVDD": []}
    for seed in seeds:
        shared = train_svdd(emb["hazelnut"][0].shape[1], 6, t_img_fit, t_tab_fit, mode="shared", seed=seed)
        separate_img = train_svdd(emb["hazelnut"][0].shape[1], 6, t_img_fit, t_tab_fit, mode="img_only", seed=seed)
        separate_tab = train_svdd(emb["hazelnut"][0].shape[1], 6, t_img_fit, t_tab_fit, mode="tab_only", seed=seed)
        row = {}
        for mname, (mi, mt) in {"Shared-SVDD": (shared, shared), "Separate-SVDD": (separate_img, separate_tab)}.items():
            r = {}
            for cat in CATS:
                Xte = torch.from_numpy(emb[cat][1])
                s = svdd_scores(mi, Xte, "img")
                m = binary_anomaly_metrics(img[cat]["test_y"], s, float(np.quantile(svdd_scores(mi, t_img_cal, "img"), 0.95)))
                r[cat] = {"AUROC": m["AUROC"], "AUPRC": m["AUPRC"], "F1": m["F1"]}
                if seed == 0:
                    per_seed_cat = None
            s_t = svdd_scores(mt, torch.from_numpy(Xte_t), "tab")
            mt_ = binary_anomaly_metrics(y_te_t, s_t, float(np.quantile(svdd_scores(mt, t_tab_cal, "tab"), 0.95)))
            r["thyroid"] = {"AUROC": mt_["AUROC"], "AUPRC": mt_["AUPRC"], "F1": mt_["F1"]}
            per_seed[mname].append(r)
        print(f"[ext] E1 seed {seed}: " + " | ".join(
            f"{mn}: img={np.mean([r[c]['AUROC'] for c in CATS]):.3f} tab={r['thyroid']['AUROC']:.3f}" for mn, r in per_seed.items() for r in [r[-1]]))

    for mname in per_seed:
        for key in ["hazelnut", "zipper", "thyroid", "image_macro"]:
            if key == "image_macro":
                vals = {m: [np.mean([r[c][m] for c in CATS]) for r in per_seed[mname]] for m in ["AUROC", "AUPRC", "F1"]}
            else:
                vals = {m: [r[key][m] for r in per_seed[mname]] for m in ["AUROC", "AUPRC", "F1"]}
            e1[mname][key] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in vals.items()}
    print("[ext] E1 summary:", e1)

    # =========================================================================
    # E2: unified conformal decision layer across modalities
    # =========================================================================
    # ---- tabular detectors with proper out-of-fold normal calibration --------
    from sklearn.covariance import LedoitWolf
    from sklearn.ensemble import IsolationForest
    from sklearn.model_selection import KFold
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    tr = pd.read_csv(DATA_DIR / "thyroid" / "train-set.csv")
    sc = StandardScaler().fit(tr[FEATURES].values)
    Xtr_raw = sc.transform(tr[FEATURES].values)

    def tab_md_fit(X):
        cov = LedoitWolf().fit(X)
        return lambda Q: cov.mahalanobis(Q)

    def tab_knn_fit(X, k=20):
        nn = NearestNeighbors(n_neighbors=k).fit(X)
        return lambda Q: nn.kneighbors(Q)[0].mean(1)

    def tab_if_fit(X):
        iso = IsolationForest(n_estimators=500, random_state=RANDOM_SEED, n_jobs=8).fit(X)
        return lambda Q: -iso.score_samples(Q)

    tab_defs = {"Gaussian-MD(LedoitWolf)": tab_md_fit, "kNN(k=20)": tab_knn_fit, "IsolationForest": tab_if_fit}
    tab_cal, tab_test = {}, {}
    kf = KFold(5, shuffle=True, random_state=RANDOM_SEED)
    for name, fitfn in tab_defs.items():
        s_cal = np.zeros(len(Xtr_raw))
        for tr_idx, cal_idx in kf.split(Xtr_raw):
            s_cal[cal_idx] = fitfn(Xtr_raw[tr_idx])(Xtr_raw[cal_idx])
        tab_cal[name] = s_cal
        tab_test[name] = fitfn(Xtr_raw)(Xte_t)
    # SVDD tabular scores (seed 0 shared model not kept in per_seed loop) -> retrain once for calibration table
    shared0 = train_svdd(emb["hazelnut"][0].shape[1], 6, t_img_fit, t_tab_fit, mode="shared", seed=0)
    tab_cal["Shared-SVDD"] = svdd_scores(shared0, t_tab_cal, "tab")
    tab_test["Shared-SVDD"] = svdd_scores(shared0, torch.from_numpy(Xte_t), "tab")

    # ---- image detectors: OOF normal scores as calibration set ----------------
    z = np.load(RESULTS_DIR / "task2" / "scores.npz")
    img_methods = ["kNN[resnet50]", "PaDiM", "LinProbe[resnet50]", "FT-ResNet18", "Hybrid(fused)"]
    img_cal, img_test = {}, {}
    for name in img_methods:
        img_cal[name], img_test[name] = {}, {}
        for cat in CATS:
            oof = z[f"{name}__{cat}__oof"]
            img_cal[name][cat] = oof[img[cat]["train_y"] == 0]
            img_test[name][cat] = z[f"{name}__{cat}__test"]
    img_cal["Shared-SVDD"], img_test["Shared-SVDD"] = {}, {}
    # calibration scores for the shared SVDD: the held-out calibration embeddings
    s_cal_img_shared = svdd_scores(shared0, t_img_cal, "img")
    # split back per category (cal set was built cat by cat: first 40 hazelnut, next 40 zipper)
    img_cal["Shared-SVDD"]["hazelnut"] = s_cal_img_shared[:40]
    img_cal["Shared-SVDD"]["zipper"] = s_cal_img_shared[40:]
    for cat in CATS:
        img_test["Shared-SVDD"][cat] = svdd_scores(shared0, torch.from_numpy(emb[cat][1]), "img")

    e2 = {"tabular": {}, "image": {}}
    print("\n[ext] E2 conformal decision layer")
    for name in tab_cal:
        e2["tabular"][name] = conformal_report(tab_cal[name], tab_test[name], y_te_t)
        r = e2["tabular"][name]
        print(f"  [tabular] {name:24s} AUROC={binary_anomaly_metrics(y_te_t, tab_test[name], 0)[ 'AUROC']:.4f}  a=0.05: FPR={r['alpha=0.05']['realised_FPR']:.3f} TPR={r['alpha=0.05']['TPR']:.3f} | a=0.10: FPR={r['alpha=0.1']['realised_FPR']:.3f} TPR={r['alpha=0.1']['TPR']:.3f}")
    for name in img_test:
        e2["image"][name] = {}
        for cat in CATS:
            e2["image"][name][cat] = conformal_report(img_cal[name][cat], img_test[name][cat], img[cat]["test_y"])
        r = e2["image"][name]
        print(f"  [image]   {name:24s} a=0.05: " + ", ".join(f"{c}: FPR={r[c]['alpha=0.05']['realised_FPR']:.3f} TPR={r[c]['alpha=0.05']['TPR']:.3f}" for c in CATS) +
              " | a=0.10: " + ", ".join(f"{c}: FPR={r[c]['alpha=0.1']['realised_FPR']:.3f} TPR={r[c]['alpha=0.1']['TPR']:.3f}" for c in CATS))

    # also: AUROC of SVDD shared model & baselines for E1 comparison table
    e1_baselines = {}
    m2 = __import__("json").load(open(RESULTS_DIR / "task2" / "metrics.json", encoding="utf-8"))
    m4 = __import__("json").load(open(RESULTS_DIR / "task4" / "metrics.json", encoding="utf-8"))
    for k in ["kNN[resnet50]", "PaDiM", "FT-ResNet18", "Hybrid(fused)"]:
        e1_baselines[f"image:{k}"] = {"hazelnut": m2["test_metrics"][k]["hazelnut"]["AUROC"], "zipper": m2["test_metrics"][k]["zipper"]["AUROC"]}
    for k in ["Gaussian-MD", "kNN(k=20)", "IsolationForest", "Ensemble(z-avg)"]:
        e1_baselines[f"tabular:{k}"] = {"thyroid": m4["test_metrics"][k]["AUROC"]}

    save_json({"e1_shared_vs_separate": e1, "e1_baselines": e1_baselines, "e2_conformal": e2,
               "splits": split_sizes},
              out / "metrics.json")

    # ======================================================================
    # Figures
    # ======================================================================
    # Fig 1: E1 bar chart
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8))
    labels = ["Shared-SVDD", "Separate-SVDD"]
    ax = axes[0]
    width = 0.35
    for i, key in enumerate(["hazelnut", "zipper"]):
        vals = [e1[l][key]["AUROC"]["mean"] for l in labels]
        errs = [e1[l][key]["AUROC"]["std"] for l in labels]
        ax.bar(np.arange(2) + (i - 0.5) * width, vals, width, yerr=errs, capsize=3, label=f"image: {key}")
    ax.set_xticks(range(2), labels)
    ax.set_ylim(0.7, 1.02)
    ax.set_ylabel("Test AUROC")
    ax.set_title("(a) Shared trunk vs. separate encoders: image")
    ax.legend(fontsize=7)
    ax = axes[1]
    vals = [e1[l]["thyroid"]["AUROC"]["mean"] for l in labels]
    errs = [e1[l]["thyroid"]["AUROC"]["std"] for l in labels]
    ax.bar(range(2), vals, 0.5, yerr=errs, capsize=3, color="#55a868")
    ax.set_xticks(range(2), labels)
    ax.set_ylim(0.7, 1.02)
    ax.set_title("(b) Shared trunk vs. separate encoders: thyroid")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figd / "fig_e1_shared_vs_separate.png")
    plt.close(fig)

    # Fig 2: E2 conformal - realised FPR and TPR at alpha = 0.05 and 0.10 (both modalities in one chart)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    rows = []
    for name in ["Gaussian-MD(LedoitWolf)", "kNN(k=20)", "IsolationForest", "Shared-SVDD"]:
        r = e2["tabular"][name]
        rows.append((f"tab:{name}", r["alpha=0.05"]["realised_FPR"], r["alpha=0.05"]["TPR"]))
    for name in ["kNN[resnet50]", "PaDiM", "LinProbe[resnet50]", "FT-ResNet18", "Hybrid(fused)", "Shared-SVDD"]:
        r = e2["image"][name]
        fpr = np.mean([r[c]["alpha=0.05"]["realised_FPR"] for c in CATS]); tpr = np.mean([r[c]["alpha=0.05"]["TPR"] for c in CATS])
        rows.append((f"img:{name}", fpr, tpr))
    yy = np.arange(len(rows))
    axes[0].barh(yy - 0.2, [r[1] for r in rows], height=0.4, color="#c44e52", label="realised FPR (target 0.05)")
    axes[0].axvline(0.05, color="k", ls="--", lw=0.8)
    axes[0].set_yticks(yy, [r[0] for r in rows], fontsize=6.8)
    axes[0].set_title("(a) FPR at nominal alpha = 0.05")
    axes[0].set_xlabel("False positive rate on test normal data")
    axes[1].barh(yy, [r[2] for r in rows], height=0.5, color="#4c72b0", label="TPR at alpha = 0.05")
    axes[1].set_yticks(yy, ["" for _ in rows])
    axes[1].set_title("(b) TPR at the same alpha = 0.05")
    axes[1].set_xlabel("True positive rate on test anomalies")
    for i, r in enumerate(rows):
        axes[1].text(r[2] + 0.01, i, f"{r[2]:.2f}", va="center", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(figd / "fig_e2_conformal.png")
    plt.close(fig)

    print("[ext] done; figures ->", figd)


if __name__ == "__main__":
    main()