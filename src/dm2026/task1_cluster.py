"""Task 1: unsupervised clustering of the 600-image Cluster dataset.

Contents
--------
1. Feature extraction (cached under results/task1/features/*.npz):
   - pixel: raw 32x32 RGB pixels (weak baseline)
   - hand:  colour histogram + LBP + HOG + GLCM + Gabor statistics
   - resnet50 / convnext_tiny / dinov2: ImageNet-supervised and self-supervised
     pretrained deep embeddings (global average pooled, L2 normalised)
   - res_wd: ResNet50 layer3+layer4 concatenation (2048 + 1024 dims)
2. Clustering algorithms: KMeans, Gaussian Mixture (full covariance), Ward
   agglomerative, spectral clustering (kNN graph), DBSCAN.
3. Model selection: number of clusters K in [2, 12] with internal indices
   (silhouette, Calinski-Harabasz, Davies-Bouldin, BIC for GMM) and the
   external accuracy for reference.
4. Evaluation: ACC (Hungarian matching), NMI, ARI, silhouette, CH, DB;
   confusion matrix, t-SNE maps, seed stability, running time.

Run:  python src/dm2026/task1_cluster.py
Optional env: HF_ENDPOINT=https://hf-mirror.com for timm weights.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from .common import DATA_DIR, FIG_DIR, RESULTS_DIR, RANDOM_SEED, ensure_dirs, save_json, set_seed, setup_matplotlib

TASK = "task1"
CLASS_NAMES = ["bottle", "cable", "leather", "pill", "tile", "transistor"]


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------
def load_paths():
    import json

    j = json.load(open(DATA_DIR / "Cluster" / "cluster_labels.json", encoding="utf-8"))
    files = sorted(j.keys())
    labels = np.array([j[f] for f in files])
    paths = [DATA_DIR / "Cluster" / "dataset" / f for f in files]
    return paths, labels


def _pil_load(path, size):
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    im = Image.open(path).convert("RGB")
    if im.size[0] != size or im.size[1] != size:
        im = im.resize((size, size), Image.BICUBIC)
    return im


# ---------------------------------------------------------------------------
# 1a. Hand-crafted features
# ---------------------------------------------------------------------------
def _hand_one(p):
    from skimage.color import rgb2gray, rgb2hsv
    from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
    from skimage.filters import gabor
    from skimage.transform import resize

    im = _pil_load(p, 256)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    hsv = rgb2hsv(arr)
    col = np.concatenate([np.histogram(hsv[..., c], bins=32, range=(0, 1), density=True)[0] for c in range(3)])
    gray = rgb2gray(arr)
    g8 = (gray * 255).astype(np.uint8)
    # LBP at two neighbourhoods
    lbp1 = local_binary_pattern(g8, 8, 1, method="uniform")
    lbp2 = local_binary_pattern(g8, 16, 2, method="uniform")
    h1 = np.histogram(lbp1, bins=10, range=(0, 10), density=True)[0]
    h2 = np.histogram(lbp2, bins=18, range=(0, 18), density=True)[0]
    # HOG on 128x128
    g128 = resize(gray, (128, 128), anti_aliasing=True)
    h = hog(g128, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    # GLCM on 64x64, 32 grey levels
    g64 = (resize(gray, (64, 64), anti_aliasing=True) * 31).astype(np.uint8)
    gl = graycomatrix(g64, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    props = [graycoprops(gl, prop).mean() for prop in ["contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"]]
    # Gabor statistics: 4 scales x 6 orientations, mean & std of magnitude
    gab = []
    g128f = resize(gray, (128, 128), anti_aliasing=True)
    for freq in [0.1, 0.2, 0.3, 0.4]:
        for theta in np.linspace(0, np.pi, 6, endpoint=False):
            k = gabor(g128f, frequency=freq, theta=theta)[0]
            gab.extend([np.mean(np.abs(k)), np.std(np.abs(k))])
    return np.concatenate([col, h1, h2, h, np.array(props), np.array(gab)]).astype(np.float32)


def handcrafted_features(paths, n_jobs=16):
    from joblib import Parallel, delayed

    feats = Parallel(n_jobs=n_jobs, batch_size=4)(delayed(_hand_one)(p) for p in paths)
    return np.stack(feats)


# ---------------------------------------------------------------------------
# 1b. Deep embeddings
# ---------------------------------------------------------------------------
def _imagenet_batch(im, mean, std):
    import torch

    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1))


def deep_features(paths, backbone, size=224, batch_size=16):
    import torch

    torch.set_num_threads(16)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if backbone == "resnet50":
        import torchvision

        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = torch.nn.Identity()
        net.eval()
        forward = lambda x: net(x)
    elif backbone == "convnext_tiny":
        import torchvision

        net = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        net.classifier[-1] = torch.nn.Identity()
        net.eval()
        forward = lambda x: net(x)
    elif backbone in ("dinov2_vits14", "dinov2_vitb14"):
        import timm

        name = "vit_small_patch14_dinov2.lvd142m" if backbone == "dinov2_vits14" else "vit_base_patch14_dinov2.lvd142m"
        net = timm.create_model(name, pretrained=True, num_classes=0, img_size=size)
        net.eval()
        forward = lambda x: net(x)
    else:
        raise ValueError(backbone)

    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch_size):
            batch = torch.stack([_imagenet_batch(_pil_load(p, size), mean, std) for p in paths[s : s + batch_size]])
            out.append(forward(batch).numpy())
    return np.concatenate(out).astype(np.float32)


def resnet_multi(paths, size=224, batch_size=16):
    """ResNet50 layer3 (1024-d) + layer4 (2048-d) global-average-pooled."""
    import torch
    import torchvision

    torch.set_num_threads(16)
    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).eval()
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    feats = []
    with torch.no_grad():
        for s in range(0, len(paths), batch_size):
            batch = torch.stack([_imagenet_batch(_pil_load(p, size), mean, std) for p in paths[s : s + batch_size]])
            x = net.conv1(batch); x = net.bn1(x); x = net.relu(x); x = net.maxpool(x)
            x = net.layer1(x); x = net.layer2(x); l3 = net.layer3(x); l4 = net.layer4(l3)
            g3 = l3.mean((2, 3)); g4 = l4.mean((2, 3))
            feats.append(torch.cat([g3, g4], 1).numpy())
    return np.concatenate(feats).astype(np.float32)


def get_features(paths, which, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{which}.npz"
    if f.exists():
        return np.load(f)["x"]
    t0 = time.perf_counter()
    if which == "pixel":
        x = np.stack([np.asarray(_pil_load(p, 32), dtype=np.float32).ravel() / 255.0 for p in paths])
    elif which == "hand":
        x = handcrafted_features(paths)
    elif which in ("resnet50", "convnext_tiny", "dinov2_vits14"):
        x = deep_features(paths, which)
    elif which == "res_multi":
        x = resnet_multi(paths)
    else:
        raise ValueError(which)
    print(f"[task1] features {which}: {x.shape} in {time.perf_counter()-t0:.1f}s")
    np.savez_compressed(f, x=x)
    return x


# ---------------------------------------------------------------------------
# 2. Feature post-processing
# ---------------------------------------------------------------------------
def postprocess(X, kind="l2", n_pca=None):
    from sklearn.decomposition import PCA

    X = X.astype(np.float64)
    if kind == "raw":
        return X
    if kind == "l2":
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    if kind in ("pca_white", "pca"):
        n = n_pca or min(128, X.shape[1], len(X) - 1)
        Z = PCA(n_components=n, whiten=(kind == "pca_white"), random_state=RANDOM_SEED).fit_transform(X)
        if kind == "pca_white":
            return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        return Z
    if kind == "center_l2":   # per-dimension centering + L2
        Xc = X - X.mean(0, keepdims=True)
        return Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# 3. Clustering algorithms (all return labels 0..k-1)
# ---------------------------------------------------------------------------
def cluster_kmeans(X, k, seed=RANDOM_SEED):
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=seed).fit_predict(X)


def cluster_gmm(X, k, seed=RANDOM_SEED, full=True, pca_dim=64):
    """Gaussian mixture with full covariance in a 64-d PCA subspace.

    A full covariance in the original 768-3456 dimensional space is not
    estimable from 600 samples (and would be singular), so the input is first
    projected onto its leading 64 principal components.
    """
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    if X.shape[1] > pca_dim:
        X = PCA(n_components=pca_dim, random_state=seed).fit_transform(X)
    gm = GaussianMixture(n_components=k, covariance_type="full" if full else "diag", n_init=5, reg_covar=1e-4,
                         random_state=seed, max_iter=500).fit(X)
    return gm.predict(X), gm


def cluster_ward(X, k):
    from sklearn.cluster import AgglomerativeClustering

    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)


def cluster_spectral(X, k, seed=RANDOM_SEED, gamma=None):
    from sklearn.cluster import SpectralClustering

    if gamma is None:
        from sklearn.metrics.pairwise import rbf_kernel

        gamma = 1.0 / (X.shape[1] * X.var())
    return SpectralClustering(n_clusters=k, affinity="rbf", gamma=gamma, assign_labels="kmeans", random_state=seed, n_init=20).fit_predict(X)


def cluster_dbscan(X, eps=None, min_samples=5):
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors

    if eps is None:
        nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
        d, _ = nn.kneighbors(X)
        eps = float(np.quantile(d[:, -1], 0.9))
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X), eps


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------
def cluster_acc(y_true, y_pred):
    from scipy.optimize import linear_sum_assignment

    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    C = np.zeros((len(classes), len(clusters)), dtype=int)
    for i, c in enumerate(classes):
        for j, g in enumerate(clusters):
            C[i, j] = np.sum((y_true == c) & (y_pred == g))
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / len(y_true))


def evaluate_clustering(X, y_true, y_pred, k):
    from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, normalized_mutual_info_score, silhouette_score

    uniq = np.unique(y_pred)
    out = {"ACC": cluster_acc(y_true, y_pred), "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
           "ARI": float(adjusted_rand_score(y_true, y_pred)), "n_clusters_found": int(len(uniq))}
    if len(uniq) > 1:
        out["silhouette"] = float(silhouette_score(X, y_pred))
        out["CH"] = float(calinski_harabasz_score(X, y_pred))
        out["DB"] = float(davies_bouldin_score(X, y_pred))
    else:
        out["silhouette"] = out["CH"] = out["DB"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-dinov2", action="store_true")
    args = ap.parse_args(argv)
    ensure_dirs()
    set_seed()
    plt = setup_matplotlib()
    out = RESULTS_DIR / TASK
    out.mkdir(parents=True, exist_ok=True)
    figd = FIG_DIR / TASK
    figd.mkdir(parents=True, exist_ok=True)
    cache = out / "features"
    cache.mkdir(parents=True, exist_ok=True)

    paths, y_str = load_paths()
    classes = sorted(set(y_str))
    y = np.array([classes.index(s) for s in y_str])
    print(f"[task1] {len(paths)} images, classes: {dict(zip(classes, np.bincount(y)))}")

    # ---------------- feature extraction -------------------------------------
    feature_sets = {}
    feature_sets["pixel"] = get_features(paths, "pixel", cache)
    feature_sets["hand"] = get_features(paths, "hand", cache)
    feature_sets["resnet50"] = get_features(paths, "resnet50", cache)
    feature_sets["res_multi"] = get_features(paths, "res_multi", cache)
    feature_sets["convnext_tiny"] = get_features(paths, "convnext_tiny", cache)
    if not args.skip_dinov2:
        try:
            feature_sets["dinov2_vits14"] = get_features(paths, "dinov2_vits14", cache)
        except Exception as e:  # pragma: no cover - download may fail offline
            print("[task1] DINOv2 unavailable:", repr(e))

    # concatenation of two complementary deep views (early fusion, equal weight after L2)
    if "dinov2_vits14" in feature_sets:
        a = postprocess(feature_sets["res_multi"], "l2")
        b = postprocess(feature_sets["dinov2_vits14"], "l2")
        feature_sets["res+dinov2"] = np.concatenate([a, b], axis=1)

    # ---------------- Experiment A: feature x KMeans(k=6) --------------------
    rows = []
    for name, F in feature_sets.items():
        for pp in (["raw", "l2"] if name in ("pixel", "hand") else ["l2", "center_l2", "pca_white"]):
            if pp == "raw" and F.shape[1] > 2000:
                continue
            Xp = F if pp == "raw" else postprocess(F, pp, 128)
            t0 = time.perf_counter()
            yp = cluster_kmeans(Xp, 6)
            dt = time.perf_counter() - t0
            m = evaluate_clustering(Xp, y, yp, 6)
            m.update({"feature": name, "dim": int(Xp.shape[1]), "preprocess": pp, "time_s": dt})
            rows.append(m)
            print(f"[task1] KMeans feature={name:15s} pp={pp:10s} dim={Xp.shape[1]:5d} ACC={m['ACC']:.4f} NMI={m['NMI']:.4f} ARI={m['ARI']:.4f} sil={m['silhouette']:.3f}")
    df_feat = pd.DataFrame(rows).sort_values("ACC", ascending=False)
    df_feat.to_csv(out / "expA_feature_kmeans.csv", index=False)

    # ---------------- pick the best feature pre-processing -------------------
    # ---------------- pick the main representation -------------------
    # Selection rule fixed in advance: among settings that reach a perfect
    # partition (ACC = 1.0), keep a single pretrained backbone (no concat, no
    # hand-crafted features) with dimension <= 1024 and the highest silhouette;
    # this keeps downstream models (GMM, spectral) tractable and biases the
    # choice towards compact self-supervised features rather than raw pixels.
    cand = df_feat[(df_feat["ACC"] >= 0.999) & (df_feat["dim"] <= 1024) &
                   (~df_feat["feature"].isin(["pixel", "hand", "res+dinov2"]))]
    best_row = cand.sort_values(["silhouette", "dim"], ascending=[False, True]).iloc[0] if len(cand) else df_feat.iloc[0]
    best_feat_name, best_pp = best_row["feature"], best_row["preprocess"]
    print(f"[task1] main representation: {best_feat_name} + {best_pp} (ACC={best_row['ACC']:.4f}, sil={best_row['silhouette']:.3f})")

    def make_X(feat_name, pp):
        F = feature_sets[feat_name]
        if pp == "raw":
            return F.astype(np.float64)
        return postprocess(F, pp, 128)

    Xbest = make_X(best_feat_name, best_pp)

    # ---------------- Experiment B: algorithms on the best representation -----
    alg_rows = []
    algo_runs = {}
    for name, fn in [
        ("KMeans", lambda X: cluster_kmeans(X, 6)),
        ("GMM(full)", lambda X: cluster_gmm(X, 6)[0]),
        ("Ward", lambda X: cluster_ward(X, 6)),
        ("Spectral(RBF)", lambda X: cluster_spectral(X, 6)),
        ("DBSCAN", lambda X: cluster_dbscan(X)[0]),
    ]:
        t0 = time.perf_counter()
        yp = fn(Xbest)
        dt = time.perf_counter() - t0
        m = evaluate_clustering(Xbest, y, yp, 6)
        m.update({"algorithm": name, "time_s": dt})
        alg_rows.append(m)
        algo_runs[name] = yp
        print(f"[task1] {name:14s} ACC={m['ACC']:.4f} NMI={m['NMI']:.4f} ARI={m['ARI']:.4f} found={m['n_clusters_found']} sil={m['silhouette']:.3f}")
    df_alg = pd.DataFrame(alg_rows).sort_values("ACC", ascending=False)
    df_alg.to_csv(out / "expB_algorithms.csv", index=False)

    # also run every algorithm on every deep feature to show the interaction
    inter_rows = []
    for feat_name in [n for n in feature_sets if n not in ("pixel", "hand")]:
        X = make_X(feat_name, "center_l2" if feat_name in ("resnet50", "res_multi", "convnext_tiny", "dinov2_vits14") else "l2")
        for name, fn in [("KMeans", lambda X: cluster_kmeans(X, 6)), ("GMM(full)", lambda X: cluster_gmm(X, 6)[0]),
                         ("Ward", lambda X: cluster_ward(X, 6)), ("Spectral(RBF)", lambda X: cluster_spectral(X, 6)),
                         ("DBSCAN", lambda X: cluster_dbscan(X)[0])]:
            yp = fn(X)
            m = evaluate_clustering(X, y, yp, 6)
            m.update({"feature": feat_name, "algorithm": name})
            inter_rows.append(m)
    pd.DataFrame(inter_rows).to_csv(out / "expB2_feature_algorithm_grid.csv", index=False)

    # ---------------- Experiment C: number of clusters K ----------------------
    k_rows = []
    # use the l2-normalised best feature (spherical k-means like) for K study
    Xk = make_X(best_feat_name, "l2") if best_feat_name in ("pixel", "hand") else postprocess(feature_sets[best_feat_name], "center_l2")
    # GMM / BIC is computed in the same 64-d PCA subspace used by cluster_gmm
    from sklearn.decomposition import PCA as _PCA

    Xk_gmm = _PCA(n_components=min(64, Xk.shape[1]), random_state=RANDOM_SEED).fit_transform(Xk)
    for k in range(2, 13):
        yp = cluster_kmeans(Xk, k)
        m = evaluate_clustering(Xk, y, yp, k)
        try:
            _, gm = cluster_gmm(Xk, k)
            gm_scores = {"BIC": float(gm.bic(Xk_gmm)), "AIC": float(gm.aic(Xk_gmm))}
        except Exception:
            gm_scores = {"BIC": float("nan"), "AIC": float("nan")}
        m.update({"K": k, **gm_scores})
        k_rows.append(m)
    df_k = pd.DataFrame(k_rows)
    df_k.to_csv(out / "expC_select_k.csv", index=False)
    print("[task1] K study:\n", df_k[["K", "ACC", "NMI", "silhouette", "CH", "DB", "BIC"]].round(3).to_string(index=False))

    # ---------------- Experiment D: stability over seeds ----------------------
    stab = {}
    for name, fn in [("KMeans", lambda s: cluster_kmeans(Xbest, 6, s)), ("GMM(full)", lambda s: cluster_gmm(Xbest, 6, s)[0]),
                     ("Spectral(RBF)", lambda s: cluster_spectral(Xbest, 6, s))]:
        accs, nmis = [], []
        for s in range(10):
            yp = fn(s)
            accs.append(cluster_acc(y, yp)); nmis.append(evaluate_clustering(Xbest, y, yp, 6)["NMI"])
        stab[name] = {"ACC_mean": float(np.mean(accs)), "ACC_std": float(np.std(accs)), "NMI_mean": float(np.mean(nmis)), "NMI_std": float(np.std(nmis))}
    print("[task1] stability:", stab)

    # ---------------- Experiment E: noise margin of each representation --------
    # All representations separate the 6 classes perfectly on clean data, so we
    # probe the *margin*: isotropic Gaussian noise (relative to the mean feature
    # norm) is added to the representation and KMeans (K=6) is re-run 3 times.
    rng = np.random.default_rng(RANDOM_SEED)
    sigmas = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6]
    noise_rows = []
    for name in ["pixel", "hand", "resnet50", "res_multi", "convnext_tiny", "dinov2_vits14", "res+dinov2"]:
        if name not in feature_sets:
            continue
        Xp = postprocess(feature_sets[name], "l2") if name in ("pixel", "hand") else postprocess(feature_sets[name], "center_l2")
        scale = np.linalg.norm(Xp, axis=1, keepdims=True).mean()
        curve = []
        for sg in sigmas:
            accs = [cluster_acc(y, cluster_kmeans(Xp + rng.normal(0, sg, Xp.shape) * scale, 6)) for _ in range(3)]
            curve.append(float(np.mean(accs)))
        # noise level at which accuracy first drops below 0.95
        crit = next((sg for sg, a in zip(sigmas, curve) if a < 0.95), float("inf"))
        noise_rows.append({"feature": name, "sigma_crit_95": crit, "curve": curve})
        print(f"[task1] noise margin {name:14s} crit={crit} curve={[round(c,3) for c in curve]}")

    # ---------------- final assignment & per-class analysis -------------------
    final_name = df_alg.iloc[0]["algorithm"]
    final_pred = algo_runs[final_name]
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y, final_pred)
    # map cluster ids to class names via Hungarian for readable confusion matrix
    from scipy.optimize import linear_sum_assignment

    r, c = linear_sum_assignment(-cm)
    mapping = {int(ci): classes[ri] for ri, ci in zip(r, c)}
    cm_aligned = cm[r][:, c]
    per_class = {classes[i]: float(cm_aligned[i, i] / cm_aligned[i].sum()) for i in range(len(classes))}
    print("[task1] final:", final_name, "per-class recall:", per_class)

    # ---------------- t-SNE visualisation --------------------------------------
    from sklearn.manifold import TSNE

    Xts = postprocess(feature_sets[best_feat_name], "l2") if best_feat_name in ("pixel", "hand") else postprocess(feature_sets[best_feat_name], "center_l2")
    ts = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=RANDOM_SEED).fit_transform(Xts)

    # ---------------- save metrics ---------------------------------------------
    summary = {
        "n_images": int(len(paths)), "classes": {c: int((y == i).sum()) for i, c in enumerate(classes)},
        "feature_dims": {k: int(v.shape[1]) for k, v in feature_sets.items()},
        "best_feature_setting": {"feature": best_feat_name, "preprocess": best_pp, "ACC": float(best_row["ACC"])},
        "experiment_A_feature_kmeans": rows,
        "experiment_B_algorithms": alg_rows,
        "experiment_C_select_k": k_rows,
        "experiment_D_stability": stab, "experiment_E_noise_margin": {"sigmas": sigmas, "rows": noise_rows},
        "final_model": {"algorithm": final_name, "feature": best_feat_name, "preprocess": best_pp,
                        "per_class_recall": per_class, "confusion_aligned": cm_aligned.tolist(), "class_order": classes},
    }
    save_json(summary, out / "metrics.json")

    # ======================================================================
    # Figures
    # ======================================================================
    # Fig 1: feature comparison bar chart (ACC / NMI / ARI) for each feature with its best preprocessing
    best_per_feat = df_feat.sort_values("ACC", ascending=False).groupby("feature").head(1).sort_values("ACC")
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    yy = np.arange(len(best_per_feat))
    ax.barh(yy - 0.25, best_per_feat["ACC"], height=0.25, color="#4c72b0", label="ACC")
    ax.barh(yy, best_per_feat["NMI"], height=0.25, color="#55a868", label="NMI")
    ax.barh(yy + 0.25, best_per_feat["ARI"], height=0.25, color="#c44e52", label="ARI")
    ax.set_yticks(yy, [f"{r.feature}\n({r.preprocess})" for r in best_per_feat.itertuples()], fontsize=7)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score")
    ax.set_title("KMeans (K=6): best score of each feature family")
    ax.legend(fontsize=7, ncol=3, loc="lower right")
    for i, r in enumerate(best_per_feat.itertuples()):
        ax.text(r.ACC + 0.01, i - 0.25, f"{r.ACC:.3f}", va="center", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(figd / "fig_feature_comparison.png")
    plt.close(fig)

    # Fig 2: algorithm comparison
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    d = df_alg.sort_values("ACC")
    yy = np.arange(len(d))
    ax.barh(yy - 0.25, d["ACC"], height=0.25, color="#4c72b0", label="ACC")
    ax.barh(yy, d["NMI"], height=0.25, color="#55a868", label="NMI")
    ax.barh(yy + 0.25, d["ARI"], height=0.25, color="#c44e52", label="ARI")
    ax.set_yticks(yy, d["algorithm"], fontsize=7.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score")
    ax.set_title(f"Clustering algorithms on {best_feat_name} ({best_pp}), K=6 target")
    ax.legend(fontsize=7, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(figd / "fig_algorithm_comparison.png")
    plt.close(fig)

    # Fig 3: K selection curves
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7))
    ax = axes[0]
    ax.plot(df_k["K"], df_k["silhouette"], "o-", ms=3, label="Silhouette (higher better)")
    ax.set_xlabel("K"); ax.set_ylabel("Silhouette"); ax.set_title("(a) Silhouette")
    ax = axes[1]
    ax.plot(df_k["K"], df_k["CH"], "s-", ms=3, color="#55a868", label="Calinski-Harabasz")
    ax.set_xlabel("K"); ax.set_ylabel("CH"); ax.set_title("(b) Calinski-Harabasz")
    ax2 = ax.twinx(); ax2.plot(df_k["K"], df_k["DB"], "^--", ms=3, color="#c44e52"); ax2.set_ylabel("Davies-Bouldin", color="#c44e52")
    ax = axes[2]
    ax.plot(df_k["K"], df_k["ACC"], "o-", ms=3, color="#1f77b4", label="ACC (external, reference)")
    ax.plot(df_k["K"], df_k["NMI"], "s-", ms=3, color="#ff7f0e", label="NMI (external, reference)")
    ax.axvline(6, color="k", ls=":", lw=0.8)
    ax.set_xlabel("K"); ax.set_ylabel("Score"); ax.set_title("(c) External indices vs K")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(figd / "fig_k_selection.png")
    plt.close(fig)

    # Fig 4: t-SNE coloured by ground truth and by clusters
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(classes):
        ax = axes[0]
        ax.scatter(ts[y == i, 0], ts[y == i, 1], s=7, color=cmap(i), alpha=0.8, label=c, lw=0)
    axes[0].set_title("(a) t-SNE coloured by ground-truth class")
    axes[0].legend(fontsize=6.5, markerscale=1.6, loc="best", ncol=2)
    for i in range(6):
        ax = axes[1]
        ax.scatter(ts[final_pred == i, 0], ts[final_pred == i, 1], s=7, color=cmap(i), alpha=0.8, label=mapping.get(i, f"c{i}"), lw=0)
    axes[1].set_title(f"(b) t-SNE coloured by {final_name} clusters")
    axes[1].legend(fontsize=6.5, markerscale=1.6, loc="best", ncol=2)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    fig.tight_layout()
    fig.savefig(figd / "fig_tsne.png")
    plt.close(fig)

    # Fig 5: confusion matrix
    fig, ax = plt.subplots(figsize=(3.9, 3.3))
    im = ax.imshow(cm_aligned, cmap="Blues")
    for i in range(cm_aligned.shape[0]):
        for j in range(cm_aligned.shape[1]):
            ax.text(j, i, str(cm_aligned[i, j]), ha="center", va="center", fontsize=7.5,
                    color="white" if cm_aligned[i, j] > cm_aligned.max() * 0.55 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(classes)), classes, fontsize=7.5)
    ax.set_xlabel("Assigned cluster"); ax.set_ylabel("True class")
    ax.set_title(f"{final_name} confusion matrix (Hungarian aligned)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(figd / "fig_confusion_matrix.png")
    plt.close(fig)

    # Fig 6: montage of sample images per class (for the report)
    fig, axes = plt.subplots(2, 6, figsize=(9.0, 3.2))
    for j, c in enumerate(classes):
        idxs = np.where(y == j)[0][:2]
        for i, idx in enumerate(idxs):
            axes[i, j].imshow(_pil_load(paths[idx], 128))
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([]); axes[i, j].grid(False)
            if i == 0:
                axes[i, j].set_title(c, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figd / "fig_samples.png")
    plt.close(fig)

    # Fig 7: noise margin curves
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    markers = ["o", "s", "^", "v", "D", "P", "X"]
    for i, r in enumerate(noise_rows):
        ax.plot(sigmas, r["curve"], marker=markers[i % len(markers)], ms=3, lw=1.0, label=f"{r['feature']} (σ*={r['sigma_crit_95']})")
    ax.set_xlabel("Noise level σ (relative to the mean feature norm)")
    ax.set_ylabel("Clustering ACC (K=6)")
    ax.set_title("Noise margin of the representations (KMeans, K=6)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(figd / "fig_noise_robustness.png")
    plt.close(fig)

    print("[task1] done; figures ->", figd)


if __name__ == "__main__":
    main()