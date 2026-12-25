"""Task 2: image anomaly detection on MVTec-style hazelnut / zipper data.

Protocol
--------
* train: 200 normal ("good") + 50 anomalous ("bad") images per category;
* test : 55 (hazelnut) / 47 (zipper) images with hidden labels, predicted here.

Two families of detectors are built and compared
------------------------------------------------
(A) unsupervised, trained on the 200 good images only
    - kNN distance in frozen pretrained embeddings (cosine)
    - global Mahalanobis distance on PCA + Ledoit-Wolf covariance
    - PaDiM-style patch-level multivariate Gaussian (localisation aware)
(B) supervised, using good + bad training images
    - linear probe (logistic regression) on frozen embeddings
    - end-to-end fine-tuned ResNet18 with augmentation
(C) hybrid: score-level fusion  s = alpha * p_sup + (1-alpha) * percentile(s_unsup)

Model selection uses 5-fold stratified cross-validation on the 250 training
images; the test set is touched exactly once, by models refitted on the full
training set.

Run:  python src/dm2026/task2_anomaly.py
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

# Import the deep-learning stack once, at import time (in this environment a
# lazy `import torchvision` after matplotlib/torch can occasionally fail inside
# torch._dynamo's sympy import).
import torch  # noqa: E402
import torchvision  # noqa: E402,F401

from .common import (DATA_DIR, FIG_DIR, RESULTS_DIR, RANDOM_SEED, binary_anomaly_metrics, bootstrap_auroc, ensure_dirs,
                     save_json, set_seed, setup_matplotlib)

TASK = "task2"
CATS = ["hazelnut", "zipper"]
SIZE = 224
BACKBONES = ["resnet50", "res_multi", "convnext_tiny", "dinov2_vits14"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def _torch():
    import torch
    torch.set_num_threads(16)
    return torch


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data():
    base = DATA_DIR / "Image_Anomaly_Detection"
    labels = json.load(open(base / "image_anomaly_labels.json", encoding="utf-8"))
    data = {}
    for cat in CATS:
        good = sorted((base / cat / "train" / "good").glob("*.png"))
        bad = sorted((base / cat / "train" / "bad").glob("*.png"))
        test = sorted((base / cat / "test").glob("*.png"))
        test_y = np.array([1 if labels[f"{cat}/test/{p.name}"]["label"] == "bad" else 0 for p in test])
        data[cat] = {"train_paths": good + bad, "train_y": np.array([0] * len(good) + [1] * len(bad)),
                     "n_good": len(good), "n_bad": len(bad), "test_paths": test, "test_y": test_y}
    return data


def _pil_rgb(path):
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    return Image.open(path).convert("RGB")


def image_batch(paths, train=False):
    import torch
    from torchvision import transforms

    if train:
        tf = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(SIZE, scale=(0.65, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.2, 0.2, 0.15, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    else:
        tf = transforms.Compose([transforms.Resize(SIZE), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return torch.stack([tf(_pil_rgb(p)) for p in paths])


class PathDataset:
    """Torch dataset applying random augmentation on the fly (for fine-tuning)."""

    def __init__(self, paths, y, train=True):
        self.paths, self.y, self.train = list(paths), np.asarray(y), train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        from torchvision import transforms

        tf = self._tf
        x = tf(_pil_rgb(self.paths[i]))
        return x, torch.tensor([float(self.y[i])])

    @property
    def _tf(self):
        from torchvision import transforms

        if PathDataset._train_tf is None:
            PathDataset._train_tf = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomResizedCrop(SIZE, scale=(0.65, 1.0), ratio=(0.85, 1.18)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(0.2, 0.2, 0.15, 0.02),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
            PathDataset._eval_tf = transforms.Compose([transforms.Resize(SIZE), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        return PathDataset._train_tf if self.train else PathDataset._eval_tf


PathDataset._train_tf = None
PathDataset._eval_tf = None


# ---------------------------------------------------------------------------
# Frozen embeddings (global) and patch features (PaDiM)
# ---------------------------------------------------------------------------
def _build_backbone(name):
    import torch
    import torchvision

    if name == "resnet50":
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).eval()
        net.fc = torch.nn.Identity()
        return net
    if name == "convnext_tiny":
        net = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1).eval()
        net.classifier[-1] = torch.nn.Identity()
        return net
    if name == "dinov2_vits14":
        import timm

        net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=SIZE).eval()
        return net
    raise ValueError(name)


def extract_global(paths, backbone, batch=16):
    torch = _torch()
    net = _build_backbone(backbone)
    outs = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            x = image_batch(paths[s : s + batch], train=False)
            outs.append(net(x).numpy())
    return np.concatenate(outs).astype(np.float32)


def extract_res_multi(paths, batch=16):
    torch = _torch()
    import torchvision

    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            x = net.conv1(image_batch(paths[s : s + batch]))
            x = net.maxpool(net.relu(net.bn1(x)))
            x = net.layer2(net.layer1(x)); l3 = net.layer3(x); l4 = net.layer4(l3)
            outs.append(torch.cat([l3.mean((2, 3)), l4.mean((2, 3))], 1).numpy())
    return np.concatenate(outs).astype(np.float32)


def extract_patch(paths, dim_keep=100, batch=8, seed=RANDOM_SEED, grid=28):
    """ResNet50 layer2 (28x28) + up-sampled layer3, random dim selection (PaDiM)."""
    torch = _torch()
    import torch.nn.functional as F
    import torchvision

    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).eval()
    rng = np.random.RandomState(seed)
    dim_idx = rng.choice(512 + 1024, dim_keep, replace=False)
    outs = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            x = net.conv1(image_batch(paths[s : s + batch]))
            x = net.maxpool(net.relu(net.bn1(x)))
            x = net.layer2(net.layer1(x))            # (B,512,28,28)
            l3 = net.layer3(x)                        # (B,1024,14,14)
            l3 = F.interpolate(l3, size=(grid, grid), mode="bilinear", align_corners=False)
            f = torch.cat([x, l3], 1)                 # (B,1536,28,28)
            f = f[:, dim_idx, :, :].flatten(2).permute(0, 2, 1)   # (B,784,dim)
            outs.append(f.numpy().astype(np.float16))
    return np.concatenate(outs).astype(np.float32)          # (N,784,dim)


def get_global(data, backbone, cache):
    out = {}
    for cat in CATS:
        f = cache / f"global_{backbone}_{cat}.npz"
        if f.exists():
            z = np.load(f)
        else:
            tr = extract_res_multi(data[cat]["train_paths"]) if backbone == "res_multi" else extract_global(data[cat]["train_paths"], backbone)
            te = extract_res_multi(data[cat]["test_paths"]) if backbone == "res_multi" else extract_global(data[cat]["test_paths"], backbone)
            np.savez_compressed(f, train=tr, test=te)
            z = {"train": tr, "test": te}
            print(f"[task2] global {backbone} {cat}: {tr.shape} / {te.shape}")
        out[cat] = (z["train"], z["test"])
    return out


def get_patch(data, cache):
    out = {}
    for cat in CATS:
        f = cache / f"patch_{cat}.npz"
        if f.exists():
            z = np.load(f)
            out[cat] = (z["train"], z["test"])
        else:
            tr = extract_patch(data[cat]["train_paths"])
            te = extract_patch(data[cat]["test_paths"])
            np.savez_compressed(f, train=tr, test=te)
            out[cat] = (tr, te)
            print(f"[task2] patch {cat}: {tr.shape} / {te.shape}")
    return out


# ---------------------------------------------------------------------------
# Unsupervised detectors (fit on good data only)
# ---------------------------------------------------------------------------
def l2norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def knn_score(X_good, Xq, k=5):
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(l2norm(X_good))
    d, _ = nn.kneighbors(l2norm(Xq))
    return d.mean(1)


class GlobalMahalanobis:
    def __init__(self, var=0.95):
        self.var = var

    def fit(self, X):
        from sklearn.covariance import LedoitWolf
        from sklearn.decomposition import PCA

        self.pca = PCA(n_components=self.var, whiten=False, random_state=RANDOM_SEED).fit(X)
        Z = self.pca.transform(X)
        self.cov = LedoitWolf().fit(Z)
        return self

    def score(self, X):
        return self.cov.mahalanobis(self.pca.transform(X))


class PaDiM:
    """Patch-level Gaussian model: one multivariate normal per spatial position."""

    def __init__(self, eps=0.01, topk=1):
        self.eps, self.topk = eps, topk

    def fit(self, F_good):
        # F_good: (N, P, D)
        self.mean = F_good.mean(0).astype(np.float32)                     # (P,D)
        Xc = F_good - self.mean
        n, p, d = F_good.shape
        cov = np.einsum("npi,npj->pij", Xc, Xc, optimize=True) / max(n - 1, 1)
        cov += self.eps * np.eye(d, dtype=np.float32)[None]
        self.prec = np.linalg.inv(cov).astype(np.float32)                 # (P,D,D)
        return self

    def anomaly_map(self, F):
        # F: (M,P,D) -> (M,P)
        M = len(F)
        out = np.empty((M, F.shape[1]), dtype=np.float32)
        for s in range(0, M, 16):
            diff = F[s : s + 16] - self.mean[None]                        # (m,P,D)
            out[s : s + 16] = np.einsum("mpi,pij,mpj->mp", diff, self.prec, diff, optimize=True)
        return np.sqrt(np.clip(out, 0, None))

    def score(self, F):
        am = self.anomaly_map(F)
        if self.topk == 1:
            return am.max(1)
        k = self.topk
        return np.sort(am, axis=1)[:, -k:].mean(1)


# ---------------------------------------------------------------------------
# Supervised detectors
# ---------------------------------------------------------------------------
class LinearProbe:
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000))
        self.clf.fit(X, y)
        return self

    def score(self, X):
        return self.clf.predict_proba(X)[:, 1]


def tune_linear_probe(X, y, seed=RANDOM_SEED):
    from sklearn.model_selection import StratifiedKFold

    best_C, best_auc = 1.0, -1
    import numpy as _np

    from sklearn.metrics import roc_auc_score

    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        oof = _np.zeros(len(y))
        skf = StratifiedKFold(3, shuffle=True, random_state=seed)
        for tr, va in skf.split(X, y):
            lp = LinearProbe(C).fit(X[tr], y[tr])
            oof[va] = lp.score(X[va])
        auc = roc_auc_score(y, oof)
        if auc > best_auc:
            best_auc, best_C = auc, C
    return best_C, best_auc


def finetune_resnet(paths_tr, y_tr, paths_va=None, y_va=None, epochs=12, lr=1e-4, batch=16, seed=RANDOM_SEED, arch="resnet18", verbose=False):
    """Fine-tune a pretrained CNN as a binary anomaly classifier. Returns (net, history)."""
    torch = _torch()
    import torchvision
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    np.random.seed(seed)
    if arch == "resnet18":
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Linear(net.fc.in_features, 1)
    elif arch == "resnet50":
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = torch.nn.Linear(net.fc.in_features, 1)
    else:
        raise ValueError(arch)

    ds = PathDataset(paths_tr, y_tr, train=True)
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0, generator=g, drop_last=False)
    n_pos = int(np.sum(np.asarray(y_tr) == 1)); n_neg = len(y_tr) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    va_x = image_batch(paths_va, train=False) if paths_va is not None and len(paths_va) > 0 else None
    va_y = torch.tensor(np.asarray(y_va, dtype=np.float32)) if y_va is not None else None
    hist = []
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for x, y in dl:
            opt.zero_grad()
            out = net(x).squeeze(-1)
            loss = crit(out, y.squeeze(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(x)
        sched.step()
        if va_x is not None:
            net.eval()
            with torch.no_grad():
                p = torch.sigmoid(net(va_x).squeeze(-1))
                auc = _auc(va_y.numpy(), p.numpy())
            hist.append({"epoch": ep + 1, "train_loss": tot / len(ds), "val_auroc": auc})
            if verbose:
                print(f"    ep{ep+1} loss {tot/len(ds):.4f} val_auc {auc:.4f}")
    net.eval()
    return net, hist


def _auc(y, s):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


def predict_net(net, paths, batch=32):
    torch = _torch()
    outs = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            x = image_batch(paths[s : s + batch], train=False)
            outs.append(torch.sigmoid(net(x).squeeze(-1)).numpy())
    return np.concatenate(outs)


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def grad_cam(net, path, target_layer):
    torch = _torch()
    net.eval()
    x = image_batch([path], train=False)
    x.requires_grad_(True)
    feats, grads = {}, {}

    def fwd(m, i, o):
        feats["a"] = o.detach()

    def bwd(m, gi, go):
        grads["a"] = go[0].detach()

    h1 = target_layer.register_forward_hook(fwd)
    h2 = target_layer.register_full_backward_hook(bwd)
    logit = net(x)
    net.zero_grad()
    logit.backward()
    h1.remove(); h2.remove()
    A = feats["a"][0]                                # (C,h,w)
    G = grads["a"][0]
    w = G.mean((1, 2), keepdim=True)
    cam = torch.relu((w * A).sum(0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.numpy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-finetune", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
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

    data = load_data()
    for cat in CATS:
        d = data[cat]
        print(f"[task2] {cat}: train good={d['n_good']} bad={d['n_bad']}, test n={len(d['test_paths'])} pos={int(d['test_y'].sum())}")

    # ---- frozen embeddings ------------------------------------------------
    embs = {b: get_global(data, b, cache) for b in BACKBONES}
    patch = get_patch(data, cache)

    n_folds = 5
    from sklearn.model_selection import StratifiedKFold

    folds = {cat: list(StratifiedKFold(n_folds, shuffle=True, random_state=RANDOM_SEED).split(np.zeros(len(data[cat]["train_y"])), data[cat]["train_y"])) for cat in CATS}

    # =========================================================================
    # (A) UNSUPERVISED detectors: out-of-fold scores on train + test scores
    # =========================================================================
    unsup = {}   # name -> {cat: {"oof": (250,), "test": (n_test,), "thr": float}}
    for b in BACKBONES:
        unsup[f"kNN[{b}]"] = {}
        unsup[f"Maha[{b}]"] = {}
    unsup["PaDiM"] = {}

    t0 = time.perf_counter()
    for cat in CATS:
        d = data[cat]
        ytr = d["train_y"]
        for b in BACKBONES:
            Xtr_all, Xte = embs[b][cat]
            for name, maker in [(f"kNN[{b}]", lambda: None), (f"Maha[{b}]", lambda: GlobalMahalanobis())]:
                oof = np.zeros(len(ytr))
                for tr, va in folds[cat]:
                    good = tr[ytr[tr] == 0]
                    if name.startswith("kNN"):
                        oof[va] = knn_score(Xtr_all[good], Xtr_all[va], k=5)
                    else:
                        oof[va] = GlobalMahalanobis().fit(Xtr_all[good]).score(Xtr_all[va])
                if name.startswith("kNN"):
                    s_tr_good = knn_score(Xtr_all[ytr == 0][:], Xtr_all[ytr == 0], k=5)   # self-including; only for CDF
                    # leave-one-out style good reference for threshold: use k+1 neighbours to exclude self
                    from sklearn.neighbors import NearestNeighbors
                    nn = NearestNeighbors(n_neighbors=6, metric="cosine").fit(l2norm(Xtr_all[ytr == 0]))
                    dd, _ = nn.kneighbors(l2norm(Xtr_all[ytr == 0]))
                    s_good_cdf = dd[:, 1:].mean(1)
                    s_test = knn_score(Xtr_all[ytr == 0], Xte, k=5)
                else:
                    mdl = GlobalMahalanobis().fit(Xtr_all[ytr == 0])
                    # calibrate threshold on good samples (in-sample fit is optimistic -> use OOF good scores)
                    good_oof = oof[ytr == 0]
                    s_good_cdf = good_oof
                    s_test = mdl.score(Xte)
                thr = float(np.quantile(s_good_cdf, 0.95))
                unsup[name][cat] = {"oof": oof, "test": s_test, "thr": thr, "good_cdf": s_good_cdf}
        # PaDiM
        Ftr_all, Fte = patch[cat]
        oof = np.zeros(len(ytr))
        for tr, va in folds[cat]:
            good = tr[ytr[tr] == 0]
            oof[va] = PaDiM().fit(Ftr_all[good]).score(Ftr_all[va])
        mdl = PaDiM().fit(Ftr_all[ytr == 0])
        s_test = mdl.score(Fte)
        thr = float(np.quantile(oof[ytr == 0], 0.95))
        unsup["PaDiM"][cat] = {"oof": oof, "test": s_test, "thr": thr, "good_cdf": oof[ytr == 0]}
        print(f"[task2] unsupervised: {cat} done ({time.perf_counter()-t0:.0f}s)")
    del patch   # free memory

    # =========================================================================
    # (B) SUPERVISED: linear probes + fine-tuned resnet18
    # =========================================================================
    sup = {}
    for b in BACKBONES:
        sup[f"LinProbe[{b}]"] = {}
    sup["FT-ResNet18"] = {}
    norm_stats = {}
    for cat in CATS:
        d = data[cat]
        ytr, yte = d["train_y"], d["test_y"]
        for b in BACKBONES:
            Xtr_all, Xte = embs[b][cat]
            oof = np.zeros(len(ytr))
            for tr, va in folds[cat]:
                C, _ = tune_linear_probe(Xtr_all[tr], ytr[tr])
                oof[va] = LinearProbe(C).fit(Xtr_all[tr], ytr[tr]).score(Xtr_all[va])
            C, _ = tune_linear_probe(Xtr_all, ytr)
            s_test = LinearProbe(C).fit(Xtr_all, ytr).score(Xte)
            sup[f"LinProbe[{b}]"][cat] = {"oof": oof, "test": s_test, "thr": 0.5, "C": C}
        print(f"[task2] linear probes done for {cat}")

    ft_path = out / "finetune_resnet18.npz"
    if args.skip_finetune and ft_path.exists():
        z = np.load(ft_path)
        for cat in CATS:
            sup["FT-ResNet18"][cat] = {"oof": z[f"oof_{cat}"], "test": z[f"test_{cat}"], "thr": 0.5, "hist": None}
    else:
        import torch
        cv_hist = {cat: None for cat in CATS}
        for cat in CATS:
            d = data[cat]
            ytr, yte = d["train_y"], d["test_y"]
            oof = np.zeros(len(ytr))
            t0 = time.perf_counter()
            for fi, (tr, va) in enumerate(folds[cat]):
                net, hist = finetune_resnet([d["train_paths"][i] for i in tr], ytr[tr],
                                            [d["train_paths"][i] for i in va], ytr[va], epochs=args.epochs, arch="resnet18")
                oof[va] = predict_net(net, [d["train_paths"][i] for i in va])
                cv_hist[cat] = hist
                print(f"[task2] FT {cat} fold {fi+1}/{n_folds} val_auc={_auc(ytr[va], oof[va]):.4f} ({time.perf_counter()-t0:.0f}s)")
            net, hist = finetune_resnet(d["train_paths"], ytr, epochs=args.epochs, arch="resnet18")
            s_test = predict_net(net, d["test_paths"])
            torch.save(net.state_dict(), out / f"ft_resnet18_{cat}.pt")
            sup["FT-ResNet18"][cat] = {"oof": oof, "test": s_test, "thr": 0.5, "hist": hist}
            print(f"[task2] FT {cat} final: CV AUROC={_auc(ytr, oof):.4f}, test AUROC={_auc(yte, s_test):.4f}")
        np.savez(ft_path, **{f"oof_{c}": sup["FT-ResNet18"][c]["oof"] for c in CATS}, **{f"test_{c}": sup["FT-ResNet18"][c]["test"] for c in CATS})

    # =========================================================================
    # (C) HYBRID fusion: CV-selected alpha
    # =========================================================================
    def pct_ref(scores, ref):
        ref = np.sort(ref)
        return np.searchsorted(ref, scores, side="right") / len(ref)

    # choose best unsupervised member per category by OOF AUROC
    unsup_names = list(unsup.keys())
    best_unsup = {}
    for cat in CATS:
        ytr = data[cat]["train_y"]
        best_unsup[cat] = max(unsup_names, key=lambda n: _auc(ytr, unsup[n][cat]["oof"]))
    print("[task2] best unsupervised per category:", best_unsup)

    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    fuse_alpha, best_score = 0.5, -1
    fuse = {cat: {"oof": None, "test": None, "thr": 0.5} for cat in CATS}
    for a in alphas:
        aucs = []
        for cat in CATS:
            ytr = data[cat]["train_y"]
            u = unsup[best_unsup[cat]][cat]
            p_oof = pct_ref(u["oof"], u["good_cdf"])
            s = a * sup["FT-ResNet18"][cat]["oof"] + (1 - a) * p_oof
            aucs.append(_auc(ytr, s))
        m = float(np.mean(aucs))
        if m > best_score:
            best_score, fuse_alpha = m, a
    for cat in CATS:
        u = unsup[best_unsup[cat]][cat]
        fuse[cat]["oof"] = fuse_alpha * sup["FT-ResNet18"][cat]["oof"] + (1 - fuse_alpha) * pct_ref(u["oof"], u["good_cdf"])
        fuse[cat]["test"] = fuse_alpha * sup["FT-ResNet18"][cat]["test"] + (1 - fuse_alpha) * pct_ref(u["test"], u["good_cdf"])
    print(f"[task2] fusion alpha={fuse_alpha} (mean CV AUROC={best_score:.4f})")

    # =========================================================================
    # Metrics: CV (OOF) and TEST
    # =========================================================================
    all_methods = {}
    for n in unsup:
        all_methods[n] = {cat: {"oof": unsup[n][cat]["oof"], "test": unsup[n][cat]["test"], "thr": unsup[n][cat]["thr"]} for cat in CATS}
    for n in sup:
        all_methods[n] = {cat: {"oof": sup[n][cat]["oof"], "test": sup[n][cat]["test"], "thr": sup[n][cat]["thr"]} for cat in CATS}
    all_methods["Hybrid(fused)"] = fuse

    cv_metrics, test_metrics = {}, {}
    for n, dct in all_methods.items():
        cv_metrics[n], test_metrics[n] = {}, {}
        for cat in CATS:
            ytr, yte = data[cat]["train_y"], data[cat]["test_y"]
            thr = dct[cat]["thr"]
            cv_metrics[n][cat] = binary_anomaly_metrics(ytr, dct[cat]["oof"], thr)
            test_metrics[n][cat] = binary_anomaly_metrics(yte, dct[cat]["test"], thr)
            test_metrics[n][cat]["AUROC_CI95"] = list(bootstrap_auroc(yte, dct[cat]["test"])) if len(np.unique(yte)) > 1 else [float("nan")] * 2
        # macro average across the two categories
        cv_metrics[n]["macro"] = {k: float(np.mean([cv_metrics[n][c][k] for c in CATS])) for k in ["AUROC", "AUPRC", "F1", "TPR@FPR5%"]}
        test_metrics[n]["macro"] = {k: float(np.mean([test_metrics[n][c][k] for c in CATS])) for k in ["AUROC", "AUPRC", "F1", "TPR@FPR5%"]}

    print("\n[task2] ===== TEST summary (macro over hazelnut / zipper) =====")
    for n in sorted(test_metrics, key=lambda k: -test_metrics[k]["macro"]["AUROC"]):
        m = test_metrics[n]["macro"]
        print(f"  {n:20s} AUROC={m['AUROC']:.4f} AUPRC={m['AUPRC']:.4f} F1={m['F1']:.3f} TPR@FPR5={m['TPR@FPR5%']:.3f}   | haz={test_metrics[n]['hazelnut']['AUROC']:.4f} zip={test_metrics[n]['zipper']['AUROC']:.4f}")
    print("\n[task2] ===== CV (OOF, 250 train images/cat) =====")
    for n in sorted(cv_metrics, key=lambda k: -cv_metrics[k]["macro"]["AUROC"]):
        m = cv_metrics[n]["macro"]
        print(f"  {n:20s} AUROC={m['AUROC']:.4f} AUPRC={m['AUPRC']:.4f} F1={m['F1']:.3f}")

    # ---------------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------------
    summary = {
        "data": {cat: {"train_good": data[cat]["n_good"], "train_bad": data[cat]["n_bad"], "test_total": len(data[cat]["test_paths"]),
                       "test_bad": int(data[cat]["test_y"].sum()), "test_good": int((data[cat]["test_y"] == 0).sum())} for cat in CATS},
        "frozen_backbones": BACKBONES, "folds": n_folds, "epochs_finetune": args.epochs,
        "best_unsupervised_per_category": best_unsup, "fusion_alpha": fuse_alpha, "fusion_cv_auroc": best_score,
        "cv_metrics": cv_metrics, "test_metrics": test_metrics,
    }
    save_json(summary, out / "metrics.json")
    np.savez_compressed(out / "scores.npz",
                        **{f"{n}__{cat}__{part}": all_methods[n][cat][part] for n in all_methods for cat in CATS for part in ["oof", "test"]})

    # ======================================================================
    # Figures
    # ======================================================================
    # Fig 1: samples
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 4.4))
    for j, cat in enumerate(CATS):
        d = data[cat]
        gp = [d["train_paths"][i] for i in np.where(d["train_y"] == 0)[0][:2]]
        bp = [d["train_paths"][i] for i in np.where(d["train_y"] == 1)[0][:2]]
        for k, p in enumerate(gp):
            axes[0, j * 2 + k].imshow(_pil_rgb(p)); axes[0, j * 2 + k].set_title(f"{cat} normal", fontsize=8)
        for k, p in enumerate(bp):
            axes[1, j * 2 + k].imshow(_pil_rgb(p)); axes[1, j * 2 + k].set_title(f"{cat} anomalous", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.tight_layout()
    fig.savefig(figd / "fig_samples.png")
    plt.close(fig)

    # Fig 2: CV / test AUROC bar chart (macro)
    names_sorted = sorted(test_metrics, key=lambda k: test_metrics[k]["macro"]["AUROC"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
    yy = np.arange(len(names_sorted))
    axes[0].barh(yy - 0.2, [cv_metrics[n]["macro"]["AUROC"] for n in names_sorted], height=0.4, color="#4c72b0", label="5-fold CV AUROC")
    axes[0].barh(yy + 0.2, [cv_metrics[n]["macro"]["F1"] for n in names_sorted], height=0.4, color="#dd8452", label="5-fold CV F1")
    axes[0].set_yticks(yy, names_sorted, fontsize=7)
    axes[0].set_xlim(0.4, 1.12); axes[0].set_title("(a) Cross-validation on train (OOF)")
    axes[0].legend(fontsize=6.5, loc="lower right")
    axes[1].barh(yy - 0.2, [test_metrics[n]["macro"]["AUROC"] for n in names_sorted], height=0.4, color="#55a868", label="Test AUROC")
    axes[1].barh(yy + 0.2, [test_metrics[n]["macro"]["AUPRC"] for n in names_sorted], height=0.4, color="#c44e52", label="Test AUPRC")
    axes[1].set_xlim(0, 1.13); axes[1].set_title("(b) Held-out test set (macro over categories)")
    axes[1].legend(fontsize=6.5, loc="lower right")
    for i, n in enumerate(names_sorted):
        axes[1].text(test_metrics[n]["macro"]["AUROC"] + 0.005, i - 0.2, f"{test_metrics[n]['macro']['AUROC']:.3f}", va="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(figd / "fig_method_comparison.png")
    plt.close(fig)

    # Fig 3: ROC and PR curves on test for representative methods
    from sklearn.metrics import precision_recall_curve, roc_curve

    rep = ["kNN[resnet50]", "PaDiM", "LinProbe[resnet50]", "FT-ResNet18", "Hybrid(fused)"]
    rep = [r for r in rep if r in all_methods]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4))
    for j, cat in enumerate(CATS):
        yte = data[cat]["test_y"]
        ax = axes[0, j]
        for n in rep:
            fpr, tpr, _ = roc_curve(yte, all_methods[n][cat]["test"])
            ax.plot(fpr, tpr, lw=1.1, label=f"{n} ({test_metrics[n][cat]['AUROC']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6)
        ax.set_title(f"({chr(97+j)}) {cat}: ROC on test")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=6.3, loc="lower right")
        ax = axes[1, j]
        for n in rep:
            pr, rc, _ = precision_recall_curve(yte, all_methods[n][cat]["test"])
            ax.plot(rc, pr, lw=1.1, label=f"{n} ({test_metrics[n][cat]['AUPRC']:.3f})")
        ax.axhline(yte.mean(), color="k", ls="--", lw=0.6)
        ax.set_title(f"({chr(99+j)}) {cat}: PR on test")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=6.3, loc="lower left")
    fig.tight_layout()
    fig.savefig(figd / "fig_roc_pr.png")
    plt.close(fig)

    # Fig 4: score distributions of the hybrid on test
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.6))
    for j, cat in enumerate(CATS):
        yte = data[cat]["test_y"]
        s = fuse[cat]["test"]
        ax = axes[j]
        bins = np.linspace(0, 1, 26)
        ax.hist(s[yte == 0], bins=bins, color="#74c476", alpha=0.8, label="normal")
        ax.hist(s[yte == 1], bins=bins, color="#d62728", alpha=0.65, label="anomalous")
        ax.axvline(0.5, color="k", ls="--", lw=0.8, label="decision threshold 0.5")
        ax.set_title(f"{cat}: fused anomaly score on test")
        ax.set_xlabel("score"); ax.set_ylabel("count"); ax.legend(fontsize=6.5)
        acc = test_metrics["Hybrid(fused)"][cat]["accuracy"]
        ax.text(0.02, 0.95, f"max={s.max():.2f}\nACC={acc:.3f}", transform=ax.transAxes, va="top", fontsize=7)
    fig.tight_layout()
    fig.savefig(figd / "fig_score_distribution.png")
    plt.close(fig)

    # Fig 5: Grad-CAM on test images (fine-tuned ResNet18)
    try:
        import torch
        import torchvision

        fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.8))
        for j, cat in enumerate(CATS):
            net = torchvision.models.resnet18(weights=None)
            net.fc = torch.nn.Linear(net.fc.in_features, 1)
            net.load_state_dict(torch.load(out / f"ft_resnet18_{cat}.pt", map_location="cpu"))
            net.eval()
            yte = data[cat]["test_y"]
            s = sup["FT-ResNet18"][cat]["test"]
            bad_idx = np.where(yte == 1)[0]
            good_idx = np.where(yte == 0)[0]
            pick_bad = bad_idx[np.argsort(-s[bad_idx])[:1]]
            pick_good = good_idx[np.argsort(s[good_idx])[:1]]
            for r, idx in enumerate(list(pick_bad) + list(pick_good)):
                p = data[cat]["test_paths"][idx]
                cam = grad_cam(net, p, net.layer4[-1])
                img = np.asarray(_pil_rgb(p).resize((SIZE, SIZE)), dtype=np.float32) / 255.0
                ax = axes[r, j * 2]
                ax.imshow(img); ax.set_title(f"{cat} test#{idx}: {'BAD' if yte[idx] else 'good'} p={s[idx]:.2f}", fontsize=7)
                ax2 = axes[r, j * 2 + 1]
                ax2.imshow(img)
                ax2.imshow(cam, cmap="jet", alpha=0.45)
                ax2.set_title("Grad-CAM (fine-tuned ResNet18)", fontsize=7)
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        fig.tight_layout()
        fig.savefig(figd / "fig_gradcam.png")
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("[task2] Grad-CAM skipped:", repr(e))

    # Fig 6: PaDiM anomaly maps
    try:
        patch = get_patch(data, cache)
        fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.8))
        for j, cat in enumerate(CATS):
            d = data[cat]
            Ftr, Fte = patch[cat]
            mdl = PaDiM().fit(Ftr[d["train_y"] == 0])
            am = mdl.anomaly_map(Fte).reshape(-1, 28, 28)
            yte = d["test_y"]
            sc = am.reshape(len(am), -1).max(1)
            pickup = np.where(yte == 1)[0][np.argsort(-sc[yte == 1])[:1]]
            pickg = np.where(yte == 0)[0][np.argsort(sc[yte == 0])[:1]]
            for r, idx in enumerate(list(pickup) + list(pickg)):
                img = np.asarray(_pil_rgb(d["test_paths"][idx]).resize((SIZE, SIZE)), dtype=np.float32) / 255.0
                ax = axes[r, j * 2]; ax.imshow(img)
                ax.set_title(f"{cat} test#{idx}: {'BAD' if yte[idx] else 'good'} score={sc[idx]:.2f}", fontsize=7)
                ax2 = axes[r, j * 2 + 1]
                ax2.imshow(img)
                ax2.imshow(am[idx], cmap="inferno", alpha=0.5, extent=(0, SIZE, SIZE, 0))
                ax2.set_title("PaDiM anomaly map", fontsize=7)
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        fig.tight_layout()
        fig.savefig(figd / "fig_padim_maps.png")
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("[task2] PaDiM maps skipped:", repr(e))

    print("[task2] done; figures ->", figd)


if __name__ == "__main__":
    main()