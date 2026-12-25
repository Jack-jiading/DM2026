"""Task 3: Time-series forecasting (weather.csv).

Goal: using the past 2 hours (12 time steps, 10-min interval) of all 21
meteorological indicators, predict the CO2 concentration (ppm) at the next
time step.

Pipeline
--------
1. cleaning: drop duplicated timestamp, re-index on a regular 10-min grid,
   replace the -9999 missing code with NaN and interpolate linearly;
2. sliding windows of length 12 -> 1 target (CO2 at t+1);
3. chronological train / validation / test split (70 / 10 / 20 %);
4. z-score standardisation with *training* statistics only;
5. baselines and models: persistence, Ridge (direct linear), LightGBM,
   MLP, 1D-CNN, LSTM, Transformer encoder, and a validation-weighted
   ensemble;
6. metrics: RMSE, MAE, R^2, MAPE, improvement over persistence.

Run:  python src/dm2026/task3_forecast.py
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .common import DATA_DIR, FIG_DIR, RESULTS_DIR, RANDOM_SEED, ensure_dirs, save_json, set_seed, setup_matplotlib, Timer

TASK_DIR = "task3"
WINDOW = 12          # past 2 hours, 10-min sampling
SENTINEL = -9999.0   # missing-value code used by the weather station
TRAIN_RATIO, VAL_RATIO = 0.70, 0.10
N_FEATURES = 21


# --------------------------------------------------------------------------
# 1. Data loading and cleaning
# --------------------------------------------------------------------------
def load_weather():
    df = pd.read_csv(DATA_DIR / "weather.csv")
    info = {"raw_shape": list(df.shape)}
    df["dt"] = pd.to_datetime(df["date"], format="%Y/%m/%d %H:%M")
    info["raw_first"] = str(df["dt"].iloc[0])
    info["raw_last"] = str(df["dt"].iloc[-1])
    info["duplicated_timestamps"] = int(df["dt"].duplicated().sum())
    df = df.drop_duplicates(subset="dt", keep="first").set_index("dt").drop(columns=["date"])

    # regular 10-min grid: reveal the timestamps that are absent from the file
    grid = pd.date_range(df.index.min(), df.index.max(), freq="10min")
    info["grid_points"] = len(grid)
    info["missing_timestamps"] = int(len(grid) - len(df))
    df = df.reindex(grid)

    num_cols = list(df.columns)
    info["columns"] = num_cols
    sentinel_counts = {c: int((df[c] == SENTINEL).sum()) for c in num_cols}
    info["sentinel_counts"] = {k: v for k, v in sentinel_counts.items() if v > 0}
    df = df.replace(SENTINEL, np.nan)
    info["nan_counts"] = {c: int(df[c].isna().sum()) for c in num_cols if df[c].isna().any()}
    # time-ordered linear interpolation (every gap is short: <= 34 steps)
    df[num_cols] = df[num_cols].interpolate(method="time", limit_direction="both")
    info["nan_after_interp"] = int(df.isna().sum().sum())
    info["clean_shape"] = list(df.shape)
    info["first"] = str(df.index[0])
    info["last"] = str(df.index[-1])
    return df.astype(float), info


# --------------------------------------------------------------------------
# 2. Windows & split
# --------------------------------------------------------------------------
def make_windows(values: np.ndarray, window: int):
    """values: (N, C) -> X (M, window, C), y (M,) ; M = N - window."""
    n = len(values)
    idx = np.arange(n - window)
    X = np.stack([values[i : i + window] for i in idx])      # (M, T, C)
    y = values[idx + window, values.shape[1] - 1]            # last column = CO2
    return X.astype(np.float32), y.astype(np.float32), idx


# --------------------------------------------------------------------------
# 3. Deep models (PyTorch, CPU)
# --------------------------------------------------------------------------
def _torch():
    import torch
    torch.set_num_threads(16)
    return torch


class MLPNet:
    def __init__(self, c_in, seed):
        torch = _torch()
        torch.manual_seed(seed)

        class _Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.f = torch.nn.Sequential(
                    torch.nn.Flatten(),
                    torch.nn.Linear(c_in * WINDOW, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                    torch.nn.Linear(256, 128), torch.nn.ReLU(),
                    torch.nn.Linear(128, 1),
                )

            def forward(self, x):
                return self.f(x).squeeze(-1)

        self.net = _Net()


class CNNNet:
    def __init__(self, c_in, seed):
        torch = _torch()
        torch.manual_seed(seed)

        class _Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Sequential(
                    torch.nn.Conv1d(c_in, 64, kernel_size=3, padding=1), torch.nn.ReLU(),
                    torch.nn.Conv1d(64, 64, kernel_size=3, padding=1), torch.nn.ReLU(),
                    torch.nn.MaxPool1d(2),
                    torch.nn.Conv1d(64, 64, kernel_size=3, padding=1), torch.nn.ReLU(),
                )
                self.head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Dropout(0.1), torch.nn.Linear(64 * (WINDOW // 2), 1))

            def forward(self, x):                     # x: (B, T, C)
                h = self.conv(x.transpose(1, 2))
                return self.head(h).squeeze(-1)

        self.net = _Net()


class LSTMNet:
    def __init__(self, c_in, seed):
        torch = _torch()
        torch.manual_seed(seed)

        class _Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = torch.nn.LSTM(c_in, 64, num_layers=1, batch_first=True)
                self.head = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(64, 1))

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1]).squeeze(-1)

        self.net = _Net()


class TransformerNet:
    def __init__(self, c_in, seed, d_model=64, nhead=4, layers=2):
        torch = _torch()
        torch.manual_seed(seed)

        class _Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(c_in, d_model)
                self.pos = torch.nn.Parameter(torch.randn(1, WINDOW, d_model) * 0.02)
                enc = torch.nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.1,
                    batch_first=True, activation="gelu", norm_first=True)
                self.enc = torch.nn.TransformerEncoder(enc, num_layers=layers)
                self.norm = torch.nn.LayerNorm(d_model)
                self.head = torch.nn.Linear(d_model, 1)

            def forward(self, x):
                h = self.enc(self.proj(x) + self.pos)
                return self.head(self.norm(h).mean(dim=1)).squeeze(-1)

        self.net = _Net()


def train_torch(net, Xtr, ytr, Xva, yva, epochs=80, batch=256, lr=1e-3, patience=10, seed=RANDOM_SEED, verbose=False):
    torch = _torch()
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.MSELoss()
    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva)
    yva_t = torch.from_numpy(yva)
    best = float("inf")
    best_state = None
    bad = 0
    hist = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        for s in range(0, len(Xtr_t), batch):
            b = perm[s : s + batch]
            opt.zero_grad()
            loss = loss_fn(net(Xtr_t[b]), ytr_t[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            va = loss_fn(net(Xva_t), yva_t).item()
        hist.append(va)
        if va < best - 1e-6:
            best = va
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and (ep % 10 == 0):
            print(f"    ep {ep:3d} val_mse {va:.5f}")
    net.load_state_dict(best_state)
    net.eval()
    return hist, ep + 1


def predict_torch(net, X):
    torch = _torch()
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), 1024):
            outs.append(net(torch.from_numpy(X[s : s + 1024])).numpy())
    return np.concatenate(outs)


# --------------------------------------------------------------------------
# 4. Metrics
# --------------------------------------------------------------------------
def metrics(y, yhat):
    err = yhat - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot
    mape = float(np.mean(np.abs(err / y)) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer epochs for a smoke test")
    args = ap.parse_args(argv)
    ensure_dirs()
    set_seed()
    plt = setup_matplotlib()
    out = RESULTS_DIR / TASK_DIR
    out.mkdir(parents=True, exist_ok=True)
    figd = FIG_DIR / TASK_DIR
    figd.mkdir(parents=True, exist_ok=True)

    df, info = load_weather()
    cols = list(df.columns)
    co2_idx = cols.index("CO2 (ppm)")
    values = df.values.astype(np.float32)
    N = len(values)
    print(f"[task3] cleaned grid: {df.shape}, first={df.index[0]}, last={df.index[-1]}")
    print("[task3] data quality:", {k: info[k] for k in ["duplicated_timestamps", "missing_timestamps", "sentinel_counts"]})

    # ---- EDA artefacts -----------------------------------------------------
    eda = {
        "describe": df.describe().T[["mean", "std", "min", "50%", "max"]].round(3).to_dict(orient="index"),
        "pearson_with_co2": df.corr()["CO2 (ppm)"].round(3).to_dict(),
        # short-horizon (10-min difference) correlations: local dynamics
        "diff_pearson_with_co2": df.diff().corr()["CO2 (ppm)"].round(3).to_dict(),
        "co2_acf": [float(pd.Series(df["CO2 (ppm)"].values).autocorr(lag=l)) for l in [1, 2, 3, 6, 12, 144]],
        "co2_diff_std": float(df["CO2 (ppm)"].diff().std()),
        "co2_daily_amplitude_mean": float(df.groupby(df.index.hour)["CO2 (ppm)"].mean().max() - df.groupby(df.index.hour)["CO2 (ppm)"].mean().min()),
    }

    # ---- windows -----------------------------------------------------------
    Xraw, yraw, idx = make_windows(values, WINDOW)
    M = len(Xraw)
    n_train = int(M * TRAIN_RATIO)
    n_val = int(M * VAL_RATIO)
    sl_train = slice(0, n_train)
    sl_val = slice(n_train, n_train + n_val)
    sl_test = slice(n_train + n_val, M)
    info.update({"n_windows": M, "n_train": n_train, "n_val": n_val, "n_test": M - n_train - n_val,
                 "train_period": [str(df.index[idx[0]]), str(df.index[idx[n_train - 1] + WINDOW])],
                 "val_period": [str(df.index[idx[n_train]]), str(df.index[idx[n_train + n_val - 1] + WINDOW])],
                 "test_period": [str(df.index[idx[n_train + n_val]]), str(df.index[idx[-1] + WINDOW])],
                 "target_mean_train": float(yraw[sl_train].mean()), "target_std_train": float(yraw[sl_train].std())})

    # standardisation with training statistics ONLY
    mu = Xraw[sl_train].reshape(-1, N_FEATURES).mean(0)
    sd = Xraw[sl_train].reshape(-1, N_FEATURES).std(0)
    sd[sd < 1e-8] = 1.0
    Xz = (Xraw - mu) / sd
    # ---- residual anchoring -----------------------------------------------
    # The target is re-defined as the *change* ΔCO2 = CO2(t+1) - CO2(t) relative to
    # the last observed value inside the window ("anchor").  Every model therefore
    # only has to learn the short-term innovation; predicting Δ = 0 reproduces the
    # persistence baseline, which makes all models strictly comparable and prevents
    # them from being worse than persistence by construction.
    co2_last = Xraw[:, -1, co2_idx]
    delta = yraw - co2_last
    y_mu, y_sd = float(delta[sl_train].mean()), float(delta[sl_train].std())
    yz = (delta - y_mu) / y_sd

    def to_ppm(pred_z, sl):
        return co2_last[sl] + pred_z * y_sd + y_mu

    info.update({"delta_mean_train_ppm": y_mu, "delta_std_train_ppm": y_sd})
    Xtr, ytr = Xz[sl_train], yz[sl_train]
    Xva, yva = Xz[sl_val], yz[sl_val]
    Xte, yte = Xz[sl_test], yz[sl_test]
    yte_ppm = yraw[sl_test]
    print(f"[task3] windows: train {len(Xtr)}, val {len(Xva)}, test {len(Xte)}")
    print(f"[task3] test period: {info['test_period'][0]} ~ {info['test_period'][1]}")

    preds_z = {}
    val_z = {}
    timings = {}
    training_curves = {}

    # ---- persistence -------------------------------------------------------
    # CO2 at t+1 = CO2 at t (the last observed CO2 inside the window)
    pers_ppm = Xraw[sl_test][:, -1, co2_idx]
    preds_ppm = {"Persistence": pers_ppm}

    # ---- Ridge (direct linear / ARX) ---------------------------------------
    from sklearn.linear_model import Ridge

    flat = lambda A: A.reshape(len(A), -1)
    t0 = time.perf_counter()
    best_a, best_r = None, float("inf")
    for a in [0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]:
        m = Ridge(alpha=a).fit(flat(Xtr), ytr)
        r = float(np.mean((m.predict(flat(Xva)) - yva) ** 2))
        if r < best_r:
            best_r, best_a, best_m = r, a, m
    preds_z["Ridge"] = best_m.predict(flat(Xte))
    val_z["Ridge"] = best_m.predict(flat(Xva))
    preds_ppm["Ridge"] = to_ppm(preds_z["Ridge"], sl_test)
    timings["Ridge"] = time.perf_counter() - t0
    info["ridge_alpha"] = best_a

    # ---- Ridge on CO2 lags only (ablation) ---------------------------------
    co2_only_tr, co2_only_va, co2_only_te = Xtr[:, :, [co2_idx]], Xva[:, :, [co2_idx]], Xte[:, :, [co2_idx]]
    m_abl = Ridge(alpha=best_a).fit(flat(co2_only_tr), ytr)
    abl_ridge = {"Ridge-CO2only": metrics(yte_ppm, to_ppm(m_abl.predict(flat(co2_only_te)), sl_test))}

    # ---- LightGBM ----------------------------------------------------------
    import lightgbm as lgb

    hours = df.index[idx + WINDOW].hour.values + df.index[idx + WINDOW].minute.values / 60.0  # time of day of the target

    def lgb_features(X, hrs):
        """Engineered features on top of the raw window (X: M,T,C, standardised)."""
        co2 = X[:, :, co2_idx]
        d = np.diff(co2, axis=1)                            # 11 first differences
        dall = np.diff(X, axis=1).reshape(len(X), -1)       # changes of all 21 indicators
        ang = 2 * np.pi * hrs
        F = [X[:, -1, :],                                   # current values of 21 indicators
             co2,                                           # 12 CO2 lags
             d,                                             # CO2 slopes
             co2.mean(1, keepdims=True), co2.std(1, keepdims=True),
             co2[:, -1:] - co2[:, :1], co2[:, -1:] - co2[:, -4:-3], co2[:, -1:] - co2[:, -7:-6],
             dall,
             np.sin(ang)[:, None], np.cos(ang)[:, None], np.sin(2 * ang)[:, None], np.cos(2 * ang)[:, None]]
        return np.concatenate(F, axis=1).astype(np.float32)

    Ftr, Fva, Fte = lgb_features(Xtr, hours[sl_train]), lgb_features(Xva, hours[sl_val]), lgb_features(Xte, hours[sl_test])
    feat_names = [f"{c}_t0" for c in cols] + [f"CO2_lag{k}" for k in range(WINDOW)] + [f"dCO2_{k}" for k in range(1, WINDOW)] + \
                 ["co2_mean", "co2_std", "co2_delta_12", "co2_delta_3", "co2_delta_6"] + \
                 [f"d{c}_t{k}" for k in range(1, WINDOW) for c in cols] + ["sin_h", "cos_h", "sin_2h", "cos_2h"]
    t0 = time.perf_counter()
    lgb_params = dict(objective="regression", metric="l2", learning_rate=0.03, num_leaves=15, min_child_samples=80,
                      subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0, n_estimators=4000,
                      random_state=RANDOM_SEED, n_jobs=16, verbose=-1, deterministic=True)
    dtr = lgb.Dataset(Ftr, ytr, feature_name=feat_names)
    dva = lgb.Dataset(Fva, yva, reference=dtr)
    gbm = lgb.train(lgb_params, dtr, num_boost_round=4000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    preds_z["LightGBM"] = gbm.predict(Fte, num_iteration=gbm.best_iteration)
    val_z["LightGBM"] = gbm.predict(Fva, num_iteration=gbm.best_iteration)
    preds_ppm["LightGBM"] = to_ppm(preds_z["LightGBM"], sl_test)
    timings["LightGBM"] = time.perf_counter() - t0
    info["lgb_best_iteration"] = int(gbm.best_iteration)
    imp = pd.Series(gbm.feature_importance("gain"), index=feat_names).sort_values(ascending=False)
    imp.to_csv(out / "lgb_gain_importance.csv")
    # ablation: LightGBM with CO2 lags + diffs only (pure autoregressive)
    def lgb_co2_features(X):
        co2 = X[:, :, co2_idx]
        return np.concatenate([co2, np.diff(co2, axis=1)], axis=1)
    g_abl = lgb.train({**lgb_params, "num_leaves": 31}, lgb.Dataset(lgb_co2_features(Xtr), ytr), num_boost_round=2000,
                      valid_sets=[lgb.Dataset(lgb_co2_features(Xva), yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
    abl_lgb = {"LightGBM-CO2only": metrics(yte_ppm, to_ppm(g_abl.predict(lgb_co2_features(Xte), num_iteration=g_abl.best_iteration), sl_test))}

    # ---- Deep models -------------------------------------------------------
    epochs = 8 if args.quick else 90
    deep_specs = {
        "MLP": (MLPNet, Xtr, Xva, Xte),
        "CNN1D": (CNNNet, Xtr, Xva, Xte),
        "LSTM": (LSTMNet, Xtr, Xva, Xte),
        "Transformer": (TransformerNet, Xtr, Xva, Xte),
    }
    torch = _torch()
    for name, (cls, a_tr, a_va, a_te) in deep_specs.items():
        t0 = time.perf_counter()
        model = cls(N_FEATURES, RANDOM_SEED).net
        hist, n_ep = train_torch(model, a_tr, ytr, a_va, yva, epochs=epochs, batch=256, lr=1e-3, patience=12, seed=RANDOM_SEED)
        preds_z[name] = predict_torch(model, a_te)
        val_z[name] = predict_torch(model, a_va)
        preds_ppm[name] = to_ppm(preds_z[name], sl_test)
        timings[name] = time.perf_counter() - t0
        training_curves[name] = hist
        info[f"{name}_epochs_run"] = int(n_ep)
        if name == "LSTM":
            # CO2-only ablation with the LSTM
            t0 = time.perf_counter()
            abl = LSTMNet(1, RANDOM_SEED).net
            train_torch(abl, co2_only_tr, ytr, co2_only_va, yva, epochs=epochs, batch=256, lr=1e-3, patience=12, seed=RANDOM_SEED)
            abl_lstm = {"LSTM-CO2only": metrics(yte_ppm, to_ppm(predict_torch(abl, co2_only_te), sl_test))}
            timings["LSTM-CO2only"] = time.perf_counter() - t0

    # ---- Ensemble: non-negative least squares on validation -----------------
    from scipy.optimize import nnls

    names = ["Ridge", "LightGBM", "MLP", "CNN1D", "LSTM", "Transformer"]
    Pva = np.stack([val_z[n] for n in names], axis=1)
    w, _ = nnls(Pva, yva)
    if w.sum() == 0:
        w = np.ones(len(names)) / len(names)
    preds_z["Ensemble"] = np.stack([preds_z[n] for n in names], axis=1) @ w
    preds_ppm["Ensemble"] = to_ppm(preds_z["Ensemble"], sl_test)
    info["ensemble_weights"] = {n: float(x) for n, x in zip(names, w)}

    # ---- Metrics -----------------------------------------------------------
    results = {}
    for name, p in preds_ppm.items():
        results[name] = metrics(yte_ppm, p)
    base_rmse = results["Persistence"]["RMSE"]
    for name in results:
        results[name]["RMSE_reduction_vs_persistence_%"] = 100 * (base_rmse - results[name]["RMSE"]) / base_rmse

    # ---- conformal-style interval for the ensemble ---------------------------
    # residuals on the validation set (in ppm), symmetric 95% interval
    Pva_ppm = to_ppm(Pva @ w, sl_val)
    res_val = np.abs(yraw[sl_val] - Pva_ppm)
    q95 = float(np.quantile(res_val, 0.95))
    cover = float(np.mean(np.abs(yte_ppm - preds_ppm["Ensemble"]) <= q95))
    info["interval_95_halfwidth_ppm"] = q95
    info["interval_95_test_coverage"] = cover

    print("\n[task3] test metrics")
    for n, m in results.items():
        print(f"  {n:12s} RMSE={m['RMSE']:.4f} MAE={m['MAE']:.4f} R2={m['R2']:.5f} MAPE={m['MAPE']:.4f}% red={m['RMSE_reduction_vs_persistence_%']:.1f}%")
    print("[task3] ablation:", abl_ridge, abl_lgb, abl_lstm)
    print("[task3] ensemble weights:", info["ensemble_weights"])
    print(f"[task3] timings: { {k: round(v,1) for k,v in timings.items()} }")

    save_json({"data": info, "test_metrics": results, "ablation_co2_only": {**abl_ridge, **abl_lgb, **abl_lstm},
               "timings_sec": timings, "eda": eda}, out / "metrics.json")

    # ---- Predictions dump ---------------------------------------------------
    np.savez_compressed(out / "test_predictions.npz", y_true=yte_ppm,
                        **{f"pred_{k}": v.astype(np.float32) for k, v in preds_ppm.items()})

    # ======================================================================
    # Figures
    # ======================================================================
    # Fig 1: series overview (train/val/test shading) + CO2 distribution
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    d = df.index
    ax.plot(d, df["CO2 (ppm)"], lw=0.5, color="#1f4e79")
    for (a, b), c, lab in [((info["train_period"][0], info["train_period"][1]), "#d9e8f5", "Train"),
                           ((info["val_period"][0], info["val_period"][1]), "#ffe9b3", "Val"),
                           ((info["test_period"][0], info["test_period"][1]), "#f6c6c6", "Test")]:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, alpha=0.55, lw=0, label=lab)
    ax.set_title("(a) CO2 concentration and chronological split")
    ax.set_ylabel("CO2 (ppm)")
    ax.legend(ncol=3, loc="upper left", fontsize=7)
    ax = axes[1]
    ax.hist(df["CO2 (ppm)"], bins=60, color="#4c72b0", edgecolor="white", lw=0.3)
    ax.set_title("(b) Distribution of CO2")
    ax.set_xlabel("CO2 (ppm)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(figd / "fig_series_overview.png")
    plt.close(fig)

    # Fig 2: correlation heat-map of indicators (Pearson)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    corr = df.corr()
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    short = [c.split(" (")[0] for c in corr.columns]
    ax.set_xticks(range(len(short)), short, rotation=90, fontsize=7)
    ax.set_yticks(range(len(short)), short, fontsize=7)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pearson r")
    ax.set_title("Correlation matrix of the 21 indicators")
    fig.tight_layout()
    fig.savefig(figd / "fig_corr_heatmap.png")
    plt.close(fig)

    # Fig 3: test-set zoom (one week) true vs predictions
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    t_test = df.index[idx[n_train + n_val :] + WINDOW]
    k0, k1 = 0, 7 * 144          # first week of the test period
    ax.plot(t_test[k0:k1], yte_ppm[k0:k1], color="black", lw=1.3, label="Ground truth")
    for n, c in [("Persistence", "#999999"), ("Ridge", "#8c564b"), ("LightGBM", "#2ca02c"), ("LSTM", "#d62728"), ("Ensemble", "#1f77b4")]:
        ax.plot(t_test[k0:k1], preds_ppm[n][k0:k1], lw=0.9, color=c, alpha=0.9, label=n)
    ax.set_ylabel("CO2 (ppm)")
    ax.set_title("Test period (first week): ground truth vs. one-step-ahead predictions")
    ax.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(figd / "fig_test_zoom.png")
    plt.close(fig)

    # Fig 4: predicted vs actual + residuals
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    ax = axes[0]
    p = preds_ppm["Ensemble"]
    ax.scatter(yte_ppm, p, s=2, alpha=0.25, color="#1f77b4", lw=0)
    lim = [min(yte_ppm.min(), p.min()), max(yte_ppm.max(), p.max())]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("Actual CO2 (ppm)")
    ax.set_ylabel("Predicted CO2 (ppm)")
    ax.set_title("(a) Ensemble: predicted vs. actual")
    ax = axes[1]
    res = p - yte_ppm
    ax.hist(res, bins=80, color="#4c72b0", edgecolor="white", lw=0.2)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Residual (ppm)")
    ax.set_ylabel("Frequency")
    ax.set_title("(b) Residual distribution")
    fig.tight_layout()
    fig.savefig(figd / "fig_pred_vs_actual.png")
    plt.close(fig)

    # Fig 5: model comparison bar chart + training curves
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    order = ["Persistence", "Ridge", "LightGBM", "MLP", "CNN1D", "LSTM", "Transformer", "Ensemble"]
    vals = [results[n]["RMSE"] for n in order]
    bars = ax.bar(range(len(order)), vals, color=["#999999"] + ["#4c72b0"] * 6 + ["#c44e52"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(order)), order, rotation=25, ha="right")
    ax.set_ylabel("Test RMSE (ppm)")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("(a) Test RMSE of all methods")
    ax = axes[1]
    for n in ["MLP", "CNN1D", "LSTM", "Transformer"]:
        ax.plot(np.arange(1, len(training_curves[n]) + 1), np.sqrt(training_curves[n]), label=n, lw=1.0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation RMSE (standardised)")
    ax.set_yscale("log")
    ax.set_title("(b) Early-stopping curves")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figd / "fig_model_comparison.png")
    plt.close(fig)

    # Fig 6: LightGBM gain importance (top 15) + error by hour-of-day
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    top = imp.head(15)[::-1]
    ax.barh(range(len(top)), top.values, color="#55a868")
    ax.set_yticks(range(len(top)), top.index, fontsize=7)
    ax.set_xlabel("Gain importance")
    ax.set_title("(a) LightGBM top-15 features")
    ax = axes[1]
    hours = t_test.hour.values
    df_err = pd.DataFrame({"hour": hours, "abs_err_ens": np.abs(preds_ppm["Ensemble"] - yte_ppm),
                           "abs_err_pers": np.abs(preds_ppm["Persistence"] - yte_ppm),
                           "abs_err_ridge": np.abs(preds_ppm["Ridge"] - yte_ppm)})
    g = df_err.groupby("hour").mean()
    ax.plot(g.index, g["abs_err_pers"], "--", color="#999999", label="Persistence")
    ax.plot(g.index, g["abs_err_ridge"], color="#8c564b", label="Ridge")
    ax.plot(g.index, g["abs_err_ens"], color="#1f77b4", label="Ensemble")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("MAE (ppm)")
    ax.set_title("(b) Absolute error by hour of day (test)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figd / "fig_importance_and_error.png")
    plt.close(fig)

    print("[task3] done; figures ->", figd)


if __name__ == "__main__":
    main()