"""Regression metrics with bootstrap intervals (Section V-C) and the MSE decomposition."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(y, p, n_boot=10000, seed=42, groups=None, min_unique=3):
    """RMSE, MAE, R2, Pearson r and Spearman rho with 95% percentile bootstrap intervals.

    By default every row is resampled independently, which is a participant-level bootstrap when each
    participant contributes one recording (as in every evaluation set of the paper). If participants
    contribute several recordings, pass their IDs as ``groups``: whole participants are then resampled.

    Resamples with fewer than ``min_unique`` distinct MMSE values are skipped, because a correlation is
    undefined or meaningless on them; ``n_boot_used`` reports how many were kept. Intervals are NaN when
    fewer than 100 resamples remain.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = dict(n=int(len(y)), rmse=float(np.sqrt(mean_squared_error(y, p))), mae=float(mean_absolute_error(y, p)),
             r2=float(r2_score(y, p)), r=float(pearsonr(y, p)[0]), rho=float(spearmanr(y, p)[0]),
             null_rmse=float(np.sqrt(np.mean((y - y.mean()) ** 2))))
    if groups is None:
        units = [np.array([i]) for i in range(len(y))]
    else:
        g = np.asarray(groups)
        units = [np.where(g == u)[0] for u in np.unique(g)]
        m["n_groups"] = len(units)
    rng = np.random.default_rng(seed)
    br, bp = [], []
    for _ in range(n_boot):
        i = np.concatenate([units[k] for k in rng.integers(0, len(units), len(units))])
        if len(np.unique(y[i])) < min_unique or np.std(p[i]) == 0:
            continue
        br.append(np.sqrt(np.mean((y[i] - p[i]) ** 2)))
        bp.append(pearsonr(y[i], p[i])[0])
    m["n_boot_used"] = len(br)
    ok = len(br) >= 100
    pct = lambda v, q: float(np.percentile(v, q)) if ok else float("nan")
    m["rmse_ci"] = [pct(br, 2.5), pct(br, 97.5)]
    m["r_ci"] = [pct(bp, 2.5), pct(bp, 97.5)]
    return m


def mse_decomposition(y, p):
    """Offset, scale and residual terms of the MSE (Section V-C); they sum to the MSE."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    mu, mh, s, sh = y.mean(), p.mean(), y.std(), p.std()
    r = pearsonr(y, p)[0]
    return dict(offset=(mh - mu) ** 2, scale=(sh - r * s) ** 2, residual=(1 - r ** 2) * s ** 2,
                compression_slope=r * sh / s, calibration_slope=r * s / sh)
