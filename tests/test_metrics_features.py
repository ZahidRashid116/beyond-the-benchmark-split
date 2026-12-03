"""Metrics and pause features on small hand-made inputs (no data needed)."""
import numpy as np

from mmse_xcohort.features import pause_features
from mmse_xcohort.metrics import metrics, mse_decomposition


def test_metrics_default_matches_row_bootstrap():
    rng = np.random.default_rng(0)
    y = rng.integers(10, 31, 50).astype(float)
    p = y + rng.normal(0, 3, 50)
    a = metrics(y, p, n_boot=500)
    b = metrics(y, p, n_boot=500, groups=np.arange(50))       # one recording per participant: same draws
    assert a["rmse_ci"] == b["rmse_ci"] and a["n_boot_used"] == 500
    d = mse_decomposition(y, p)
    assert np.isclose(d["offset"] + d["scale"] + d["residual"], np.mean((y - p) ** 2))


def test_grouped_bootstrap_and_degenerate_samples():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(20), 3)                              # 20 participants, 3 visits each
    y = np.repeat(rng.integers(10, 31, 20), 3).astype(float)
    p = y + rng.normal(0, 2, 60)
    m = metrics(y, p, n_boot=500, groups=g)
    assert m["n_groups"] == 20 and m["rmse_ci"][0] < m["rmse"] < m["rmse_ci"][1]
    tiny = metrics([20, 20, 21, 30], [21, 22, 20, 28], n_boot=200)   # most resamples have < 3 MMSE values
    assert tiny["n_boot_used"] < 200


def test_pause_features():
    words = [dict(word=w, start=s, end=s + 0.3, prob=0.9) for w, s in
             [("the", 0.0), ("boy", 0.35), ("boy", 1.0), ("is", 3.0), ("on", 3.4)]]
    f = pause_features(words, audio_dur=5.0)
    assert f.shape == (20,) and f[2] == 1 and f[19] == 1          # one long gap, one repetition
    assert f[6] == f[2]                                           # span < 1 min: rate equals count
    assert np.all(pause_features(words[:1], 5.0) == 0)
