"""Synthetic checks of the standalone training recipe and the command-line scripts (no data needed)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mmse_xcohort.train import FOUR_GROUPS, GROUPS, Settings, TrainedModel, fit

QUICK = Settings(epochs=30, patience=10, n_seeds=2, n_oof_seeds=1, pca_n=5)
DIMS = {"hub": 40, "w2v": 40, "llm": 12, "lin": 31, "pau": 20}
ROOT = Path(__file__).resolve().parents[1]


def data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(10, 31, n).astype(np.float32)
    X = {k: (rng.normal(size=(n, d)) + 0.5 * ((y - 22) / 6)[:, None]).astype(np.float32) for k, d in DIMS.items()}
    return X, y


def test_fit_predict_save_load(tmp_path):
    X, y = data()
    m = fit(X, y, settings=QUICK, device="cpu", verbose=False)
    assert m.use == FOUR_GROUPS and len(m.nets) == 2 and abs(sum(m.weights) - 1) < 1e-9
    p = m.predict(X)
    assert p.shape == (40,) and np.isfinite(p).all()
    m.save(tmp_path)
    assert np.allclose(TrainedModel.load(tmp_path, device="cpu").predict(X), p, atol=1e-4)


def test_selection_uses_training_data_only():
    X, y = data()
    a = fit(X, y, settings=QUICK, device="cpu", verbose=False)
    b = fit(X, y, settings=QUICK, device="cpu", verbose=False)
    Xo, _ = data(seed=9)
    assert a.weights == b.weights and np.allclose(a.predict(Xo), b.predict(Xo), atol=1e-5)   # deterministic


def test_group_options():
    X, y = data()
    five = fit(X, y, use=GROUPS, settings=QUICK, device="cpu", verbose=False)
    assert five.use == GROUPS
    no_llm = fit(X, y, use=("hub", "pau"), settings=QUICK, device="cpu", verbose=False)
    assert no_llm.legs == ("attn", "ridge") and no_llm.llm_ridge is None
    paper = fit(X, y, settings=QUICK, device="cpu", fold_scalers=False, verbose=False)
    assert paper.info["fold_scalers"] is False and five.info["fold_scalers"] is True     # default: refit per fold


def test_participant_grouped_folds():
    X, y = data(n=45)
    part = np.repeat(np.arange(15), 3)                    # 15 participants, 3 recordings each
    m = fit(X, y, settings=QUICK, device="cpu", groups=part, verbose=False)
    assert m.info["grouped"] and m.info["n_participants"] == 15
    one_each = fit(X, y, settings=QUICK, device="cpu", groups=np.arange(45), verbose=False)
    plain = fit(X, y, settings=QUICK, device="cpu", verbose=False)
    assert one_each.info["llm_alpha"] == plain.info["llm_alpha"]   # one recording per participant: same LOO


def test_command_line_scripts(tmp_path):
    X, y = data()
    ids = np.array([f"r{i}" for i in range(len(y))])
    np.savez(tmp_path / "f.npz", ids=ids, **{k: X[k] for k in FOUR_GROUPS})
    pd.DataFrame({"id": ids, "mmse": y}).to_csv(tmp_path / "lab.csv", index=False)
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    pd.DataFrame({"id": ids, "mmse": y, "participant": [f"p{i // 2}" for i in range(len(y))]}).to_csv(
        tmp_path / "lab.csv", index=False)
    run("scripts/train_model.py", "--features", str(tmp_path / "f.npz"), "--labels", str(tmp_path / "lab.csv"),
        "--out", str(tmp_path / "model"), "--quick", "--participant-column", "participant")
    out = run("scripts/predict.py", "--model", str(tmp_path / "model"), "--features", str(tmp_path / "f.npz"),
              "--labels", str(tmp_path / "lab.csv"), "--out", str(tmp_path / "p.csv"))
    assert "RMSE=" in out and len(pd.read_csv(tmp_path / "p.csv")) == len(y)
