"""End-to-end demo on synthetic features: no data, no GPU, about a minute.

    python scripts/demo_synthetic.py

Generates random "recordings" whose features carry a weak MMSE signal, audits a second synthetic
corpus for planted duplicates, trains the four-group ensemble with reduced settings, and evaluates it
on held-out synthetic recordings. The numbers mean nothing clinically; the demo shows how the pieces fit.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mmse_xcohort.metrics import metrics  # noqa: E402
from mmse_xcohort.overlap_audit import recording_audit, standardize  # noqa: E402
from mmse_xcohort.train import Settings, fit  # noqa: E402

DIMS = {"hub": 256, "w2v": 256, "llm": 12, "pau": 20}     # real model: 4,096 / 4,096 / 12 / 20
WORDS = "boy girl cookie jar stool mother sink water dishes window curtains falling reaching kitchen".split()


def synthetic(n, rng, direction):
    y = rng.integers(8, 31, n).astype(np.float32)
    z = (y - 22) / 6
    feats = {k: (rng.normal(size=(n, d)) + 0.08 * z[:, None] * direction[k]).astype(np.float32)
             for k, d in DIMS.items()}
    texts = [" ".join(rng.choice(WORDS, 50)) for _ in range(n)]
    return feats, y, texts


def main():
    rng = np.random.default_rng(0)
    direction = {k: rng.normal(size=d) for k, d in DIMS.items()}     # how MMSE shows in each feature group
    Xtr, ytr, ttr = synthetic(120, rng, direction)
    Xte, yte, tte = synthetic(60, rng, direction)

    # 1. overlap audit: plant five training recordings in the "external" set and find them again
    for k, j in enumerate([3, 17, 40, 77, 101]):
        tte[k], Xte["hub"][k] = ttr[j], Xtr["hub"][j] + 0.05 * rng.normal(size=DIMS["hub"])
    src = standardize(Xte["hub"], Xtr["hub"])
    bm = standardize(Xtr["hub"], Xtr["hub"])
    # random synthetic vectors have no meaningful "different speakers" reference, so the demo fixes the
    # threshold at the paper's value; on real data leave cosine_threshold out and let the data set it
    table, th = recording_audit([f"ext{i}" for i in range(60)], tte, src, None,
                                [f"tr{i}" for i in range(120)], ["train"] * 120, ttr, bm, None, cosine_threshold=0.898)
    print(f"audit: {int(table.duplicate.sum())} duplicates found (5 planted), cosine threshold {th['cosine_reference']:.3f}")
    keep = ~table.duplicate.to_numpy()

    # 2. train on the training set only, with reduced settings for speed
    model = fit(Xtr, ytr, settings=Settings(epochs=200, patience=30, n_seeds=3, n_oof_seeds=1, pca_n=20), device="cpu")

    # 3. evaluate on the external set without the detected duplicates
    p = model.predict(Xte)
    m = metrics(yte[keep], p[keep], n_boot=2000)
    print(f"external set without duplicates: n={m['n']}  RMSE={m['rmse']:.2f}  r={m['r']:.2f} "
          f"[{m['r_ci'][0]:.2f}, {m['r_ci'][1]:.2f}]")


if __name__ == "__main__":
    main()
