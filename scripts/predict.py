"""Apply a model trained with train_model.py to extracted features; nothing is refitted.

    python scripts/predict.py --model my_model --features features/test.npz --out predictions.csv
    python scripts/predict.py --model my_model --features features/test.npz --labels test_labels.csv

With ``--labels`` (columns id, mmse) it also prints RMSE, MAE, R2, r and rho with bootstrap intervals.
The predictions file holds one value per recording: keep it with the data, not in this repository.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mmse_xcohort.metrics import metrics  # noqa: E402
from mmse_xcohort.train import TrainedModel  # noqa: E402
from train_model import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", default=None, help="CSV with columns id, prediction")
    a = ap.parse_args()
    model = TrainedModel.load(a.model)
    ids, feats, y = load(a.features, a.labels)
    p = model.predict(feats)
    if a.out:
        pd.DataFrame({"id": ids, "prediction": p}).to_csv(a.out, index=False)
        print("saved", a.out)
    if y is not None:
        m = metrics(y, p)
        print(f"n={m['n']}  RMSE={m['rmse']:.3f} [{m['rmse_ci'][0]:.2f}, {m['rmse_ci'][1]:.2f}]  MAE={m['mae']:.3f}  "
              f"R2={m['r2']:.3f}  r={m['r']:.3f} [{m['r_ci'][0]:.2f}, {m['r_ci'][1]:.2f}]  rho={m['rho']:.3f}")


if __name__ == "__main__":
    main()
