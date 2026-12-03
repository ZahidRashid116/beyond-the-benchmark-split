"""Train the Task A2 ensemble on extracted features (Algorithm 1 of the paper).

    python scripts/train_model.py --features features/train.npz --labels train_labels.csv --out my_model

``train_labels.csv`` needs the columns ``id`` and ``mmse``; rows are matched to the features by ID.
If participants contribute several recordings, add a ``participant`` column and pass
``--participant-column participant`` so that validation folds keep each participant together.
Group scalers are refitted inside every validation fold; ``--paper-scalers`` fits them once on the
training set instead, as in the paper.
By default the four groups that ``extract_features.py`` produces are used (HuBERT, wav2vec2, LLM
ratings, pause features). Only the training features and labels are read, so no evaluation cohort
can influence any choice. About 5-10 minutes on one GPU for 166 recordings.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mmse_xcohort.train import FOUR_GROUPS, Settings, fit  # noqa: E402


def load(features, labels=None):
    z = np.load(features, allow_pickle=False)
    ids = z["ids"].astype(str)
    feats = {k: z[k] for k in z.files if k not in ("ids", "llm_ok", "n_words")}
    if labels is None:
        return ids, feats, None
    lab = pd.read_csv(labels, dtype={"id": str}).set_index("id")
    missing = [i for i in ids if i not in lab.index]
    assert not missing, f"{len(missing)} recordings have no label, e.g. {missing[:3]}"
    return ids, feats, lab.loc[ids, "mmse"].to_numpy(np.float32)


def participants(labels, ids, column):
    lab = pd.read_csv(labels, dtype={"id": str, column: str}).set_index("id")
    return lab.loc[ids, column].to_numpy(str)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True, help="folder for the trained model")
    ap.add_argument("--feature-groups", default=",".join(FOUR_GROUPS), help="comma-separated, from hub,w2v,llm,lin,pau")
    ap.add_argument("--paper-scalers", action="store_true",
                    help="fit group scalers once on the training set, as in the paper (default: inside every fold)")
    ap.add_argument("--participant-column", default=None, help="labels column with participant IDs for grouped folds")
    ap.add_argument("--quick", action="store_true", help="reduced settings for a smoke test (not the paper's recipe)")
    a = ap.parse_args()
    ids, feats, y = load(a.features, a.labels)
    grp = participants(a.labels, ids, a.participant_column) if a.participant_column else None
    settings = Settings(epochs=50, n_seeds=2, n_oof_seeds=1, pca_n=10) if a.quick else Settings()
    model = fit(feats, y, use=tuple(a.feature_groups.split(",")), settings=settings, fold_scalers=not a.paper_scalers, groups=grp)
    model.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
