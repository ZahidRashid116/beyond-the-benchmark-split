"""Task A2 training recipe (Algorithm 1 of the paper) as a standalone function.

``fit`` trains the ensemble from feature arrays alone: no file layout, no notebook state. With the
default four groups (HuBERT, wav2vec2, LLM ratings, pause features) every input can be produced from
audio with ``features.py``, so this is the model to use when extracting features from scratch.
The paper's frozen model also used a 31-dimensional linguistic group (``lin``); pass
``use=GROUPS`` to include it.

Steps, as in the paper:
  1. one StandardScaler per feature group, fitted on the training recordings (no labels involved);
  2. PCA-ridge branch on HuBERT + wav2vec2 + LLM (re-standardized, 50 components, alpha 100);
  3. LLM-ridge branch, alpha chosen by leave-one-out;
  4. attention-fusion network, 20 seeds averaged;
  5. ensemble weights by grid search on out-of-fold predictions (5-fold attention with 5 seeds per
     fold, leave-one-out ridge branches).

Two options make the validation folds stricter than in the paper, and the first is on by default:
  ``fold_scalers=True``  refits the group scalers inside every validation fold of steps 3 and 5. The
                         paper fitted them once on the training partition; ``fold_scalers=False``
                         reproduces that (and the notebook's ``fit_A2``) exactly. On the paper's data the
                         two settings differ by at most 0.009 in r on every evaluation set.
  ``groups``             participant IDs, one per training recording. Validation folds then keep all
                         recordings of a participant together (GroupKFold, leave-one-participant-out).
                         Use it whenever a participant can contribute more than one recording.
"""
import json
import pickle
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, LeaveOneOut
from sklearn.preprocessing import StandardScaler

from .model import AttentionFusionNet

GROUPS = ("hub", "w2v", "llm", "lin", "pau")
FOUR_GROUPS = ("hub", "w2v", "llm", "pau")
RIDGE_GROUPS = ("hub", "w2v", "llm")


@dataclass
class Settings:
    pca_n: int = 50
    ridge_alpha: float = 100.0
    llm_alphas: tuple = (0.01, 0.1, 1, 10, 50, 100, 500, 1000)
    n_seeds: int = 20              # attention networks in the final model
    n_oof_seeds: int = 5           # attention networks per out-of-fold split
    n_folds: int = 5
    epochs: int = 2000
    patience: int = 150
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    extra: dict = field(default_factory=dict)


def _train_net(seed, dims, mods, y, s, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = AttentionFusionNet(dims).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=s.lr, weight_decay=s.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s.epochs)
    best, wait, state = 1e9, 0, None
    for _ in range(s.epochs):
        net.train()
        opt.zero_grad()
        pred, _ = net(mods)
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        opt.step()
        sch.step()
        if loss.item() < best - 1e-5:
            best, wait, state = loss.item(), 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
        if wait >= s.patience:
            break
    net.load_state_dict(state)
    net.eval()
    return net


def _weight_grid(legs):
    """Candidate ensemble weights (steps of 0.05), as (weights used for scoring, rounded weights)."""
    if len(legs) == 3:
        for w1 in np.arange(0.20, 0.71, 0.05):
            for w2 in np.arange(0.15, 0.61, 0.05):
                w3 = round(1 - w1 - w2, 3)
                if 0.05 <= w3 <= 0.40:
                    yield (w1, w2, w3), (round(w1, 2), round(w2, 2), round(w3, 2))
    elif len(legs) == 2:
        for w1 in np.arange(0.05, 0.96, 0.05):
            yield (w1, 1 - w1), (round(w1, 2), round(1 - w1, 2))
    else:
        yield (1.0,), (1.0,)


class TrainedModel:
    """Fitted ensemble. ``predict`` applies it with transforms only."""

    def __init__(self, use, scalers, nets, weights, legs, ridge=None, llm_ridge=None, info=None, device="cpu"):
        self.use, self.scalers, self.nets = tuple(use), scalers, nets
        self.weights, self.legs = tuple(float(w) for w in weights), tuple(legs)
        self.ridge, self.llm_ridge = ridge, llm_ridge          # ridge = (scaler, pca, model)
        self.info, self.device = info or {}, device

    def _t(self, a):
        return torch.FloatTensor(np.asarray(a, np.float32)).to(self.device)

    def predict(self, features, return_parts=False):
        x = {k: self.scalers[k].transform(np.asarray(features[k])).astype(np.float32) for k in self.use}
        parts = {}
        with torch.no_grad():
            outs = [net([self._t(x[k]) for k in self.use]) for net in self.nets]
        parts["attn"] = np.mean([o[0].cpu().numpy() for o in outs], 0)
        if self.ridge is not None:
            sc, pca, rdg = self.ridge
            parts["ridge"] = rdg.predict(pca.transform(sc.transform(np.hstack([x[k] for k in RIDGE_GROUPS if k in self.use]))))
        if self.llm_ridge is not None:
            parts["llm"] = self.llm_ridge.predict(x["llm"])
        ens = sum(w * np.asarray(parts[l], np.float64) for w, l in zip(self.weights, self.legs))
        if return_parts:
            parts["attention"] = np.mean([o[1].cpu().numpy() for o in outs], 0)
            return ens, parts
        return ens

    def save(self, folder):
        d = Path(folder)
        d.mkdir(parents=True, exist_ok=True)
        pickle.dump(dict(scalers=self.scalers, ridge=self.ridge, llm_ridge=self.llm_ridge), open(d / "sklearn.pkl", "wb"))
        for i, net in enumerate(self.nets):
            torch.save(net.state_dict(), d / f"attn_seed{i}.pt")
        dims = [int(self.scalers[k].mean_.shape[0]) for k in self.use]
        json.dump(dict(use=list(self.use), dims=dims, weights=list(self.weights), legs=list(self.legs),
                       n_attn_seeds=len(self.nets), info=self.info), open(d / "manifest.json", "w"), indent=2)

    @classmethod
    def load(cls, folder, device=None):
        d = Path(folder)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        man = json.load(open(d / "manifest.json"))
        sk = pickle.load(open(d / "sklearn.pkl", "rb"))
        nets = []
        for i in range(man["n_attn_seeds"]):
            net = AttentionFusionNet(man["dims"]).to(device)
            net.load_state_dict(torch.load(d / f"attn_seed{i}.pt", map_location=device, weights_only=True))
            net.eval()
            nets.append(net)
        return cls(man["use"], sk["scalers"], nets, man["weights"], man["legs"], sk["ridge"], sk["llm_ridge"],
                   man.get("info"), device)


def fit(features, y, use=FOUR_GROUPS, settings=None, device=None, fold_scalers=True, groups=None, verbose=True):
    """Train the ensemble on ``features`` (dict of arrays, one row per training recording) and MMSE ``y``.

    Nothing outside ``features``, ``y`` and ``groups`` is used, so evaluation cohorts cannot influence
    any choice. See the module docstring for ``fold_scalers`` and ``groups``.
    """
    s = settings or Settings()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    random.seed(s.seed)
    np.random.seed(s.seed)
    torch.manual_seed(s.seed)
    use = tuple(k for k in GROUPS if k in use)
    raw = {k: np.asarray(features[k]) for k in use}
    y = np.asarray(y, np.float32)
    n = len(y)
    assert all(len(v) == n for v in raw.values()), "every feature group needs one row per label"
    if groups is not None:
        groups = np.asarray(groups)
        assert len(groups) == n, "groups needs one participant ID per training recording"
        n_part = len(np.unique(groups))
        assert n_part >= s.n_folds, f"only {n_part} participants for {s.n_folds} folds"
        one_out = lambda X: LeaveOneGroupOut().split(X, groups=groups)
        k_fold = lambda X: GroupKFold(n_splits=s.n_folds).split(X, groups=groups)
    else:
        one_out = LeaveOneOut().split
        k_fold = KFold(n_splits=s.n_folds, shuffle=True, random_state=s.seed).split
    to_t = lambda a: torch.FloatTensor(np.asarray(a, np.float32)).to(device)

    sc = {k: StandardScaler().fit(raw[k]) for k in use}
    tr = {k: sc[k].transform(raw[k]).astype(np.float32) for k in use}
    r_in = [k for k in RIDGE_GROUPS if k in use]
    has_ridge, has_llm = bool(r_in), "llm" in use

    def fold_view(k, ti, vi):
        if not fold_scalers:
            return tr[k][ti], tr[k][vi]
        f = StandardScaler().fit(raw[k][ti])
        return f.transform(raw[k][ti]).astype(np.float32), f.transform(raw[k][vi]).astype(np.float32)

    def llm_loo(alpha):
        p = np.zeros(n)
        for ti, vi in one_out(tr["llm"]):
            a, b = fold_view("llm", ti, vi)
            p[vi] = Ridge(alpha=alpha).fit(a, y[ti]).predict(b)
        return p

    ridge = llm_ridge = best_a = None
    if has_ridge:
        Xr = np.hstack([tr[k] for k in r_in])
        sc_r = StandardScaler().fit(Xr)
        pca_r = PCA(n_components=s.pca_n, random_state=s.seed).fit(sc_r.transform(Xr))
        ridge = (sc_r, pca_r, Ridge(alpha=s.ridge_alpha).fit(pca_r.transform(sc_r.transform(Xr)), y))
    if has_llm:
        best_a = min(s.llm_alphas, key=lambda a: np.sqrt(np.mean((llm_loo(a) - y) ** 2)))
        llm_ridge = Ridge(alpha=best_a).fit(tr["llm"], y)
    dims = [tr[k].shape[1] for k in use]
    nets = [_train_net(i, dims, [to_t(tr[k]) for k in use], to_t(y), s, device) for i in range(s.n_seeds)]

    oof = {"attn": np.zeros(n)}
    for ti, vi in k_fold(tr[use[0]]):
        fv = [fold_view(k, ti, vi) for k in use]
        m_tr, m_va = [to_t(a) for a, _ in fv], [to_t(b) for _, b in fv]
        fp = []
        for i in range(s.n_oof_seeds):
            net = _train_net(i, dims, m_tr, to_t(y[ti]), s, device)
            with torch.no_grad():
                fp.append(net(m_va)[0].cpu().numpy())
        oof["attn"][vi] = np.mean(fp, 0)
    if has_ridge:                          # refits its own scaler and PCA in every fold
        oof["ridge"] = np.zeros(n)
        for ti, vi in one_out(Xr):
            f = StandardScaler().fit(Xr[ti])
            p = PCA(n_components=s.pca_n, random_state=s.seed).fit(f.transform(Xr[ti]))
            oof["ridge"][vi] = Ridge(alpha=s.ridge_alpha).fit(p.transform(f.transform(Xr[ti])), y[ti]) \
                .predict(p.transform(f.transform(Xr[vi])))
    if has_llm:
        oof["llm"] = llm_loo(best_a)

    legs = [l for l in ("attn", "ridge", "llm") if l in oof]
    cv = lambda w: float(np.sqrt(np.mean((sum(wi * oof[l] for wi, l in zip(w, legs)) - y) ** 2)))
    raw_w, weights = min(_weight_grid(legs), key=lambda w: cv(w[0]))
    weights = tuple(float(w) for w in weights)
    info = dict(n_train=n, oof_rmse=cv(raw_w), llm_alpha=best_a, fold_scalers=bool(fold_scalers),
                grouped=groups is not None, n_participants=int(len(np.unique(groups))) if groups is not None else None,
                settings=asdict(s), minutes=(time.time() - t0) / 60)
    if verbose:
        print(f"trained on {n} recordings, feature groups {use}: weights {weights}, LLM alpha {best_a}, "
              f"out-of-fold RMSE {info['oof_rmse']:.3f} ({info['minutes']:.1f} min)")
    return TrainedModel(use, sc, nets, weights, legs, ridge, llm_ridge, info, device)
