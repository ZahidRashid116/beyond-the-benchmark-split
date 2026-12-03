"""Frozen Task A2 ensemble: attention fusion (20 seeds), PCA-ridge and LLM ridge.

The stored model in ``model/frozen_A2`` is applied with transforms only; nothing is refitted.
Inputs per recording:
    hub  HuBERT-large, mean-pooled layers 6, 12, 18, 24 (4,096)
    w2v  wav2vec2-large, mean-pooled last four layers, first 50 s (4,096)
    llm  12 LLM ratings (Llama 3.1 8B, prompt in features.LLM_PROMPT)
    lin  31 linguistic features (external cohorts: use ``training_mean_linguistic``)
    pau  20 pause features
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class ModalityProjector(nn.Module):
    def __init__(s, i, o, p=0.5):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.ReLU(), nn.Dropout(p))

    def forward(s, x):
        return s.net(x)


class AttentionFusionNet(nn.Module):
    def __init__(s, dims, D=128, p=0.5):
        super().__init__()
        s.projs = nn.ModuleList([ModalityProjector(d, D, p) for d in dims])
        s.attn = nn.Sequential(nn.Linear(D, 64), nn.Tanh(), nn.Linear(64, 1))
        s.reg = nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Dropout(p), nn.Linear(64, 1))

    def forward(s, mods):
        Z = torch.stack([p(m) for p, m in zip(s.projs, mods)], dim=1)
        a = torch.softmax(s.attn(Z), dim=1)
        z = (a * Z).sum(1)
        return s.reg(z).squeeze(1), a.squeeze(2)


class FrozenModel:
    """Load once, then call ``predict``. Reproduces the paper's ADReSSo test RMSE 4.398."""

    SCALERS = ["sc_hub", "sc_w2v", "sc_llm", "sc_lin", "sc_pau"]

    def __init__(self, model_dir="model/frozen_A2", device=None):
        d = Path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.manifest = json.load(open(d / "manifest.json"))
        load = lambda n: pickle.load(open(d / f"{n}.pkl", "rb"))
        self.sc = {n: load(n) for n in self.SCALERS}
        self.sc_ridge, self.pca_ridge = load("sc_ridge"), load("pca_ridge")
        self.ridge, self.llm_ridge = load("ridge"), load("llm_ridge")
        self.nets = []
        for i in range(self.manifest["n_attn_seeds"]):
            net = AttentionFusionNet(self.manifest["dims"]).to(self.device)
            net.load_state_dict(torch.load(d / f"attn_seed{i}.pt", map_location=self.device, weights_only=True))
            net.eval()
            self.nets.append(net)

    def training_mean_linguistic(self, n):
        """Linguistic block used for external cohorts: the ADReSSo training mean."""
        return np.tile(self.sc["sc_lin"].mean_, (n, 1)).astype(np.float32)

    def predict(self, hub, w2v, llm, lin, pau, return_parts=False):
        f32 = lambda name, x: self.sc[name].transform(x).astype(np.float32)
        hn, wn, ln = f32("sc_hub", hub), f32("sc_w2v", w2v), f32("sc_llm", llm)
        gn, pn = f32("sc_lin", lin), f32("sc_pau", pau)
        Xr = self.sc_ridge.transform(np.hstack([hn, wn, ln]).astype(np.float32))
        p_ridge = self.ridge.predict(self.pca_ridge.transform(Xr))
        p_llm = self.llm_ridge.predict(ln)
        to_t = lambda a: torch.FloatTensor(np.asarray(a, np.float32)).to(self.device)
        mods = [to_t(x) for x in (hn, wn, ln, gn, pn)]
        preds, atts = [], []
        with torch.no_grad():
            for net in self.nets:
                p, a = net(mods)
                preds.append(p.cpu().numpy())
                atts.append(a.cpu().numpy())
        p_attn = np.mean(preds, 0)
        w1, w2, w3 = self.manifest["weights"]
        ens = w1 * p_attn + w2 * p_ridge + w3 * p_llm
        if return_parts:
            return ens, dict(attn=p_attn, ridge=p_ridge, llm=p_llm, attention=np.mean(atts, 0))
        return ens
