# Frozen Task A2 model

Copy the 30 files of `frozen_A2` here (`model/frozen_A2/`): five feature scalers, the PCA–ridge scaler, PCA and ridge,
the LLM ridge, 20 attention networks (`attn_seed0.pt` … `attn_seed19.pt`) and `manifest.json` (ensemble weights, input
dimensions, settings). The files hold fitted parameters only (feature means and variances, components, coefficients,
network weights). No predictions are included; the setup cell of `notebooks/analysis.ipynb` checks the model against
the paper's ADReSSo test result instead.
