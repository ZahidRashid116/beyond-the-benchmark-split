# Aggregate results

Result files behind the tables and figures, as written by `notebooks/analysis.ipynb`. They contain metrics, intervals
and per-fold or per-candidate scores, but no per-participant values and no identifiers. `docs/TABLE_MAP.md` lists which
file belongs to which table. The `A2_refit_*.json` files were passed through `scripts/sanitize_refit_json.py`, which
removes their per-participant prediction arrays.
