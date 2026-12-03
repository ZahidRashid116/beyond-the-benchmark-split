"""Copy the A2_refit_*.json result files into results/ without their per-participant arrays.

Each refit file stores metrics (kept) and predictions for every participant (removed). A list is removed when its
length equals the size of a cohort or subset in the paper, or when it holds identifiers.

    python scripts/sanitize_refit_json.py <data_root>/pipeline_outputs/revision results
"""
import json
import re
import sys
from pathlib import Path

N = {166, 237, 71, 198, 174, 105, 73, 32, 98, 47, 109, 552, 89, 59, 37, 139, 128}
ID = re.compile(r"adrs[a-z]*\d+|\b\d{3}-\d\b", re.I)


def clean(o, path=""):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if ID.search(str(k)):
                continue
            c = clean(v, f"{path}/{k}")
            if c is not DROP:
                out[k] = c
        return out
    if isinstance(o, list):
        if len(o) in N or any(isinstance(x, str) and ID.search(x) for x in o):
            return DROP
        return [x for x in (clean(v, path) for v in o) if x is not DROP]
    if isinstance(o, str) and ID.search(o):
        return DROP
    return o


DROP = object()

if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.glob("A2_refit_*.json")):
        c = clean(json.load(open(f)))
        assert not ID.search(json.dumps(c)), f.name
        json.dump(c, open(dst / f.name, "w"), indent=1)
        n += 1
    print(f"wrote {n} sanitized refit files to {dst}")
