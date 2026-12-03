"""Run before every push. Exits with an error if anything git would push looks like data or a secret.

    python scripts/prepush_check.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
CHECKS = {
    "API key": re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}"),
    "Windows path": re.compile(r"[A-Za-z]:\\\\?(?:Users|Research)", re.I),
    "ADReSSo ID": re.compile(r"\badrs(?:o|dt|p|pt)\d{1,4}\b", re.I),
    "Pitt ID": re.compile(r"\b\d{3}-\d\b"),
    "local package path": re.compile(" @ " + "file:", re.I),     # split so this line does not match itself
}
ALLOW_ID_FILES = {"prepush_check.py", "sanitize_refit_json.py", "test_overlap_audit.py", ".gitignore"}
DATA_SUFFIXES = {".wav", ".mp3", ".flac", ".cha"}
problems = []

def files_git_would_push():
    """Tracked files plus untracked files that .gitignore does not exclude; falls back to every file."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        return [ROOT / line for line in out.splitlines() if line and (ROOT / line).is_file()]
    except (OSError, subprocess.CalledProcessError):
        return [f for f in ROOT.rglob("*") if f.is_file()]


FILES = files_git_would_push()
for f in FILES:
    if SKIP_DIRS & set(f.parts):
        continue
    rel = f.relative_to(ROOT)
    if f.suffix.lower() in DATA_SUFFIXES:
        problems.append(f"{rel}: audio or transcript file")
    if f.stat().st_size > 50 * 2**20:
        problems.append(f"{rel}: larger than 50 MB")
    if f.name == "config.yaml":
        problems.append(f"{rel}: local config file (keep it out of git)")
    if f.suffix in {".py", ".ipynb", ".md", ".json", ".csv", ".yaml", ".yml", ".cff", ".txt"}:
        text = f.read_text(errors="ignore")
        for name, pat in CHECKS.items():
            if name.endswith("ID") and f.name in ALLOW_ID_FILES:
                continue
            m = pat.search(text)
            if m:
                problems.append(f"{rel}: {name} found near {text[max(0, m.start() - 30):m.start()]!r}")
        if f.suffix == ".ipynb":
            nb = json.loads(text)
            if any(c.get("outputs") for c in nb.get("cells", []) if c.get("cell_type") == "code"):
                problems.append(f"{rel}: notebook has outputs (clear them before committing)")

# Per-participant values: arrays or lists whose length matches a cohort or subset size in the paper.
COHORT_SIZES = {32, 47, 71, 73, 98, 105, 109, 137, 139, 166, 174, 198, 237}


def long_lists(o, path=""):
    if isinstance(o, list) and len(o) in COHORT_SIZES and all(isinstance(x, (int, float, str)) for x in o):
        yield path, len(o)
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from long_lists(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from long_lists(v, f"{path}[{i}]")


for f in FILES:
    if f.relative_to(ROOT).parts[0] not in {"model", "results"}:
        continue
    rel = f.relative_to(ROOT)
    if f.suffix == ".npy":
        problems.append(f"{rel}: .npy array (predictions or features do not belong in the repository)")
    elif f.suffix == ".npz":
        try:
            import numpy as np
            with np.load(f, allow_pickle=False) as z:
                for k in z.files:
                    if z[k].ndim >= 1 and z[k].shape[0] in COHORT_SIZES:
                        problems.append(f"{rel}: array '{k}' has {z[k].shape[0]} rows (one per participant?)")
        except ImportError:
            problems.append(f"{rel}: install numpy to check .npz files")
    elif f.suffix == ".json":
        for path, n in long_lists(json.loads(f.read_text(errors="ignore"))):
            problems.append(f"{rel}: list {path} has {n} entries (one per participant?)")
    elif f.suffix == ".csv":
        n = len(f.read_text(errors="ignore").splitlines()) - 1
        if n in COHORT_SIZES:
            problems.append(f"{rel}: {n} rows (one per participant?)")

if problems:
    print("NOT READY TO PUSH:")
    print("\n".join(f"  - {p}" for p in problems))
    sys.exit(1)
print("OK: no keys, machine paths, identifiers, data files or notebook outputs found.")
