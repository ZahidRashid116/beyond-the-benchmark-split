"""Extract the four feature groups of the standalone model from audio.

    python scripts/extract_features.py --recordings recordings.csv --out features/train.npz

``recordings.csv`` needs two columns: ``id`` and ``audio`` (path to a .wav or .mp3 file). The output
holds one row per recording: HuBERT (4,096), wav2vec2 (4,096), the 12 LLM ratings and the 20 pause
features, plus the recording IDs. Transcripts are written next to it (``transcripts_<name>.json``)
because the LLM ratings and pause features depend on them. Both files contain information derived
from participants' speech: keep them with the data, never in this repository.

Needs a GPU for reasonable speed and Ollama running with ``llama3.1:8b`` (``--no-llm`` writes the
default ratings instead, for testing only). Finished recordings are cached, so an interrupted run
continues where it stopped.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mmse_xcohort import features as F  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", required=True, help="CSV with columns id, audio")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--no-llm", action="store_true", help="skip the LLM and write default ratings (testing only)")
    ap.add_argument("--hubert-revision", default=None, help="full Hugging Face commit hash to pin HuBERT")
    ap.add_argument("--w2v-revision", default=None, help="full Hugging Face commit hash to pin wav2vec2")
    a = ap.parse_args()

    rec = pd.read_csv(a.recordings, dtype={"id": str})
    assert {"id", "audio"} <= set(rec.columns), "recordings.csv needs the columns id and audio"
    assert rec["id"].is_unique, "recording IDs must be unique"
    out = Path(a.out)
    cache = out.with_suffix("").parent / (out.stem + "_cache")
    cache.mkdir(parents=True, exist_ok=True)

    if not a.no_llm:
        print("Ollama model digest:", F.check_llm_model(a.ollama)[:19])
    enc = F.Encoders(hubert_revision=a.hubert_revision, w2v_revision=a.w2v_revision)
    print("encoder revisions:", {k: (v or "?")[:7] for k, v in enc.revisions.items()})
    asr = F.load_whisper()

    for k, (rid, path) in enumerate(zip(rec["id"], rec["audio"])):
        f = cache / f"{k:05d}.npz"
        if f.exists():
            continue
        audio = F.load_audio(path)
        text, words, dur = F.transcribe(asr, audio)
        llm, ok = (list(map(float, F.DEFAULTS)), False) if a.no_llm else F.llm_ratings(text, a.ollama)
        np.savez(f, id=rid, hub=enc.hubert(audio), w2v=enc.wav2vec2(audio), llm=np.array(llm, np.float32),
                 pau=F.pause_features(words, dur), llm_ok=ok, text=text, n_words=len(words))
        print(f"{k + 1}/{len(rec)}  words={len(words):4d}  llm={'ok' if ok else 'DEFAULTS'}", flush=True)

    rows = [np.load(cache / f"{k:05d}.npz", allow_pickle=False) for k in range(len(rec))]
    np.savez(out, ids=rec["id"].to_numpy(str), **{g: np.stack([r[g] for r in rows]) for g in ("hub", "w2v", "llm", "pau")},
             llm_ok=np.array([bool(r["llm_ok"]) for r in rows]), n_words=np.array([int(r["n_words"]) for r in rows]))
    json.dump({str(r["id"]): str(r["text"]) for r in rows}, open(out.parent / f"transcripts_{out.stem}.json", "w"), indent=1)
    n_def = sum(not bool(r["llm_ok"]) for r in rows)
    print(f"saved {out} ({len(rows)} recordings; {n_def} with default LLM ratings)")


if __name__ == "__main__":
    main()
