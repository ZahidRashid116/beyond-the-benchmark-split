"""Feature extraction with the settings used in the paper (Section IV-A, Supplementary Section S5).

All audio is loaded at 16 kHz mono. Model weights are downloaded from Hugging Face and the
OpenAI Whisper package; the LLM runs locally through Ollama (``ollama pull llama3.1:8b``).

Versions: the paper used Hugging Face revisions starting with ``ece5fab`` (HuBERT) and ``bdeaacd``
(wav2vec2), and the Ollama model with digest starting ``46e0c10c039e``. ``Encoders`` and
``check_llm_model`` compare what is loaded with these and warn on a mismatch; pass a full commit
hash as ``revision`` to load exactly that version.
"""
import json
import time
import warnings

import numpy as np
import requests
import torch

SR = 16000
HUBERT_CKPT = "facebook/hubert-large-ls960-ft"
W2V_CKPT = "facebook/wav2vec2-large-960h"
HUBERT_REVISION_PREFIX = "ece5fab"
W2V_REVISION_PREFIX = "bdeaacd"
HUBERT_LAYERS = (6, 12, 18, 24)
W2V_MAX_SECONDS = 50

LLM_MODEL = "llama3.1:8b"
LLM_DIGEST_PREFIX = "46e0c10c039e"
LLM_OPTIONS = {"temperature": 0.1, "num_predict": 200}
LLM_MAX_CHARS = 1200
FEAT_KEYS = ["semantic_coherence", "information_units", "lexical_diversity", "sentence_structure",
             "repetition_perseveration", "topic_maintenance", "temporal_coherence", "word_finding_difficulty",
             "filler_hedge_frequency", "narrative_completeness", "syntactic_complexity", "estimated_mmse_range"]
DEFAULTS = [3, 5, 3, 3, 3, 3, 3, 3, 3, 5, 3, 2]   # written when there is no usable transcript

LLM_PROMPT = """You are a clinical neuropsychologist scoring a speech transcript from an Alzheimer's assessment.

Return ONLY a JSON object with exactly these 12 integer scores. No explanation. No text before or after the JSON.

Scoring rules:
- semantic_coherence (0-5): 5=highly coherent, 0=incoherent/confused
- information_units (0-10): count of distinct Cookie Theft scene elements mentioned (boy, girl, cookie, jar, stool, mother, sink, water, dishes, window, curtains, etc)
- lexical_diversity (0-5): 5=rich varied vocabulary, 0=very repetitive
- sentence_structure (0-5): 5=complete grammatical sentences, 0=fragments only
- repetition_perseveration (0-5): 5=no repetition, 0=severe repetition of words/phrases
- topic_maintenance (0-5): 5=stays on topic throughout, 0=constantly drifts
- temporal_coherence (0-5): 5=logical sequence, 0=disorganised jumping
- word_finding_difficulty (0-5): 5=fluent with no pauses, 0=severe word-finding problems
- filler_hedge_frequency (0-5): 5=no fillers, 0=constant uh/um/er/I don't know
- narrative_completeness (0-10): how many scene elements are described
- syntactic_complexity (0-5): 5=complex varied syntax, 0=only simple/broken syntax
- estimated_mmse_range (1-3): 1=severe impairment(MMSE 0-17), 2=mild impairment(18-23), 3=normal(24-30)

Transcript:
{text}

Return only the JSON:"""


def load_audio(path):
    import librosa
    return librosa.load(str(path), sr=SR, mono=True)[0].astype(np.float32)


class Encoders:
    """HuBERT-large and wav2vec2-large embeddings (4,096 dimensions each).

    ``hubert_revision`` and ``w2v_revision`` (full commit hashes) pin the model versions; by default the
    latest version is loaded and compared with the revision used in the paper.
    """

    def __init__(self, device=None, hubert_revision=None, w2v_revision=None):
        from transformers import HubertModel, Wav2Vec2FeatureExtractor, Wav2Vec2Model, Wav2Vec2Processor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hp = Wav2Vec2FeatureExtractor.from_pretrained(HUBERT_CKPT, revision=hubert_revision)
        self.hm = HubertModel.from_pretrained(HUBERT_CKPT, revision=hubert_revision,
                                              output_hidden_states=True).to(self.device).eval()
        self.wp = Wav2Vec2Processor.from_pretrained(W2V_CKPT, revision=w2v_revision)
        self.wm = Wav2Vec2Model.from_pretrained(W2V_CKPT, revision=w2v_revision,
                                                output_hidden_states=True).to(self.device).eval()
        self.revisions = {}
        for name, model, prefix in [("hubert", self.hm, HUBERT_REVISION_PREFIX), ("wav2vec2", self.wm, W2V_REVISION_PREFIX)]:
            rev = getattr(model.config, "_commit_hash", None)
            self.revisions[name] = rev
            if rev and not rev.startswith(prefix):
                warnings.warn(f"{name} revision {rev[:7]} differs from the paper's {prefix}; embeddings may differ slightly")

    @torch.no_grad()
    def hubert(self, audio):
        """Full recording; mean over time of layers 6, 12, 18 and 24."""
        inp = self.hp(audio, sampling_rate=SR, return_tensors="pt", padding=True).to(self.device)
        out = self.hm(**inp)
        return np.concatenate([out.hidden_states[l].squeeze(0).mean(0).cpu().numpy() for l in HUBERT_LAYERS])

    @torch.no_grad()
    def wav2vec2(self, audio):
        """First 50 s; mean over time of the last four layers."""
        inp = self.wp(audio[:SR * W2V_MAX_SECONDS], sampling_rate=SR, return_tensors="pt", padding=False).to(self.device)
        out = self.wm(**inp)
        return np.concatenate([h.squeeze(0).mean(0).cpu().numpy() for h in out.hidden_states[-4:]])


def load_whisper(device=None):
    import whisper
    return whisper.load_model("large-v3", device=device or ("cuda" if torch.cuda.is_available() else "cpu"))


def transcribe(model, audio):
    """Whisper large-v3 settings of the paper. Returns the text, the word timings and the audio duration."""
    r = model.transcribe(audio, language="en", word_timestamps=True, fp16=torch.cuda.is_available(),
                         verbose=False, temperature=0.0, condition_on_previous_text=False)
    words = [{"word": w["word"].strip(), "start": w["start"], "end": w["end"], "prob": w.get("probability", 1.0)}
             for seg in r["segments"] for w in seg.get("words", []) if "start" in w and "end" in w]
    return r["text"].strip(), words, len(audio) / SR


def pause_features(all_words, audio_dur):
    """The 20 pause features (Supplementary Section S5), from Whisper word timings.

    Gaps are the silences between consecutive words, binned as micro (< 0.1 s), short (0.1-0.5 s),
    medium (0.5-1.5 s) and long (>= 1.5 s). Order of the output:
      0-3   counts of short, medium, long and micro gaps;
      4-6   short, medium and long gaps per minute of speech. The speech span (first word start to last
            word end) is floored at one minute, so for shorter spans these equal the counts;
      7-9   mean duration of short, medium and long gaps (0 when there are none);
      10-12 mean, SD and maximum of all gaps;
      13    speech rate: words per second of speech span (span floored at 1 s);
      14    articulation rate: words per second of summed word durations (floored at 1 s);
      15    share of the recording spent in gaps of at least 0.1 s (recording length floored at 1 s);
      16-17 mean and SD of word duration;
      18    mean Whisper word probability;
      19    number of immediate word repetitions.
    Fewer than two words give a zero vector. NaN and infinite values are replaced by 0 (or 10 for +inf).
    The code is kept exactly as used for the paper, including the floors above.
    """
    if len(all_words) < 2:
        return np.zeros(20, dtype=np.float32)
    gaps = np.array([max(all_words[i + 1]["start"] - all_words[i]["end"], 0) for i in range(len(all_words) - 1)])
    micro = gaps[(gaps > 0.0) & (gaps < 0.1)]
    short_ = gaps[(gaps >= 0.1) & (gaps < 0.5)]
    mid_ = gaps[(gaps >= 0.5) & (gaps < 1.5)]
    long_ = gaps[gaps >= 1.5]
    wd = np.array([w["end"] - w["start"] for w in all_words])
    total = max(all_words[-1]["end"] - all_words[0]["start"], 1)
    sr = len(all_words) / total
    ar = len(all_words) / max(wd.sum(), 1)
    sil = gaps[gaps >= 0.1].sum() / max(audio_dur, 1)
    probs = np.array([w.get("prob", 1.0) for w in all_words])
    wl = [w["word"].lower().strip() for w in all_words]
    reps = sum(1 for i in range(len(wl) - 1) if wl[i] == wl[i + 1])
    f = np.array([len(short_), len(mid_), len(long_), len(micro),
                  len(short_) / max(total / 60, 1), len(mid_) / max(total / 60, 1), len(long_) / max(total / 60, 1),
                  short_.mean() if len(short_) > 0 else 0, mid_.mean() if len(mid_) > 0 else 0,
                  long_.mean() if len(long_) > 0 else 0, gaps.mean(), gaps.std(),
                  gaps.max() if len(gaps) > 0 else 0, sr, ar, sil, wd.mean(), wd.std(), probs.mean(), float(reps)],
                 dtype=np.float32)
    return np.nan_to_num(f, nan=0., posinf=10., neginf=0.)


def llm_ratings(text, url="http://localhost:11434", retries=3):
    """Twelve ratings for one transcript; DEFAULTS when the transcript is missing or the reply cannot be parsed."""
    if not text or len(text.strip()) < 10:
        return list(map(float, DEFAULTS)), False
    prompt = LLM_PROMPT.format(text=text[:LLM_MAX_CHARS])
    for _ in range(retries):
        try:
            r = requests.post(f"{url}/api/generate", timeout=60,
                              json={"model": LLM_MODEL, "prompt": prompt, "stream": False, "format": "json",
                                    "options": LLM_OPTIONS})
            c = r.json().get("response", "").strip()
            if "{" in c:
                c = c[c.index("{"):c.rindex("}") + 1]
            fe = json.loads(c)
            return [float(fe.get(k, d)) for k, d in zip(FEAT_KEYS, DEFAULTS)], True
        except Exception:
            time.sleep(1)
    return list(map(float, DEFAULTS)), False


def check_llm_model(url="http://localhost:11434", model=LLM_MODEL):
    """Return the digest of the local Ollama model and warn if it is not the one used in the paper."""
    tags = requests.get(f"{url}/api/tags", timeout=30).json().get("models", [])
    digest = next((m.get("digest", "") for m in tags if m.get("name") in (model, f"{model}:latest")), None)
    if digest is None:
        raise RuntimeError(f"{model} is not installed in Ollama; run: ollama pull {model}")
    if not digest.replace("sha256:", "").startswith(LLM_DIGEST_PREFIX):
        warnings.warn(f"Ollama {model} digest {digest[:12]} differs from the paper's {LLM_DIGEST_PREFIX}; ratings may differ")
    return digest
