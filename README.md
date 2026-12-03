# Beyond the Benchmark Split

Code, frozen model and aggregate results for

> Z. R. Sheikh, A. Mathur, E. ZE Butsana, U. A. Khan and N. Yazdi, "Beyond the Benchmark Split: Participant Overlap,
> Cross-Cohort Generalization, and Test-Set Selection in Speech-Based Cognitive Assessment," *IEEE Access*, under review.

We trained a Mini-Mental State Examination (MMSE) regressor on ADReSSo 2021 and applied it, unchanged, to the
DementiaBank Pitt corpus and to PROCESS-2. Along the way we found that 89 of the 198 baseline Pitt recordings are also
in ADReSSo, and that choosing models by their score on the 32-participant ADReSSo decline test set inflates macro-F1 by
about 0.25. This repository lets you check those results, reuse the overlap audit on your own data, and apply the same
evaluation controls in your own studies.

## Contents

| Path | What it is |
|---|---|
| `notebooks/analysis.ipynb` | Every analysis in the paper, in the order it was run, with each section mapped to a table or figure |
| `notebooks/extraction.ipynb` | Feature extraction, training-only model selection and freezing, external-cohort features, Task B1 baselines |
| `src/mmse_xcohort/overlap_audit.py` | Reusable content-based overlap audit (recording and participant level) |
| `src/mmse_xcohort/model.py` | The frozen Task A2 ensemble as a small class |
| `src/mmse_xcohort/train.py` | The Task A2 training recipe (Algorithm 1) as a standalone function |
| `src/mmse_xcohort/features.py` | HuBERT, wav2vec2, Whisper and LLM-rating extraction with the paper's settings |
| `src/mmse_xcohort/metrics.py` | Metrics with bootstrap intervals (per recording or grouped by participant) and the MSE decomposition |
| `scripts/` | Command-line tools: feature extraction, training, prediction, a synthetic demo, and the pre-push check |
| `model/frozen_A2/` | Serialized model: scalers, PCA, ridge models, 20 attention networks, manifest (84 MB) |
| `results/` | Aggregate result files behind the tables and figures (no per-participant values) |
| `CHECKLIST.md` | Seven-item evaluation checklist for small clinical speech benchmarks |
| `docs/TABLE_MAP.md` | Which notebook section and result file produce each table and figure |
| `docs/DATA_ACCESS.md` | How to obtain the data and the folder layout the notebook expects |
| `tests/` | Synthetic tests of the audit, training recipe, scripts, metrics and pause features; no data needed |

## What is not here

No recordings, transcripts, labels, extracted features, per-participant predictions or participant identifiers. They
fall under the DementiaBank and PROCESS-2 data-use agreements. The lists that link ADReSSo files to Pitt participants
are shared only with DementiaBank members, on request (`docs/DATA_ACCESS.md`); with data access they can be regenerated
with the code here.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10
pip install -r requirements.txt
pip install -e .                                        # makes `import mmse_xcohort` work everywhere
python -m spacy download en_core_web_sm
ollama pull llama3.1:8b                                 # only for the LLM ratings
cp config.example.yaml config.yaml                      # then set data_root and process2_root
pytest -q                                               # synthetic tests, no data needed
python scripts/demo_synthetic.py                        # audit, training and evaluation on synthetic features
```

The tests and the demo also run on every push (`.github/workflows/tests.yml`).

`requirements.txt` is the installation file. `environment-original.txt` records every package version in the
environment used for the paper (Windows, Anaconda, CUDA 12.1); it is an archival record, not an installation file.

A GPU is needed for feature extraction and the refits (about 2–10 minutes per refit on one GPU). Applying the frozen
model to stored features runs on a CPU.

## Using the overlap audit on your own data

```python
from mmse_xcohort.overlap_audit import recording_audit, participant_audit, standardize, without_participants

# Embeddings: HuBERT layers 6/12/18/24 (features.Encoders.hubert), standardized with the benchmark's training set
src = standardize(source_emb, ref=benchmark_train_emb)
bm = standardize(benchmark_emb, ref=benchmark_train_emb)

# MMSE is optional and never used by the rule; when given, label agreement is reported as a check
table, thresholds = recording_audit(source_ids, source_texts, src, source_mmse,
                                    benchmark_ids, benchmark_split, benchmark_texts, bm, benchmark_mmse,
                                    src_participants=source_participant)   # optional, for multi-visit sources
clean = ~table.duplicate                       # table.borderline marks near-threshold cases for sensitivity checks

mapping, found = participant_audit(benchmark_ids, benchmark_split, benchmark_texts, bm,
                                   visit_keys, visit_participant, visit_texts, visit_emb_standardized)
no_detected_overlap = without_participants(source_participant, found)
```

A source recording is a duplicate when its transcript trigram Jaccard with a benchmark recording is at least 0.5, or
its embedding cosine exceeds the largest cosine between two different source participants (Eq. 3 of the paper). No
label enters the rule. The participant-level table reports how clear each match is (`cos_margin`, `jac_margin`,
`visit_reused`). The audit reports *detected* overlap; recordings it cannot match are not guaranteed to be independent.

## From audio to predictions

The four-group model (HuBERT, wav2vec2, LLM ratings, pause features) can be rebuilt from audio alone:

```bash
python scripts/extract_features.py --recordings train_recordings.csv --out features/train.npz   # columns id, audio
python scripts/extract_features.py --recordings test_recordings.csv  --out features/test.npz
python scripts/train_model.py --features features/train.npz --labels train_labels.csv --out my_model   # columns id, mmse
python scripts/predict.py --model my_model --features features/test.npz --labels test_labels.csv --out predictions.csv
```

Extraction checks the Hugging Face model revisions and the Ollama model digest against those used in the paper and warns
on a mismatch (`--hubert-revision` and `--w2v-revision` pin exact versions). Training reads only the training features
and labels. By default it refits the feature scalers inside every validation fold (`--paper-scalers` fits them once on
the training set, as in the paper). If participants contribute several recordings, add a `participant` column to the
labels and pass `--participant-column participant`, so that validation folds keep each participant together. Features, transcripts and predictions are derived from participants' data: keep them with the data, not in
this repository. On the paper's data, the four-group model gives r = 0.510 on the primary Pitt subset and 0.375 on the
47-participant subset, against 0.503 and 0.368 for the five-group model.

## Reproducing the paper

1. Extract features into the layout of `docs/DATA_ACCESS.md`. `src/mmse_xcohort/features.py` has the documented
   definitions (HuBERT, wav2vec2, Whisper, LLM ratings, pause features); `notebooks/extraction.ipynb` has the runs that
   produced the stored features, the training-only model selection and freezing, and the Task B1 baselines.
2. Open `notebooks/analysis.ipynb` from the `notebooks/` folder and run the setup cell. It checks that the frozen
   model reproduces the paper's ADReSSo test result (RMSE 4.398, r 0.744).
3. Run the sections you need, top to bottom; later cells use results of earlier ones. `docs/TABLE_MAP.md` says which
   section gives which table.

Some ADReSSo arrays the frozen model was trained on (wav2vec2, linguistic and pause features) came from earlier
development code that is not part of this release; `notebooks/extraction.ipynb` explains this at the top. The paper
reports the original five-group model. Its linguistic block was extracted differently for ADReSSo and for
the external cohorts, so the four-group model of the previous section is the reference for anyone re-extracting
features from scratch. With `fold_scalers=False`, `src/mmse_xcohort/train.py` gives the same result as the notebook's
`fit_A2` on the same features (checked to identical predictions).

The notebook runs from top to bottom: later sections read result files written by earlier ones, and several sections
also read intermediate files from the original analysis (listed in `docs/DATA_ACCESS.md`). The standalone scripts above
need none of them.

## Intended use

Research on evaluation methods for speech-based cognitive assessment. The model is not a diagnostic tool, has not been
validated clinically, and its absolute MMSE estimates do not transfer across cohorts without recalibration.

## Notes

Parts of the analysis were drafted with AI assistant (ChatGPT), as stated in the paper's
acknowledgment; the authors ran and checked all of it.

Code is released under the MIT License. If you use the code, the overlap audit or the checklist, please cite the paper
(`CITATION.cff`).
