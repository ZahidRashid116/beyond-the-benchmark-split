# Data access

No speech data, transcripts, labels, extracted features, per-participant predictions or participant identifiers are
included in this repository. They are covered by the data-use agreements of the corpora below.

| Corpus | Used for | How to obtain |
|---|---|---|
| ADReSSo 2021 (Tasks A2 and B1) | Training, in-domain test, decline prediction | DementiaBank membership, https://dementia.talkbank.org |
| DementiaBank Pitt corpus (Cookie Theft) | External evaluation, overlap audit | DementiaBank membership, https://dementia.talkbank.org |
| PROCESS-2 | External evaluation | From its organizers, under their terms |

## What is shared on request

The overlap audit produces lists that link ADReSSo files to Pitt participants, and the masks of the Pitt subsets used in
the paper. ADReSSo was released without Pitt identifiers, so these lists are shared only with verified DementiaBank
members, on request to the corresponding author. The same applies to the per-participant predictions behind the tables.
With authorized data access, the overlap audit and the four-group reference model can be regenerated with the released
code (`src/mmse_xcohort/overlap_audit.py` and the scripts in `scripts/`). Exact reproduction of the historical
five-group model needs the original cached features, because some of them (wav2vec2, linguistic and pause features of
ADReSSo) came from earlier development code that is not part of this release (see the README).

## Folder layout expected by the notebook

`data_root` in `config.yaml` points to a folder with this layout. Files under `pipeline_outputs` are produced by the
extraction code; the others come from the corpora.

```
data_root/
  ADReSSo21/diagnosis/train/audio/{ad,cn}/          ADReSSo training audio
  ADReSSo21/diagnosis/train/adresso-train-mmse-scores.csv
  ADReSSo21/diagnosis/test-dist/audio/              ADReSSo test audio
  ADreSSo-Test-Labels/test_results_task1_groundtruth.csv
  progression.csv                                   ADReSSo Task B1 metadata
  whisper_transcripts.json                          Whisper transcripts, ADReSSo training
  Pitt_Data/
    pitt_v0_regression.csv                          baseline visit per participant (198 rows)
    Control/cookie/..., Dementia/cookie/...         Pitt audio and .cha files
  pipeline_outputs/
    hubert_multi_A_{train,test}.npy                 HuBERT, layers 6/12/18/24 (4,096)
    w2v_ml_{train,test}.npy                         wav2vec2, last four layers, first 50 s (4,096)
    llm_feats_A_{train,test}.npy                    12 LLM ratings
    ling_{train,test}.npy                           31 linguistic features
    pause_feats_A_{train,test}.npy                  20 pause features
    transcripts_test.json                           Whisper transcripts, ADReSSo test
    progression/                                    Task B1 tables, labels and Whisper word timings
    external_features/{pitt,process2}/              the same feature files for the external cohorts
    figures/                                        arrays saved by the original figure code (Pitt MMSE in order,
                                                    PROCESS-2 test mask), read by some later sections
    revision/                                       results written by the notebook; later sections read files
                                                    written by earlier ones, so run the notebook top to bottom
process2_root/
  meta-info.csv                                     PROCESS-2 metadata with MMSE
```
