# Where each result comes from

Section names refer to the headers in `notebooks/analysis.ipynb`. Result files are written to
`<data_root>/pipeline_outputs/revision`; files marked *restricted* contain per-participant values or identifiers and
are not in this repository (see `docs/DATA_ACCESS.md`). Aggregate result files are in `results/`.

| Paper | Notebook section | Result files |
|---|---|---|
| Table 2, Section III-C (recording-level audit) | Pitt–ADReSSo overlap audit, recording level | `pitt_adresso_overlap.*` (restricted) |
| Section III-C (participant-level audit, 47-participant subset) | Participant-level overlap audit; The participant in both ADReSSo partitions | `R1_adresso_mapping_*.csv`, `R1_participant_disjoint_subset.json` (restricted) |
| Section III-C (threshold sensitivity) | Audit threshold sensitivity | `R1_audit_threshold_sensitivity.csv` |
| Algorithm 1, Supplementary S3–S4 | Setup; Training recipe and PCA–ridge settings | `model/frozen_A2/`, `A2_pca_ridge_grid_ensemble.csv` |
| Section IV-B (ensemble weights: scalers refitted inside each fold) | Training recipe and PCA–ridge settings | `R2_fold_scalers.json` |
| Table 4 | Pitt subgroup characteristics and the near-silent recordings | `R1_pitt_group_characteristics.csv` |
| Table 5 | Calibration | `R1C11_calibration.json` |
| Table 6, Fig. 2 | Frozen external evaluation; Four-group model and rank correlations; Figures | `external_v2.json`, `pitt_decomposition.json` |
| Table 7, Fig. 3 | Component ablations and refit variability; Refit reference and ablation statistics | `R1C10_ablation_7x4.csv`, `R1C10_ablation_full.csv`, `R1C10_refit_reference.json`, `ablation_*.json` |
| Table 8 | Simpler models and the 47-participant subset | `R1C16_baselines.json`, `R1C16_pitt47.json` |
| Table 9, Fig. 4 | Task B1 sections | `R1_b1_equal_protocol*.json`, `R1C9_b1_v2.json`, `b1_*.json`, fold scores `*_folds*.npz` |
| Fig. 5, Section VI-G | Selection sensitivity experiment; Selection experiment: controls and further partitions | `selection_experiment_clean.*`, `R1C15_selection_controls.json`, `R1C15_partitions.csv` |
| Table 10 | Computational cost | `compute_cost.json` |
| Section VI-C (LLM estimate, prompts, stability, clipping) | The LLM's own MMSE estimate; Clipping out-of-range LLM ratings | `R1C12_*.json`, `R1C13_stability.json`, `R1C13_truncation.json`, `Prof_C4_clipping.json` |
| Section VI-E, Supplementary S7 | Same sessions, two audio versions; HuBERT and wav2vec2 on identical sessions | `R1C14_controlled_comparison.csv`, `R1C14_table7.json` |
| Supplementary S5 (grouped cross-validation) | Participant-grouped cross-validation | `Prof2_grouped_weights_results.json` |
| Supplementary S9, Table S5 | Performance within diagnostic groups | `Prof2_within_diagnosis.*` |
| Fig. 1 | Drawn in LaTeX (TikZ), no code here | — |

Figure files are named in the order they were made: `Figure3.pdf` is Fig. 2 of the paper and `Figure2.pdf` is Fig. 3.
