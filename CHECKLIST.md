# Evaluation checklist for small clinical speech benchmarks

This checklist comes from Supplementary Section S8 of *Beyond the Benchmark Split* (Sheikh et al.). It is written for
studies that train on a public speech benchmark and report results on it or on another cohort. If you use it, please
cite the paper (see `CITATION.cff`).

1. **Recording-level duplication.** Compare every external recording with the training data by content (audio
   embeddings and transcripts) when identifiers are not shared, without using the label. Report the matching rule, its
   thresholds, the number of matches, and results with and without the matched recordings.
   `src/mmse_xcohort/overlap_audit.py` implements the rule used in the paper.

2. **Participant-level independence.** Where visit or speaker metadata exist, extend the audit from recordings to
   participants, and describe the remaining subset as having no detected participant overlap rather than as
   independent. Group cross-validation folds by participant within the training data as well.

3. **Training-only selection.** Fix features, hyperparameters, ensemble weights, thresholds, and exclusion rules on
   training data alone, and fix analysis subsets before computing results on them. Record every look at a test
   partition and label later results on it as descriptive.

4. **Fair baselines.** Tune every baseline with the same protocol, search budget, and data as the proposed model, and
   include simple single-representation models and a label-derived oracle as references.

5. **Repeated validation and uncertainty.** For small test sets, report the distribution of repeated nested
   cross-validation scores with a chance reference on the same folds. Give confidence intervals for every headline
   metric, compare models with paired intervals, and judge ablations against the variability of reference refits.

6. **External calibration and missing data.** Report correlation, RMSE, the null RMSE of the target cohort, and a
   calibration slope whose direction is stated, and separate calibration error from weak association. State how the
   target was measured in each cohort, for example converted from another test, and whether its availability depends
   on diagnosis.

7. **Reproducibility and negative results.** Release code, prompts, seeds, fold assignments, and the fitted model,
   share subset identifiers as data-use agreements permit, and report results that do not favor the proposed method,
   such as simple baselines that match it.
