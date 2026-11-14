# Correction note to the Phase 9 statistical protocol

**Date of this note:** 11 November 2026

**Applies to:** `protocol/PHASE_9_STATISTICAL_PROTOCOL.md`
(SHA-256 `c89be0ea95c36cf18b7c16cc43a25fe7c8326b064677953b8b27e5e448b598b3`)

This note was written after the analysis was completed, during an audit of the
manuscript. It is not part of the original protocol and did not exist when the
analysis was run. The protocol file is kept unchanged; nothing in it has been
edited. This note records errors found in the protocol text and the ways in which
the analysis reported in the manuscript differs from it.

## 1. Original protocol

The protocol file was last modified on 19 September 2026. It lists fourteen rank
associations (four primary, two secondary, four with the Zurich transfers
excluded, and four on transfer-level medians), Spearman's rank correlation, and a
cluster bootstrap over transfer pairs with 2,000 resamples and seed 42. It names
`experiments/exp_integrated_synthesis.py` as the analysis script and `results/` as
the output location.

## 2. Errors identified in the protocol text

All three errors are in the Zurich rationale in Section 6.1. They were checked
against `data/raw/zurich_raw.csv` and `data/processed/zurich_track_b.csv`.

1. **"N=146, only 123 in Track B".** The figure 146 is unsupported. No data file,
   manifest or result in the repository contains a Zurich cohort of 146 records.
   The raw Zurich file contains 123 records, with no duplicates, and all 123 were
   analyzed.
2. **"high target prevalence (76.42%)".** This is incorrect. The cohort has 115
   disease-positive records among 123 (diagnosis value of 1 or higher), a
   prevalence of 93.5%, with 8 disease-negative records. The value 76.42% equals
   94/123 and coincides with the external accuracy of two models in the
   Cleveland-to-Zurich transfer (`results/external_validation_results.csv`); it
   was probably copied from there in error, although this cannot be proven.
3. **"zero female coronary patients in the older age strata".** This is incorrect.
   The raw data contain two women aged 65 or above, and both are disease-positive.
   All ten women in the cohort are disease-positive.

These errors are in descriptive text only. The cohort used in every analysis is
the 123-record cohort with 93.5% prevalence, as stated in the manuscript.

## 3. Subsequent corrected analysis

The estimates reported in the manuscript do not come from the script named in the
protocol. They come from a corrected re-analysis that was run after the protocol
was written and after the first results had been produced.

- **Script:** `scripts/corrections/r5_integrated_synthesis.py`
- **Outputs:** `corrected_results/integrated_correlations_corrected.csv`,
  `corrected_results/integrated_estimands_corrected.csv` and
  `corrected_results/integrated_cluster_summary_corrected.csv`
- **Original outputs, kept for reference:** `results/integrated_correlations.csv`
  and the other files listed in Section 8 of the protocol

The corrected re-analysis differs from the protocol in three ways:

1. **Covariate-shift measure.** The protocol specifies the mean raw 1-Wasserstein
   distance. The reported analysis uses the mean source-standardized
   1-Wasserstein distance over four continuous predictors (age, `trestbps`,
   `thalach`, `oldpeak`), from `scripts/corrections/r4_dataset_shift.py`. The
   shift measure used in the manuscript was therefore not prespecified.
2. **Internal baseline.** The protocol refers to a matched internal
   cross-validation value. The reported analysis uses pooled out-of-fold
   estimates (`corrected_results/internal_validation_pooled_oof.csv`, from
   `scripts/corrections/r1_r2_calibration_internal_validation.py`).
3. **SVM SHAP values.** The reported analysis uses exact enumeration of all 1,024
   feature coalitions for the SVM
   (`corrected_results/svm_shap_rank_stability_corrected.csv`, from
   `scripts/corrections/r3_svm_shap.py`) in place of the earlier sampling-based
   kernel explainer.

The set of fourteen associations is the same as in the protocol.

## 4. Analyses and results reported in the manuscript

- The manuscript and its Supplementary Table S1 report the fourteen associations
  from `corrected_results/integrated_correlations_corrected.csv`.
- **Intervals.** The protocol states that both the cluster-aware and the standard
  bootstrap interval "shall be reported". The manuscript reports one interval per
  association:
  - for the ten experiment-level associations (primary, secondary and
    Zurich-excluded), the cluster bootstrap interval, resampling whole transfer
    pairs (six clusters, or four when the Zurich transfers are excluded);
  - for the four associations on transfer-level medians, a row bootstrap of the
    six transfer-level observations, because each transfer pair contributes one
    row.

  Both intervals for the ten experiment-level associations remain available in
  the results file.
- **Interpretation.** Because the shift measure was substituted, the estimates
  come from a re-analysis, there are only six clusters and no correction for
  multiple testing was made, the manuscript reports all intervals as exploratory,
  descriptive summaries and not as confirmatory tests.
