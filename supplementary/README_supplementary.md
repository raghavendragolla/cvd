# Supplementary material: ordinary-bootstrap calibration intervals

Manuscript: *Cross-Dataset Evaluation of Machine Learning Models for Heart Disease Prediction: Generalization, Calibration, and Explainability* (revision of 13 November 2026).

## Files

| File | Content |
|---|---|
| `calibration_ordinary_bootstrap.csv` | 95% CIs for the external calibration intercept and slope of all 24 directed model-transfer experiments (48 rows: one row per experiment and parameter). |
| `generate_calibration_ordinary_bootstrap.py` | Self-contained script that regenerates the CSV from the saved predictions in the research code repository. |
| `original_generation_scripts/make_supp.py`, `original_generation_scripts/diag.py` | The two scripts that originally generated the CSV, kept unchanged for provenance. They contain absolute paths of the temporary workspace in which they were run and are not meant to be run as they are. |

## What the CSV contains

Each row gives, for one experiment and one parameter (`calibration_intercept` or `calibration_slope`):

- **Identifiers:** source and target cohorts, model, target sample size, and numbers of events and non-events.
- **Point estimate:** identical to `corrected_results/calibration_corrected_external.csv` in the repository.
- **`ordinary_ci_lower` / `ordinary_ci_upper`:** the ordinary-bootstrap 95% CI. **These are the intervals reported in the manuscript.**
- **`stratified_ci_lower` / `stratified_ci_upper`:** the class-stratified CI copied from the repository file, for comparison.
- **Width ratio:** the width of the ordinary CI divided by the width of the stratified CI.
- **Ideal-value flags:** whether each interval excludes the ideal value (0 for the intercept, 1 for the slope).
- **Resampling diagnostics:** the number of resamples, the number used, single-class resamples, non-converged fits, root-finding failures, and converged estimates at the optimizer bounds.

## Estimation

**Calibration intercept** (calibration-in-the-large, α):
- Estimated with the slope fixed at 1.
- It is the root of Σ(yᵢ − σ(α + logit p̂ᵢ)) = 0, found with Brent's method on [−25, 25].

**Calibration slope** (β):
- Estimated from logit P(Y = 1) = α′ + β·logit p̂ with a free intercept α′.
- Fitted by L-BFGS-B with an analytical gradient.
- The fit includes a weak ridge penalty 0.5·10⁻⁴·(β − 1)². Across the 24 experiments, this penalty changes no slope estimate by more than 3 × 10⁻⁵, so it has no effect on any reported digit.
- Bounds: α′ ∈ [−20, 20] and β ∈ [−10, 15].

**Common to both:**
- Predicted probabilities are clipped to [10⁻⁶, 1 − 10⁻⁶].
- The same arithmetic is used as in `compute_standard_calibration_metrics` in `scripts/corrections/r1_r2_calibration_internal_validation.py`. The script checks that its point estimates equal both that function's output and the saved results.

## Ordinary bootstrap

- **Resamples:** 1,000 per experiment, drawn as target-cohort rows sampled with replacement. The resample size equals the target size, and the event rate varies between resamples (no class stratification).
- **Random number generator:** `numpy.random.RandomState(42)`, re-seeded at 42 for every experiment.
- **Interval:** 95% percentile interval (2.5th and 97.5th percentiles).
- **Resamples used:** all 1,000 resamples were used in every experiment, with no single-class resamples, non-converged fits or root-finding failures.
- **Estimates at the bounds:** 11 bootstrap fits converged with the free intercept or the slope at an optimizer bound. All are in Cleveland→Zurich transfers: 6 for Random Forest and 5 for XGBoost. They were retained. The CSV column `n_converged_at_bound_included` repeats each count on both rows of an experiment. None of these intervals is reported in the manuscript.

## Manuscript results that use these intervals

These intervals are reported in Section IV-C, Calibration and Dataset Shift, for Random Forest:

| Transfer | Parameter | Estimate | 95% CI |
|---|---|---|---|
| Cleveland→Hungarian | intercept | −0.54 | [−0.83, −0.24] |
| Cleveland→Hungarian | slope | 1.09 | [0.87, 1.39] |
| Zurich→Cleveland | intercept | −2.26 | [−2.53, −1.99] |
| Zurich→Cleveland | slope | 0.91 | [0.59, 1.34] |

The Methods text in Section III-H says: "1,000 non-parametric bootstrap resamples of the target observations, in which the event rate was allowed to vary."

## Relationship to the older stratified-bootstrap file

The repository file `corrected_results/calibration_corrected_external.csv` comes from `compute_stratified_bootstrap_cis`, which resamples events and non-events separately. Its point estimates are the same, but because the event rate is fixed, its intervals are narrower. For example, the Random Forest Zurich→Cleveland intercept interval is [−2.38, −2.13] there, against [−2.53, −1.99] here.

The ordinary bootstrap matches the manuscript's description and was adopted during the 13 November 2026 calibration reanalysis. **The intervals in the older file are not the ones reported in the manuscript.**

## Reproducing the CSV

```
python generate_calibration_ordinary_bootstrap.py --repo <path to Research_Project> --out calibration_ordinary_bootstrap.csv
```

**Requirements:** Python with NumPy, pandas and SciPy. The repository must contain:
- `results/external_predictions.csv`;
- `corrected_results/calibration_corrected_external.csv`;
- `scripts/corrections/r1_r2_calibration_internal_validation.py`.

**Verification:** run on 13 November 2026 against the saved repository outputs, the script reproduced `calibration_ordinary_bootstrap.csv` byte for byte (SHA-256 `2cd33f36d1aede241a85e6459a4c5d2e11a4527adad5f640a85ae624163cc868`).

**Original scripts:** re-running `original_generation_scripts/make_supp.py` in its original workspace reproduced all 48 data rows identically. Its output lacks one header comment line, the definition of `n_converged_at_bound_included`, which was added to the CSV by hand after generation. The self-contained script writes the header exactly as it appears in the supplementary CSV.

**Saved results unchanged:** no experiment was re-run and no saved result was modified. The script only resamples the saved external-validation predictions.
