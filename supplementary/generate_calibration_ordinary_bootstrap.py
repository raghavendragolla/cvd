#!/usr/bin/env python3
"""
Regenerate supplementary/calibration_ordinary_bootstrap.csv.

Ordinary (non-stratified) percentile bootstrap 95% confidence intervals for the
external calibration intercept and slope of the 24 directed model-transfer
experiments.

This is a self-contained consolidation of the two scripts that generated the
file during the Audit 3 calibration reanalysis (13 Nov 2026); both are kept
unchanged in original_generation_scripts/. It uses the same estimator,
random seed, number of resamples and inclusion rules, and reproduces the
supplementary CSV byte for byte (see README_supplementary.md).

Inputs (read only, from the research code repository):
  results/external_predictions.csv
  corrected_results/calibration_corrected_external.csv   (stratified CI columns, for comparison)
  scripts/corrections/r1_r2_calibration_internal_validation.py
        (compute_standard_calibration_metrics; used to check the point estimates)

Usage:
  python generate_calibration_ordinary_bootstrap.py --repo <path to Research_Project> [--out <csv>]
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, root_scalar

warnings.filterwarnings("ignore")

N_RESAMPLES = 1000
SEED = 42
LB = (-20.0, -10.0)   # bounds: free intercept, slope (as in compute_standard_calibration_metrics)
UB = (20.0, 15.0)

HEADER = (
    "# Supplementary: external calibration intercept/slope 95% CIs, ordinary vs class-stratified bootstrap\n"
    "# Source predictions: results/external_predictions.csv (relative to repository root; unchanged)\n"
    "# Point estimates: compute_standard_calibration_metrics (intercept with slope fixed at 1; slope with free intercept, L2 1e-4 toward 1)\n"
    "# Ordinary bootstrap: numpy RandomState(42), 1000 resamples of target rows with replacement, percentile 95% CI\n"
    "# Converged estimates at optimizer bounds (free intercept +/-20, slope -10/15) are included; none failed to converge\n"
    "# n_converged_at_bound_included = resamples whose slope fit reached a bound (free intercept or slope); repeated on both rows of an experiment\n"
    "# Stratified CI columns reproduce corrected_results/calibration_corrected_external.csv exactly\n"
)


def fit(y, p, eps=1e-6):
    """Same arithmetic as compute_standard_calibration_metrics, plus optimizer diagnostics.

    Intercept: root of sum(y - sigmoid(a + logit p)) = 0 with the slope fixed at 1 (Brent, bracket [-25, 25]).
    Slope: logistic fit logit P(Y=1) = a' + b*logit(p) with a free intercept a', L-BFGS-B with
    analytical gradient, a weak L2 penalty 0.5*1e-4*(b-1)^2 and bounds a' in [-20, 20], b in [-10, 15].
    """
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return dict(single_class=True)
    lg = np.log(p / (1 - p))

    def sf(a):
        z = np.clip(a + lg, -35, 35)
        return np.sum(y - 1 / (1 + np.exp(-z)))

    try:
        a = float(root_scalar(sf, bracket=[-25.0, 25.0], method="brentq").root)
        root_ok = True
    except Exception:
        a = 0.0
        root_ok = False

    def fg(th):
        arg = np.clip(th[0] + th[1] * lg, -35, 35)
        e = np.exp(arg)
        ph = e / (1 + e)
        return (np.sum(np.log1p(e) - y * arg) + 0.5 * 1e-4 * (th[1] - 1.0) ** 2,
                np.array([np.sum(ph - y), np.sum((ph - y) * lg) + 1e-4 * (th[1] - 1.0)]))

    r = minimize(fg, [0.0, 1.0], jac=True, method="L-BFGS-B", bounds=[(LB[0], UB[0]), (LB[1], UB[1])])
    at_lb = [bool(abs(r.x[k] - LB[k]) < 1e-6) for k in (0, 1)]
    at_ub = [bool(abs(r.x[k] - UB[k]) < 1e-6) for k in (0, 1)]
    return dict(single_class=False, root_ok=root_ok, intercept=round(a, 4), slope=round(float(r.x[1]), 4),
                success=bool(r.success),
                intercept_param_at_bound=at_lb[0] or at_ub[0], slope_at_bound=at_lb[1] or at_ub[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="path to the Research_Project repository")
    ap.add_argument("--out", default="calibration_ordinary_bootstrap.csv")
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    from scripts.corrections.r1_r2_calibration_internal_validation import (
        compute_standard_calibration_metrics as repo_cal)

    preds = pd.read_csv(os.path.join(args.repo, "results", "external_predictions.csv"))
    saved = pd.read_csv(os.path.join(args.repo, "corrected_results", "calibration_corrected_external.csv"))

    rows = []
    for eid, g in preds.groupby("experiment_id", sort=False):
        y = g.true_label.to_numpy()
        p = g.predicted_probability.to_numpy()
        tr, te, m = g.train_dataset.iloc[0], g.test_dataset.iloc[0], g.model.iloc[0]
        f0 = fit(y, p)
        o = repo_cal(y, p)
        s = saved[saved.experiment_id == eid].iloc[0]
        # point estimates must equal both the repository function and the saved results
        assert (f0["intercept"], f0["slope"]) == (o["calibration_intercept"], o["calibration_slope"])
        assert (f0["intercept"], f0["slope"]) == (s.external_calibration_intercept, s.external_calibration_slope)

        rng = np.random.RandomState(SEED)   # re-seeded for every experiment
        R = pd.DataFrame([fit(y[i], p[i]) for i in
                          (rng.choice(len(y), size=len(y), replace=True) for _ in range(N_RESAMPLES))])
        ok = (~R.single_class) & R.success & R.root_ok
        bnd = (R.intercept_param_at_bound | R.slope_at_bound) & ok
        for par, col, est, lo, hi, ref in [
            ("calibration_intercept", "intercept", f0["intercept"], s.cal_intercept_ci_lower, s.cal_intercept_ci_upper, 0.0),
            ("calibration_slope", "slope", f0["slope"], s.cal_slope_ci_lower, s.cal_slope_ci_upper, 1.0),
        ]:
            v = R.loc[ok, col]
            L, U = round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)
            rows.append(dict(
                experiment_id=eid, source_cohort=tr, target_cohort=te, model=m,
                n_target=len(y), n_events=int(y.sum()), n_nonevents=int((y == 0).sum()),
                parameter=par, point_estimate=est,
                stratified_ci_lower=lo, stratified_ci_upper=hi,
                ordinary_ci_lower=L, ordinary_ci_upper=U,
                width_ratio_ordinary_vs_stratified=round((U - L) / (hi - lo), 2),
                excludes_ideal_stratified=bool(lo > ref or hi < ref),
                excludes_ideal_ordinary=bool(L > ref or U < ref),
                n_resamples=N_RESAMPLES, n_used=int(ok.sum()),
                n_single_class=int(R.single_class.sum()), n_nonconverged=int((~R.success).sum()),
                n_root_failed=int((~R.root_ok).sum()), n_converged_at_bound_included=int(bnd.sum())))
    D = pd.DataFrame(rows)
    with open(args.out, "w", newline="") as fh:
        fh.write(HEADER + D.to_csv(index=False))
    print(f"wrote {args.out}: {len(D)} rows; min resamples used {D.n_used.min()}; "
          f"non-converged {D.n_nonconverged.sum()}; single-class {D.n_single_class.sum()}")


if __name__ == "__main__":
    main()
