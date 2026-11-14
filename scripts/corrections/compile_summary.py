"""
Compile Machine-Readable Corrected Results Summary (CSV & JSON)
==============================================================
Aggregates all headline corrected metrics across R1, R2, R3, R4, R5, R6 into
single canonical machine-readable tables.
"""

import os
import json
import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CORRECTED_DIR = os.path.join(ROOT_DIR, "corrected_results")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

def build_summary():
    records = []

    # -------------------------------------------------------------
    # R2: Internal Validation (Pooled OOF vs Old Fold-Mean)
    # -------------------------------------------------------------
    df_oof = pd.read_csv(os.path.join(CORRECTED_DIR, "internal_validation_pooled_oof.csv"))
    df_comp = pd.read_csv(os.path.join(CORRECTED_DIR, "internal_validation_comparison.csv"))

    for _, r in df_comp.iterrows():
        records.append({
            "correction_domain": "R2_Internal_Validation",
            "entity_or_experiment": f"{r['cohort']}_{r['model']}",
            "metric_name": r["metric"],
            "original_value": r["old_fold_mean"],
            "corrected_value": r["new_pooled_oof"],
            "delta_or_diff": r["absolute_delta"],
            "confidence_interval_95": f"[{r['new_ci_lower']:.4f}, {r['new_ci_upper']:.4f}]" if not np.isnan(r.get("new_ci_lower", np.nan)) else "N/A",
            "inference_or_status": "Confirmatory Pooled OOF",
            "source_file": "corrected_results/internal_validation_comparison.csv"
        })

    # -------------------------------------------------------------
    # R1: Calibration (External Validation Standardized Offsets)
    # -------------------------------------------------------------
    df_cal = pd.read_csv(os.path.join(CORRECTED_DIR, "calibration_corrected_external.csv"))
    for _, r in df_cal.iterrows():
        # Intercept
        records.append({
            "correction_domain": "R1_Calibration_Intercept",
            "entity_or_experiment": r["experiment_id"],
            "metric_name": "calibration_intercept_standard_offset_slope1",
            "original_value": np.nan,  # Original paper used non-standard / unanchored regression
            "corrected_value": r["external_calibration_intercept"],
            "delta_or_diff": np.nan,
            "confidence_interval_95": f"[{r['cal_intercept_ci_lower']:.4f}, {r['cal_intercept_ci_upper']:.4f}]",
            "inference_or_status": "Standard Cox/Steyerberg offset (slope=1)",
            "source_file": "corrected_results/calibration_corrected_external.csv"
        })
        # Slope
        records.append({
            "correction_domain": "R1_Calibration_Slope",
            "entity_or_experiment": r["experiment_id"],
            "metric_name": "calibration_slope_separate_logistic",
            "original_value": np.nan,
            "corrected_value": r["external_calibration_slope"],
            "delta_or_diff": np.nan,
            "confidence_interval_95": f"[{r['cal_slope_ci_lower']:.4f}, {r['cal_slope_ci_upper']:.4f}]",
            "inference_or_status": "Separately estimated calibration slope",
            "source_file": "corrected_results/calibration_corrected_external.csv"
        })
        # ECE
        records.append({
            "correction_domain": "R1_Calibration_ECE",
            "entity_or_experiment": r["experiment_id"],
            "metric_name": "expected_calibration_error_10bin",
            "original_value": np.nan,
            "corrected_value": r["external_ece"],
            "delta_or_diff": np.nan,
            "confidence_interval_95": f"[{r['ece_ci_lower']:.4f}, {r['ece_ci_upper']:.4f}]",
            "inference_or_status": "Adaptive 10-bin ECE with bootstrap CI",
            "source_file": "corrected_results/calibration_corrected_external.csv"
        })

    # -------------------------------------------------------------
    # R3: SVM SHAP Reanalysis (Exact 1024 Coalitions)
    # -------------------------------------------------------------
    df_svm_shap = pd.read_csv(os.path.join(CORRECTED_DIR, "svm_shap_rank_stability_corrected.csv"))
    for _, r in df_svm_shap.iterrows():
        records.append({
            "correction_domain": "R3_SVM_SHAP",
            "entity_or_experiment": r["experiment_id"],
            "metric_name": "spearman_rank_correlation",
            "original_value": r["old_heuristic_spearman_rho"],
            "corrected_value": r["corrected_spearman_rho"],
            "delta_or_diff": r["spearman_delta"],
            "confidence_interval_95": "Exact 1024 Coalitions (deterministic)",
            "inference_or_status": "Deterministic exact Shapley enumeration",
            "source_file": "corrected_results/svm_shap_rank_stability_corrected.csv"
        })
        records.append({
            "correction_domain": "R3_SVM_SHAP",
            "entity_or_experiment": r["experiment_id"],
            "metric_name": "kendall_rank_correlation",
            "original_value": r["old_heuristic_kendall_tau"],
            "corrected_value": r["corrected_kendall_tau"],
            "delta_or_diff": round(r["corrected_kendall_tau"] - r["old_heuristic_kendall_tau"], 4),
            "confidence_interval_95": "Exact 1024 Coalitions (deterministic)",
            "inference_or_status": "Deterministic exact Shapley enumeration",
            "source_file": "corrected_results/svm_shap_rank_stability_corrected.csv"
        })

    # -------------------------------------------------------------
    # R4: Dataset Shift (Standardized Scale-Invariant Wasserstein)
    # -------------------------------------------------------------
    df_shift = pd.read_csv(os.path.join(CORRECTED_DIR, "dataset_shift_relationships_standardized.csv"))
    for _, r in df_shift.iterrows():
        records.append({
            "correction_domain": "R4_Dataset_Shift",
            "entity_or_experiment": f"{r['train_dataset']} -> {r['test_dataset']}",
            "metric_name": "mean_standardized_wasserstein_distance",
            "original_value": r["mean_raw_wasserstein_distance"],
            "corrected_value": r["mean_standardized_wasserstein_distance"],
            "delta_or_diff": round(r["mean_standardized_wasserstein_distance"] - r["mean_raw_wasserstein_distance"], 4),
            "confidence_interval_95": "SD units (dimensionless)",
            "inference_or_status": "Scale-invariant source-standardized distance",
            "source_file": "corrected_results/dataset_shift_relationships_standardized.csv"
        })

    # -------------------------------------------------------------
    # R6: Missingness Sensitivity (Primary Pipeline & Small-Cell Guard)
    # -------------------------------------------------------------
    df_miss = pd.read_csv(os.path.join(CORRECTED_DIR, "missingness_synthesis_corrected.csv"))
    for _, r in df_miss.iterrows():
        records.append({
            "correction_domain": "R6_Missingness_Sensitivity",
            "entity_or_experiment": f"Pipeline_{r['regime']}",
            "metric_name": "median_delta_auc_percent",
            "original_value": 0.0,
            "corrected_value": r["median_delta_auc"],
            "delta_or_diff": 0.0,
            "confidence_interval_95": f"[{r['iqr_delta_auc']:.2f}% IQR]",
            "inference_or_status": f"Evaluable experiments: {r['evaluable_experiments']} (degenerate sets excluded)",
            "source_file": "corrected_results/missingness_synthesis_corrected.csv"
        })

    # -------------------------------------------------------------
    # R5: Integrated Synthesis (Cluster Bootstrap & Sensitivity)
    # -------------------------------------------------------------
    df_synth = pd.read_csv(os.path.join(CORRECTED_DIR, "integrated_correlations_corrected.csv"))
    for _, r in df_synth.iterrows():
        records.append({
            "correction_domain": "R5_Integrated_Synthesis",
            "entity_or_experiment": f"{r['analysis_tier']}: {r['comparison_name']}",
            "metric_name": "spearman_rho",
            "original_value": np.nan,
            "corrected_value": r["spearman_rho"],
            "delta_or_diff": np.nan,
            "confidence_interval_95": f"[{r['cluster_boot_ci_lower']}, {r['cluster_boot_ci_upper']}]" if not pd.isna(r.get("cluster_boot_ci_lower")) else f"[{r['standard_boot_ci_lower']}, {r['standard_boot_ci_upper']}]",
            "inference_or_status": f"Naive p={r['naive_p_value_uncorrected']} | Skipped boot: {r['bootstrap_skipped_resamples']}",
            "source_file": "corrected_results/integrated_correlations_corrected.csv"
        })

    summary_df = pd.DataFrame(records)

    csv_out = os.path.join(ROOT_DIR, "CORRECTED_RESULTS_SUMMARY.csv")
    json_out = os.path.join(ROOT_DIR, "CORRECTED_RESULTS_SUMMARY.json")

    summary_df.to_csv(csv_out, index=False)
    summary_df.to_json(json_out, orient="records", indent=2)

    print(f"[OK] Compiled {len(summary_df)} summary records.")
    print(f"[OK] Saved CSV to: {csv_out}")
    print(f"[OK] Saved JSON to: {json_out}")

if __name__ == "__main__":
    build_summary()
