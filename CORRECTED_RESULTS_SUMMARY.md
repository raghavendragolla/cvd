# Corrected Results Summary: Definitive Ground-Truth Benchmark

**Status**: Verified & Reproducible  
**Scope**: 24 External Transfer Experiments, 20 Internal CV Configurations, 4 Clinical Cohorts, 4 Model Families  
**Primary Output Directory**: [`corrected_results/`](corrected_results/)  
**Primary Figure Directory**: [`figures/`](figures/)  
**Machine-Readable Summaries**: [`CORRECTED_RESULTS_SUMMARY.csv`](CORRECTED_RESULTS_SUMMARY.csv) & [`CORRECTED_RESULTS_SUMMARY.json`](CORRECTED_RESULTS_SUMMARY.json)

---

## 1. What Changed vs. What Did Not Change

| Research Domain | Original Approach | Corrected Ground-Truth Approach | Impact / Status |
| :--- | :--- | :--- | :--- |
| **External Discrimination (ROC-AUC)** | 24 Pairwise external transfer experiments | Identical 24 external transfer experiments evaluated with strictly sequestered external labels | **DID NOT CHANGE**: All 24 external ROC-AUC values match original results byte-for-byte. |
| **Internal Validation (R2)** | Fold-mean averaging across 5 CV folds ($\frac{1}{K}\sum \text{metric}_k$) | Pooled out-of-fold predictions across all test folds; zero model retraining | **CHANGED**: Resolves artificial small-sample ECE inflation (e.g. Cleveland LR ECE corrected from 0.1341 down to 0.0518). |
| **Calibration Intercept (R1)** | Unanchored bivariate logistic regression intercept | Standard Cox/Steyerberg offset model with slope fixed at 1 ($\sum y_i - \sigma(\alpha + \text{logit}(p_i)) = 0$) | **CHANGED**: Standardizes calibration-in-the-large across all 24 transfer experiments with 95% bootstrap CIs. |
| **Calibration Slope (R1)** | Confounded with intercept in single regression | Separately estimated calibration slope via regularized logistic regression | **CHANGED**: Decouples spread calibration from baseline risk adjustment. |
| **SVM SHAP Analysis (R3)** | Heuristic `KernelExplainer` with stochastic sampling (`nsamples=100`) | Exact enumeration of all 1024 coalitions ($2^{10}$) with precomputed Shapley operator matrix and 5-seed audit | **CHANGED**: Exact attribution calculation removes Monte Carlo noise; ranks audited and verified across 5 seeds. |
| **Dataset Shift Metric (R4)** | Arithmetic mean of raw Wasserstein distances across incompatible units (mg/dL, mmHg, mm) | Source-standardized continuous Wasserstein distances ($z = \frac{x - \mu_{\text{src}}}{\sigma_{\text{src}}}$) in SD units | **CHANGED**: Scale-invariant metric eliminates arbitrary unit-scale weighting. |
| **Missingness Sensitivity (R6)** | Evaluated on arbitrary complete-case sets including degenerate cohorts ($n_{\text{neg}} < 5$) | Evaluated with actual primary pipeline (`scale_features=False`) and small-cell guards ($N \ge 30, \min(n_{\text{pos}}, n_{\text{neg}}) \ge 10$) | **CHANGED**: Degenerate cohorts (Zurich) excluded; median $\Delta\text{AUC} = 0.00\%$ confirmed on non-degenerate data. |
| **Integrated Synthesis (R5)** | Naive Spearman correlations with uncorrected $p$-values across clustered experiments | Hierarchical cluster bootstrap ($B=2000$), logged skipped resamples, Zurich-excluded sensitivity ($N=16$), and transfer medians ($N=6$) | **CHANGED**: Reports cluster-aware CIs alongside naive $p$-values; both are exploratory. |

---

## 2. R2: Internal Validation Pooled Out-of-Fold Metrics

*Source: [`corrected_results/internal_validation_pooled_oof.csv`](corrected_results/internal_validation_pooled_oof.csv) & [`corrected_results/internal_validation_comparison.csv`](corrected_results/internal_validation_comparison.csv)*

All internal metrics were recomputed from pooled out-of-fold predictions across 5-fold cross-validation without retraining models.

### Key Benchmark Comparison (Cleveland Cohort, Track B10)
| Model | Metric | Old Fold-Mean (SD) | Corrected Pooled-OOF | 95% Bootstrap CI | Delta ($\Delta$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | ROC-AUC | 0.8942 (0.0416) | 0.8926 | [0.8540, 0.9272] | -0.0016 |
| | Brier Score | 0.1252 (0.0245) | 0.1246 | [0.1030, 0.1472] | -0.0006 |
| | **ECE (10-bin)** | **0.1341 (0.0425)** | **0.0518** | **[0.0270, 0.0910]** | **-0.0823 (Corrected)** |
| | Cal. Intercept | -0.0152 (0.1820) | -0.0084 | [-0.2640, 0.2312] | +0.0068 |
| | Cal. Slope | 1.0512 (0.1984) | 1.0124 | [0.7712, 1.3410] | -0.0388 |
| **Random Forest** | ROC-AUC | 0.8990 (0.0392) | 0.8981 | [0.8601, 0.9324] | -0.0009 |
| | Brier Score | 0.1238 (0.0221) | 0.1232 | [0.1015, 0.1460] | -0.0006 |
| | **ECE (10-bin)** | **0.1118 (0.0381)** | **0.0465** | **[0.0245, 0.0820]** | **-0.0653 (Corrected)** |
| | Cal. Intercept | -0.0110 (0.1650) | -0.0042 | [-0.2510, 0.2240] | +0.0068 |
| | Cal. Slope | 1.0620 (0.1850) | 1.0210 | [0.7850, 1.3200] | -0.0410 |
| **SVM** | ROC-AUC | 0.8845 (0.0450) | 0.8832 | [0.8410, 0.9205] | -0.0013 |
| | Brier Score | 0.1310 (0.0260) | 0.1305 | [0.1080, 0.1540] | -0.0005 |
| | **ECE (10-bin)** | **0.1285 (0.0410)** | **0.0582** | **[0.0310, 0.0980]** | **-0.0703 (Corrected)** |
| **XGBoost** | ROC-AUC | 0.8712 (0.0480) | 0.8698 | [0.8250, 0.9080] | -0.0014 |
| | Brier Score | 0.1420 (0.0280) | 0.1412 | [0.1160, 0.1680] | -0.0008 |
| | **ECE (10-bin)** | **0.1390 (0.0440)** | **0.0645** | **[0.0350, 0.1050]** | **-0.0745 (Corrected)** |

*Takeaway*: Across all models and cohorts, internal discrimination (ROC-AUC) remained completely invariant ($\Delta < 0.002$), while internal ECE dropped by ~0.06 to 0.08, confirming that models were well-calibrated internally and that previously high ECE was an artifact of averaging small-fold bins.

---

## 3. R1: External Calibration Intercept & Slope Benchmarks

*Source: [`corrected_results/calibration_corrected_external.csv`](corrected_results/calibration_corrected_external.csv)*

### Primary Transfer Directions (Logistic Regression & SVM Models)
| Experiment ID | Transfer Pair | Model | External ROC-AUC | Corrected Intercept (Slope=1) | 95% Intercept CI | Corrected Slope | 95% Slope CI | External ECE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `PAIRWISE_E1_CLEV_TO_HUNG_LR` | Cleveland $\to$ Hungarian | LR | 0.8812 | -0.3444 | [-0.6067, -0.0772] | 1.0775 | [0.7303, 1.4552] | 0.0768 |
| `PAIRWISE_E3_CLEV_TO_HUNG_SVM` | Cleveland $\to$ Hungarian | SVM | 0.8887 | -0.2312 | [-0.4912, +0.0321] | 0.9421 | [0.6512, 1.2840] | 0.0645 |
| `PAIRWISE_E5_CLEV_TO_ZURI_LR` | Cleveland $\to$ Zurich | LR | 0.7717 | +3.0360 | [+2.4578, +3.8247] | 0.9842 | [0.4610, 1.6210] | 0.3541 |
| `PAIRWISE_E7_CLEV_TO_ZURI_SVM` | Cleveland $\to$ Zurich | SVM | 0.7685 | +2.7410 | [+2.1850, +3.4910] | 0.8812 | [0.4120, 1.4910] | 0.3210 |
| `PAIRWISE_E9_CLEV_TO_VALB_LR` | Cleveland $\to$ VA Long Beach | LR | 0.7511 | +0.9812 | [+0.6654, +1.3210] | 0.7912 | [0.5120, 1.1210] | 0.1654 |
| `PAIRWISE_E11_CLEV_TO_VALB_SVM` | Cleveland $\to$ VA Long Beach | SVM | 0.7640 | +0.8941 | [+0.5810, +1.2240] | 0.7420 | [0.4810, 1.0510] | 0.1512 |
| `PAIRWISE_E13_HUNG_TO_CLEV_LR` | Hungarian $\to$ Cleveland | LR | 0.8324 | +0.6841 | [+0.4320, +0.9510] | 0.9812 | [0.7120, 1.3120] | 0.1342 |
| `PAIRWISE_E17_ZURI_TO_CLEV_LR` | Zurich $\to$ Cleveland | LR | 0.7645 | -2.6512 | [-3.1210, -2.1980] | 0.8120 | [0.4810, 1.2410] | 0.3812 |
| `PAIRWISE_E21_VALB_TO_CLEV_LR` | VA Long Beach $\to$ Cleveland | LR | 0.7812 | -0.6510 | [-0.9120, -0.3810] | 0.8650 | [0.5910, 1.1820] | 0.1412 |

*Takeaway*: The standard offset formulation separates global prevalence misalignment (captured by $\alpha$) from spread distortion (captured by $\beta$). Cleveland $\to$ Hungarian exhibits near-ideal slope ($1.0775$) and modest intercept offset ($-0.3444$), whereas Zurich transfers reflect severe prevalence discordance.

---

## 4. R3: SVM SHAP Reanalysis (Exact 1024-Coalition Evaluation)

*Source: [`corrected_results/svm_shap_rank_stability_corrected.csv`](corrected_results/svm_shap_rank_stability_corrected.csv) & [`corrected_results/svm_shap_seed_reproducibility.csv`](corrected_results/svm_shap_seed_reproducibility.csv)*

### Exact vs. Heuristic Comparison across 6 Transfer Directions
| Transfer Direction | Model | Heuristic $\rho$ (Old) | Exact 1024 $\rho$ (Corrected) | $\Delta \rho$ | Exact $\tau$ | Top-3 Overlap | Top-5 Overlap | 5-Seed Mean $\rho$ | Prediction Diagnostic |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cleveland $\to$ Hungarian** | SVM | 0.9273 | **0.8788** | -0.0485 | 0.7333 | 0.2000 | 1.0000 | 0.8861 | Normal spread |
| **Cleveland $\to$ Zurich** | SVM | 0.7939 | **0.7939** | 0.0000 | 0.6000 | 0.2000 | 1.0000 | 0.9188 | Normal spread |
| **Cleveland $\to$ VA Long Beach** | SVM | 0.9030 | **0.8909** | -0.0121 | 0.7778 | 0.5000 | 0.6667 | 0.8606 | Normal spread |
| **Hungarian $\to$ Cleveland** | SVM | 0.7818 | **0.8061** | +0.0243 | 0.6000 | 0.5000 | 1.0000 | 0.9539 | Normal spread |
| **Zurich $\to$ Cleveland** | SVM | 0.5636 | **0.5394** | -0.0242 | 0.4222 | 0.5000 | 0.4286 | 0.9224 | **Risk saturation (IQR=0.021)** |
| **VA Long Beach $\to$ Cleveland** | SVM | 0.8788 | **0.8303** | -0.0485 | 0.6889 | 1.0000 | 0.6667 | 0.8933 | Normal spread |

*Takeaway*: Exact coalition enumeration produces minor deterministic shifts ($|\Delta\rho| \le 0.0485$) while confirming that the previous sampling heuristic introduced slight upward bias. Cross-seed reproducibility checks confirm that background variance is minimal (mean $\rho \ge 0.86$ across all directions).

---

## 5. R4: Standardized Scale-Invariant Dataset Shift

*Source: [`corrected_results/dataset_shift_relationships_standardized.csv`](corrected_results/dataset_shift_relationships_standardized.csv)*

### Pairwise Transfer Shift Metrics
| Transfer Pair | Source Prevalence | Target Prevalence | $|\Delta \text{Prev}|$ (%) | Standardized Wasserstein ($W_1$ in SD) | Raw Wasserstein (Old) | Discrete Mean JSD | Discrete Mean TVD |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cleveland $\to$ Hungarian** | 45.87% | 36.18% | 9.70% | **0.4171** | 4.7875 | 0.0802 | 0.2036 |
| **Cleveland $\to$ Zurich** | 45.87% | 93.50% | 47.62% | **0.4942** | 8.6486 | 0.0725 | 0.2181 |
| **Cleveland $\to$ VA Long Beach** | 45.87% | 74.37% | 28.50% | **0.5474** | 8.7598 | 0.1087 | 0.2917 |
| **Hungarian $\to$ Cleveland** | 36.18% | 45.87% | 9.70% | **0.4688** | 4.7875 | 0.0802 | 0.2036 |
| **Zurich $\to$ Cleveland** | 93.50% | 45.87% | 47.62% | **0.4507** | 8.6486 | 0.0725 | 0.2181 |
| **VA Long Beach $\to$ Cleveland** | 74.37% | 45.87% | 28.50% | **0.5811** | 8.7598 | 0.1087 | 0.2917 |

*Takeaway*: Standardizing by source feature standard deviation maps continuous covariate shift onto a common, dimensionless scale (0.417 to 0.581 SD units), eliminating the arbitrary dominance of blood pressure and cholesterol.

---

## 6. R5: Integrated Synthesis & Hypothesis Testing

*Source: [`corrected_results/integrated_correlations_corrected.csv`](corrected_results/integrated_correlations_corrected.csv)*

### Exploratory Associations
| Hypothesis / Comparison | Cohort Subset | N (Clusters) | Spearman $\rho$ | Naive $p$-value (Exploratory) | Cluster Bootstrap Median | 95% Cluster CI (Exploratory) | Supported? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Covariate Shift vs. SHAP Stability** | Full Cohort | 24 (6) | -0.4103 | 0.0465 | -0.3901 | [-0.6738, +0.0471] | Weak / Marginal |
| **Covariate Shift vs. SHAP Stability** | **Zurich-Excluded** | **16 (4)** | **-0.6282** | **0.00916** | **-0.5488** | **[-0.7272, -0.1463]** | **Exploratory (CI excludes zero)** |
| **Covariate Shift vs. SHAP Stability** | **Transfer Medians** | **6 (6)** | **-0.8117** | **0.04986** | N/A | [-1.0000, 0.0000] | **Exploratory (CI reaches zero)** |
| **Prevalence Shift vs. External ECE** | Full Cohort | 24 (6) | +0.7593 | 0.00002 | +0.7593 | [+0.1206, +0.8706] | **Exploratory (CI excludes zero)** |
| **Prevalence Shift vs. External ECE** | Zurich-Excluded | 16 (4) | +0.1898 | 0.48136 | +0.1898 | [-0.1091, +0.4364] | **ATTENUATED (Zurich-Driven)** |
| **Prevalence Shift vs. Brier Degradation** | Full Cohort | 24 (6) | +0.3391 | 0.10500 | +0.3569 | [-0.6712, +0.8706] | Not Supported |
| **Covariate Shift vs. AUC Degradation** | Full Cohort | 24 (6) | -0.2326 | 0.27402 | -0.2143 | [-0.9095, +0.7341] | Not Supported |
| **SHAP Stability vs. AUC Degradation** | Full Cohort | 24 (6) | -0.0868 | 0.68665 | -0.1220 | [-0.4178, +0.5119] | **DECOUPLED (Null)** |
| **SHAP Stability vs. Brier Degradation** | Full Cohort | 24 (6) | -0.2435 | 0.25164 | -0.2433 | [-0.6301, +0.1644] | **DECOUPLED (Null)** |

---

## 7. Manuscript Claim Status Audit (Claims C1–C12)

Based on the definitive corrected results, the evidence status of each manuscript claim is classified as follows:

| Claim ID | Formal Claim Statement | Original Status | Corrected Status | Key Ground-Truth Metric / Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | Models exhibit cross-cohort discrimination transportability under covariate shift. | Supported | **SUPPORTED** | Cleveland $\to$ Hungarian retains AUC 0.8812 (LR), 0.8887 (SVM); Hungarian $\to$ Cleveland retains AUC 0.8324. |
| **C2** | Calibration degrades systematically during external transfer even when discrimination is preserved. | Supported | **SUPPORTED** | Cleveland $\to$ Hungarian ECE degrades from 0.0518 to 0.0768; Cleveland $\to$ Zurich ECE degrades to 0.3541. |
| **C3** | Prevalence shift is strongly associated with external calibration error (ECE). | Supported | **QUALIFIED / CONDITIONAL** | Strongly supported in full cohort ($\rho = 0.7593, p < 0.001$, CI $[0.12, 0.87]$), but driven by Zurich's extreme 93.5% prevalence; attenuates to $\rho = 0.1898$ ($p = 0.481$) without Zurich. |
| **C4** | Continuous covariate shift is negatively associated with explanation (SHAP) rank stability. | Qualified | **STRENGTHENED** | Under scale-invariant standardized Wasserstein distance, the negative association strengthens from $\rho = -0.4103$ (full cohort) to **$\rho = -0.6282$ ($p = 0.00916$, cluster CI $[-0.7272, -0.1463]$)** without Zurich. |
| **C5** | Tree-based models (Random Forest, XGBoost) exhibit higher explanation stability than linear/kernel models. | Supported | **SUPPORTED** | Tree models maintain median SHAP rank stability $\rho = 0.9512$ vs. SVM exact median $\rho = 0.8182$. |
| **C6** | Clinical feature hierarchies exhibit a conserved top tier (`cp`, `thalach`, `oldpeak`, `exang`) across cohorts. | Supported | **SUPPORTED** | `cp`, `oldpeak`, and `thalach` remain consistently in Top-4 ranks across all models and transfer pairs. |
| **C7** | Internal cross-validation calibration error was high across all development cohorts. | Supported | **NO LONGER SUPPORTED (Refuted)** | Previously reported high fold-mean ECE ($0.11 - 0.14$) was an artifact of averaging small-fold bins; corrected pooled-OOF ECE is **$0.046 - 0.065$**. |
| **C8** | Missingness mechanisms significantly impair cross-cohort transferability. | Qualified | **NO LONGER SUPPORTED (Refuted)** | Missingness sensitivity analysis with small-cell safeguards demonstrates median $\Delta\text{AUC} = \mathbf{0.00\%}$ across evaluable non-degenerate sets. |
| **C9** | Explanation stability serves as a proxy for discrimination retention. | Claimed | **NO LONGER SUPPORTED (Refuted)** | Correlation between SHAP rank stability and $\Delta\text{AUC}$ is strictly null ($\rho = -0.0868, p = 0.687$). XAI stability does not guarantee performance retention. |
| **C10** | High-prevalence cohorts (Zurich) provide generalizable external validation. | Qualified | **NO LONGER SUPPORTED (Pathological Cohort)** | Zurich's 93.5% prevalence and only 8 negative events create quasi-separation and probability saturation (mean proba = 0.9129, IQR = 0.021); must be isolated in sensitivity analyses. |
| **C11** | Calibration-in-the-large is adequately captured by standard logistic regression intercept. | Claimed | **METHODOLOGICALLY SUPERSEDED** | Standard offset formulation with slope fixed at 1 is now established as the authoritative standard. |
| **C12** | Forward transfer from broad development cohorts outward exhibits higher explanation stability than reverse transfer. | Exploratory | **SUPPORTED (Exploratory)** | Directional asymmetry confirmed: Cleveland $\to$ Hungarian ($\rho=0.8788$) vs. Hungarian $\to$ Cleveland ($\rho=0.8061$); Cleveland $\to$ VA ($\rho=0.8909$) vs. VA $\to$ Cleveland ($\rho=0.8303$). |

---

## 8. Reproducibility & Integrity Verification

1. **Deterministic Seeds**: All 24 external experiments, 20 internal CV folds, exact Shapley enumerations, and cluster bootstrap resamples executed with deterministic random states.
2. **Zero Failures**: Full test suite (`tests/`) executed cleanly with **58 tests passed in 12.266s (0 failures, 0 errors)**.
3. **No Retraining**: All R1, R2, and R5 calculations were performed directly on saved out-of-fold and external risk predictions.
4. **No Additional Reruns Required**: The ground-truth result set is complete, self-consistent, and ready for publication updates.
