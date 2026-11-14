# PHASE 9 STATISTICAL PROTOCOL: INTEGRATED STATISTICAL SYNTHESIS & EVIDENCE CONSOLIDATION

**Project**: Beyond Accuracy: Cross-Dataset Generalization, Calibration and Explanation Stability for Explainable Heart Disease Prediction  
**Status**: Pre-Analysis Locked Protocol (Phase 9)  
**Date**: September 2026  
**Auditor**: Independent Quantitative Methodology Audit  

---

## 1. Objective & Scope

This protocol specifies the quantitative integration and evidence synthesis across the empirical results obtained in Phases 5 through 8 of the research project.

The objective of Phase 9 is **NOT** to train new models, search for hyperparameters, discover "winning" architectures, or recalibrate models on external data. The purpose is to systematically analyze the relationships among:
1. Continuous covariate shift (measured via Wasserstein distance $W_1$)
2. Target label prevalence shift ($|\Delta\text{Prevalence}|$)
3. Discrimination transport degradation ($\Delta\text{AUC} = \text{External AUC} - \text{Internal AUC}$)
4. Calibration transport deterioration ($\Delta\text{Brier} = \text{External Brier} - \text{Internal Brier}$, and external ECE)
5. Explanation instability (SHAP global feature attribution rank stability $\rho$)
6. Demographic subgroup disparities (sex and age disparities from Phase 8)
7. Missing-data handling pipeline sensitivity (from Phase 8)

All analyses are conducted on pre-existing, audited outputs from Phases 5–8 without data alteration or post-hoc threshold fishing.

---

## 2. Primary Statistical Unit & Clustered Dependence Structure

### 2.1 Primary Unit of Observation
The primary unit of statistical observation is the:
$$\text{MODEL} \times \text{DIRECTED TRANSFER EXPERIMENT}$$

Across the 4 clinical cohorts (Cleveland, Hungarian, Zurich, VA Long Beach), 6 pairwise directed transfer directions were evaluated in Phase 5 for each of the 4 locked model families (Logistic Regression, Random Forest, Support Vector Machine, and XGBoost):
1. $\text{Cleveland} \rightarrow \text{Hungarian}$ ($N=4$ models)
2. $\text{Cleveland} \rightarrow \text{Zurich}$ ($N=4$ models)
3. $\text{Cleveland} \rightarrow \text{VA Long Beach}$ ($N=4$ models)
4. $\text{Hungarian} \rightarrow \text{Cleveland}$ ($N=4$ models)
5. $\text{Zurich} \rightarrow \text{Cleveland}$ ($N=4$ models)
6. $\text{VA Long Beach} \rightarrow \text{Cleveland}$ ($N=4$ models)

Total observations: $N = 24$.

### 2.2 Clustered Dependence Structure
These 24 observations **MUST NOT** be treated as independent and identically distributed (i.i.d.) observations from 24 distinct clinical environments. They exhibit pronounced hierarchical clustering:
- **Cohort Clustering**: Multiple models are trained on the identical source cohort (e.g., 12 models trained on Cleveland) and tested on the identical target cohort.
- **Directional Clustering**: The 4 models within a transfer direction share identical covariate shift distributions and target prevalence shifts.
- **Model Architecture Clustering**: The same algorithm (e.g., XGBoost) is evaluated across 6 transfer pairs.

To prevent inflated statistical confidence from naive i.i.d. assumptions, this protocol establishes a two-tiered analysis strategy:
1. **Experiment-Level Descriptive Analysis ($N=24$)**: Comprehensive scatter and rank-correlation analysis capturing the empirical behavior across all models and transfers.
2. **Transfer-Direction Aggregated Sensitivity Analysis ($N=6$)**: Aggregation of the 4 models within each transfer direction (using median values), testing associations at the cluster level. While recognizing that $N=6$ has limited statistical power, it eliminates intra-cluster correlation.

---

## 3. Prespecified Estimands

### Estimand 1: Discrimination Transport ($\Delta\text{AUC}$)
$$\Delta\text{AUC} = \text{External ROC-AUC} - \text{Matched Internal CV ROC-AUC}$$
- Negative values indicate external discrimination degradation.
- Summary statistics: Median, Interquartile Range (IQR), Minimum, Maximum, reported across all 24 experiments, by model family, and by transfer direction.
- Absolute external ROC-AUC is retained and reported alongside degradation.
- **Constraint**: Models shall not be ranked or declared "superior" based on $\Delta\text{AUC}$.

### Estimand 2: Calibration Transport ($\Delta\text{Brier}$, External ECE)
$$\Delta\text{Brier} = \text{External Brier Score} - \text{Matched Internal CV Brier Score}$$
- Positive values indicate worsening mean squared probability error.
- External Expected Calibration Error (ECE), calibration slope, and calibration intercept are reported.
- Calibration intercept shift ($\Delta\text{Intercept} = \text{External Intercept} - \text{Internal Intercept}$) and slope shift ($\Delta\text{Slope} = \text{External Slope} - \text{Internal Slope}$) quantify systematic under/over-estimation and probability spread.

### Estimand 3: Target Prevalence Divergence ($|\Delta\text{Prevalence}|$)
$$|\Delta\text{Prevalence}| = |\text{Prevalence}_{\text{test}} - \text{Prevalence}_{\text{train}}| \times 100\%$$
- Evaluates the baseline prevalence gap between source and target patient populations.

### Estimand 4: Continuous Covariate Shift (Mean $W_1$)
$$\overline{W_1} = \frac{1}{K} \sum_{k=1}^K W_1(P_{\text{train}, k}, P_{\text{test}, k})$$
- Calculated as the mean 1-Wasserstein distance across all Track B continuous and ordinal clinical features, as computed and audited in Phase 7.

### Estimand 5: Explanation Stability (SHAP Spearman $\rho$)
$$\rho_{\text{SHAP}} = \text{Spearman Rank Correlation between Development and External Mean } |\text{SHAP}|$$
- Measures preservation of global feature attribution ranking under cross-cohort transport, as computed and audited in Phase 6.

---

## 4. Locked Analysis Set & Hypotheses

To eliminate $p$-value fishing and post-hoc data mining, the analysis set is strictly locked into Primary, Secondary, and Robustness tiers:

```mermaid
graph TD
    subgraph Primary Associations
        A[Prevalence Shift |ΔPrev|] -->|Locked Primary 1| B[External ECE]
        A -->|Locked Primary 2| C[Brier Degradation ΔBrier]
        D[Covariate Shift Mean W1] -->|Locked Primary 3| E[AUC Degradation ΔAUC]
        D -->|Locked Primary 4| F[SHAP Stability ρ]
    end
    subgraph Secondary Associations
        F -->|Locked Secondary 5| E
        F -->|Locked Secondary 6| C
    end
    subgraph Robustness & Sensitivity
        G[Zurich Exclusion N=16]
        H[Transfer-Level Aggregation N=6]
        I[Subgroup Disparity Synthesis]
        J[Missingness Sensitivity]
    end
```

### 4.1 Primary Associations (Locked Hypotheses)
1. **Prevalence Shift vs. External ECE**:
   $$\mathcal{H}_1: \text{Spearman } \rho(|\Delta\text{Prevalence}|, \text{External ECE}) > 0$$
   *Rationale*: A mismatch between development base-rate and external base-rate induces systematic probability drift, driving up ECE.
2. **Prevalence Shift vs. Brier Degradation ($\Delta\text{Brier}$)**:
   $$\mathcal{H}_2: \text{Spearman } \rho(|\Delta\text{Prevalence}|, \Delta\text{Brier}) > 0$$
   *Rationale*: Calibration degradation directly inflates Brier score.
3. **Covariate Shift vs. Discrimination Degradation ($\Delta\text{AUC}$)**:
   $$\mathcal{H}_3: \text{Spearman } \rho(\overline{W_1}, \Delta\text{AUC}) < 0$$
   *Rationale*: Greater input distribution divergence degrades rank discrimination.
4. **Covariate Shift vs. Explanation Stability ($\rho_{\text{SHAP}}$)**:
   $$\mathcal{H}_4: \text{Spearman } \rho(\overline{W_1}, \rho_{\text{SHAP}}) < 0$$
   *Rationale*: Covariate shift forces models to rely on altered feature subspaces in the target domain, perturbing attribution rankings.

### 4.2 Secondary Associations
5. **SHAP Stability vs. Discrimination Degradation ($\Delta\text{AUC}$)**: Test whether models with preserved global explanations exhibit less discrimination loss.
6. **SHAP Stability vs. Brier Degradation ($\Delta\text{Brier}$)**: Test whether explanation stability correlates with calibration preservation.

### 4.3 Robustness & Sensitivity Analyses
7. **Zurich Cohort Exclusion**: Repetition of Primary Analyses 1–4 excluding all Zurich-related transfers (4 transfers remain, $N=16$ experiments).
8. **Transfer-Direction Level Aggregation**: Evaluation of Primary Analyses 1–4 at the cluster level ($N=6$).
9. **Subgroup Disparity Synthesis**: Non-parametric summary of sex and age disparities from Phase 8.
10. **Missingness Pipeline Sensitivity**: Evaluation of $\Delta\text{AUC}$ and $\Delta\text{Brier}$ across imputation regimes from Phase 8.

---

## 5. Statistical Inference & Cluster-Aware Bootstrap

### 5.1 Correlation Statistic
The non-parametric **Spearman rank-order correlation coefficient ($\rho$)** is the primary correlation statistic, guarding against non-linearities and extreme values.

### 5.2 Cluster-Aware Resampling ($B=2000$, Seed=42)
Because experiments within the same transfer direction share identical covariate shift and prevalence values, naive bootstrap resampling of individual rows treats non-independent observations as independent, producing artificially narrow confidence intervals.

**Cluster Bootstrap Algorithm**:
1. Identify the 6 distinct transfer clusters: $C_1, \dots, C_6$, where each cluster $C_j$ contains 4 model experiments.
2. For $b = 1, \dots, B$ ($B=2000$):
   a. Resample 6 clusters with replacement from $\{C_1, \dots, C_6\}$.
   b. Concatenate all rows from the resampled clusters (yielding 24 experiment observations).
   c. Compute the Spearman rank correlation $\rho^{(b)}$ on the concatenated sample.
3. Compute the 95% bootstrap confidence interval using the empirical percentiles:
   $$[\text{CI}_{2.5\%}, \text{CI}_{97.5\%}] = [\text{Quantile}(\rho^*, 0.025), \text{Quantile}(\rho^*, 0.975)]$$

*Methodological Caveat*: With only $G=6$ clusters, cluster-bootstrap intervals can be wide and variable. Both the cluster-aware bootstrap CI and standard percentile bootstrap CI shall be reported transparently.

---

## 6. Prespecified Sensitivity Protocols

### 6.1 Zurich Exclusion Protocol
- **Rationale**: The Zurich cohort exhibits extreme clinical characteristics: small sample size ($N=146$, only 123 in Track B), high target prevalence (76.42%), zero female coronary patients in the older age strata, and unmeasured features in Track A. In Phase 5, transfers involving Zurich exhibited extreme degradation or baseline differences.
- **Execution**: Re-evaluate Associations 1–4 removing:
  - $\text{Cleveland} \rightarrow \text{Zurich}$ (4 experiments)
  - $\text{Zurich} \rightarrow \text{Cleveland}$ (4 experiments)
- $N=16$ remaining pairwise experiments across 4 transfer directions.

### 6.2 Phase 8 Subgroup Synthesis Protocol
- Do **NOT** pool subgroup cells into the $N=24$ regression or correlation matrix.
- Report median and IQR for:
  - Sex disparities: $|\Delta\text{AUC}|$, $|\Delta\text{Brier}|$, $|\Delta\text{ECE}|$ between males and females across the 24 transfers.
  - Age disparities: $|\Delta\text{AUC}|$, $|\Delta\text{Brier}|$, $|\Delta\text{ECE}|$ across $<50$, $50-64$, and $\ge 65$ strata.
- Small-cell samples (e.g. Zurich female $N=10$) are reported descriptively without inferential claims.

### 6.3 Phase 8 Missingness Synthesis Protocol
- Evaluate sensitivity to missing data handling across:
  1. Primary development-fitted KNN imputation (baseline)
  2. Test complete-case evaluation
  3. Full complete-case training and evaluation
  4. Missingness indicator augmentation pipeline
- Compute $\Delta\text{AUC}_{\text{regime}} = \text{AUC}_{\text{regime}} - \text{AUC}_{\text{primary}}$ and $\Delta\text{Brier}_{\text{regime}} = \text{Brier}_{\text{regime}} - \text{Brier}_{\text{primary}}$.
- Confirm whether imputation choice alters cross-dataset conclusions.

---

## 7. Prohibited Analytical Practices

The following actions are explicitly prohibited in Phase 9:
1. **No Model Selection or Ranking**: No algorithm shall be designated "best" or "recommended."
2. **No Causal Language**: Words such as "causes," "proves," "drives," or "leads to" are prohibited when interpreting observational cross-dataset correlations.
3. **No External Label Leakage**: No post-hoc tuning, re-thresholding, or retraining.
4. **No Unplanned Post-Hoc Tests**: Only the 6 locked primary/secondary correlations and prespecified sensitivities are evaluated.
5. **No Data Masking**: All 24 individual experiments must be plotted and tabulated; Zurich must be explicitly visualized.

---

## 8. Reproducibility & Output Artifacts

The execution script `experiments/exp_integrated_synthesis.py` must programmatically generate:
- `results/integrated_estimands.csv`
- `results/integrated_correlations.csv`
- `results/integrated_cluster_summary.csv`
- `results/subgroup_synthesis.csv`
- `results/missingness_synthesis.csv`
- `results/phase9_manifest.json`
- 6 figures in `figures/integrated_synthesis/` at $\ge 300\text{ DPI}$.

All code must pass unit tests in `tests/test_integrated_synthesis.py` and run within the existing repository virtual environment.
