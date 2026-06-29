# Data Analysis Methodology Overview

**Problem framing**: prediction, classification, optimization, control, explanation, dimensionality reduction, and related goals.

---

## Pipeline at a Glance

| Phase | Steps |
|-------|--------|
| **Data overview** | Missing rate → descriptive statistics (mean, median, mode, range, variance, SD, quantiles, IQR, skewness, kurtosis) |
| **Visualization** | Histograms, box plots, scatter plot matrix, correlation heatmap |
| **Preprocessing** | Cleaning → transformation → dimensionality reduction |
| **EDA + inference** | Distribution tests → correlation → hypothesis tests → dimension analysis |

### Extended toolkit (reference)

1. **Descriptive & distributional**: skewness, kurtosis, KDE; covariance, Mahalanobis distance; Pearson / Spearman / Kendall / partial correlation  
2. **Inferential**: z/t-tests, F-tests, chi-square; Wilcoxon, Mann-Whitney, Kruskal-Wallis, Friedman; Bonferroni / FDR  
3. **ANOVA**: one-way, two-way, repeated measures, MANOVA  
4. **Regression diagnostics**: VIF, Breusch-Pagan, Cook's distance, DFFITS, leverage  
5. **Reliability**: Cronbach's α, ICC  
6. **Dimension analysis**: EFA, CFA, MDS  

---

# Phase 1: Data Overview

## 1. Missing rate

**Missing count / total sample size**

Consider: (1) business importance, (2) missing mechanism (MCAR/MAR/MNAR).

| Missing rate | Action |
|--------------|--------|
| &lt; 5% | Drop rows with missing values |
| 5% – 20% | Impute (median / mode) |
| &gt; 20% | Treat as unknown category |
| &gt; 40% | Drop the column |

## 2. Skewness & kurtosis

| Skewness (symmetry) | Kurtosis (tail weight) | Decision |
|---------------------|------------------------|----------|
| −0.5 to 0.5 (near symmetric) | ≈ 3 (or 0 in Fisher form) | Use **mean**; parametric tests OK |
| 0.5–1.0 or −1.0 to −0.5 (moderate) | &gt; 3 (heavy tails) | Prefer **median**; consider transforms; **do not** casually drop extremes |
| &gt; 1.0 or &lt; −1.0 (severe) | ≫ 3 (very heavy tails) | **Must** use median; transform (log, sqrt) or nonparametric tests; extreme boxplot points may be normal in business |

## 3. Central tendency & variability

1. **Extremes**: quick check for obvious data errors  
2. **Standard deviation**: if always 0 → drop column  
3. **CV** (SD / mean): compare volatility across different units  

| CV &lt; 0.1 | CV &gt; 1 | CV &gt; 5 |
|------------|---------|---------|
| Stable | Highly volatile | Possible contamination — revisit outliers |

## 4. Quantiles & IQR

- Q1 (25%), Q3 (75%), IQR = Q3 − Q1  
- Outlier fence: **[Q1 − 1.5×IQR, Q3 + 1.5×IQR]**  
- If kurtosis is normal: points outside fence → likely **dirty data**  
- If kurtosis is very high: may be **high-value customers** — clean with care  

---

# Phase 2: Visualization

| Target | Priority | Chart | Question answered | Next step |
|--------|----------|-------|-------------------|-----------|
| Univariate | **Required** | Histogram + box plot | Skew/kurtosis, visual outliers | Severe skew → transform; many box outliers → outlier policy |
| Univariate | Optional | Violin plot | Finer distribution shape | Bimodal / hourglass → subgroup analysis |
| Univariate | Optional | Q-Q plot | Normality | Strong deviation → nonparametric tests |
| Bivariate | **Required** | Scatter matrix | Linear / nonlinear / none | Curves → Spearman; consider polynomial regression |
| Bivariate | **Required** | Correlation heatmap | Strength of associations | \|r\| &gt; 0.8 → multicollinearity; drop one or PCA |
| Categorical vs numeric | Optional | Grouped box/violin | Group differences | Separated boxes → t-test / ANOVA |
| Categorical vs categorical | Optional | Mosaic plot | Cross-tab pattern | Large differences → chi-square likely significant |
| Time series | If dates exist | Line chart | Trends, seasonality | Trend → differencing for stationarity |
| Time series | Optional | ACF | Autocorrelation | Slow decay → differencing; ARIMA candidate |
| Model diagnostics | Later | Residual plot | Error pattern | Funnel shape → heteroscedasticity |
| Model diagnostics | Later | PCA loadings | Variable contribution to PCs | Interpret components |

---

# Phase 3: Preprocessing

## 3.1 Cleaning

### Duplicates
Compare total rows vs unique IDs: drop exact duplicates; investigate partial duplicates manually.

### Missing values (aligned with Phase 1)

| Missing rate | Mechanism | Type | Action |
|--------------|-----------|------|--------|
| &lt; 5% | Random | Any | Drop rows |
| 5%–20% | Random | Numeric | Impute |
| 5%–20% | Non-random | Numeric | Unknown category |
| &gt; 20% | Random | Numeric | Impute |
| &gt; 20% | Non-random | Numeric / categorical | Unknown category |
| Any | — | Categorical | Unknown category |
| &gt; 40% | — | — | Drop column |

**Imputation methods (summary)**

| Method | When |
|--------|------|
| Median | Numeric, skew &gt; 1 |
| Mean | Numeric, skew ∈ [−0.5, 0.5] |
| Mode | Categorical or highly concentrated discrete |
| Fixed value | Clear business rule (e.g. empty stock → 0) |
| Forward / backward fill | Time series |
| Linear interpolation | Trending time series |
| Business rule | Derived from equations (price × qty) |
| Regression / KNN / MI | Higher missing rates, rich covariates |

**Tip**: add a flag column (e.g. `income_was_imputed`) before imputing.

### Outliers

| Type | Signal | Action |
|------|--------|--------|
| Obvious error | Impossible values, far outside IQR | Fix or delete |
| True extremes | Kurtosis &gt; 5, many boxplot fliers | **Keep**; use log transform for modeling |
| Business cap | e.g. duration &gt; 24h | Winsorize to cap |

### Format & logic
- Standardize dates, strip/lowercase strings  
- Logic checks: e.g. "ordered" but amount = 0 → delete or set missing  

## 3.2 Transformation

### Distribution correction (skewness)

| Skewness | Method | Formula | Notes |
|----------|--------|---------|-------|
| &gt; 1 (right) | Log | ln(x) or ln(x+1) | Use +1 if zeros exist |
| Still skewed after log | Sqrt | sqrt(x) | Milder than log |
| &lt; −1 (left) | Square | x² | Stretch left tail |
| Any severe skew | Box-Cox | scipy auto λ | Recommended default |

**Post-check**: skewness must fall in **−0.5 to 0.5**; escalate transform if not.

### Scaling

| Method | Formula | When |
|--------|---------|------|
| Z-score | (x − μ) / σ | Default for regression, PCA, clustering; robust to outliers vs min-max |
| Min-Max | (x − min) / (max − min) | No extreme outliers; NN / bounds [0,1] required |

### Encoding
- Ordinal → label encoding (0, 1, 2…)  
- Nominal → one-hot (watch cardinality explosion)  

## 3.3 Dimensionality reduction

**When**: &gt; 20 predictors; many \|r\| &gt; 0.8 pairs; need 2D visualization for clusters.

| Method | Use | Pros / cons |
|--------|-----|-------------|
| **PCA** | Default compression | Fast, rigorous; components hard to interpret |
| **t-SNE / UMAP** | Visualization only | Great clusters; not for scoring new data |

---

# Phase 4: EDA + Statistical Inference

## Workflow 1 — Eligibility checks

| Check | Method | Rule |
|-------|--------|------|
| Normality | Q-Q + Shapiro-Wilk | n &gt; 5000: Shapiro too sensitive — trust Q-Q |
| Homogeneity | Levene | p &lt; 0.05 → Welch t-test / Welch ANOVA |
| Sample size | Per group | Prefer n &gt; 30; if n &lt; 30 and non-normal → nonparametric only |

If non-normal **and** heterogeneous variance → **nonparametric route** (safe default).

## Workflow 2 — Group comparisons

| Groups | Data | Test | After significance (p &lt; 0.05) |
|--------|------|------|--------------------------------|
| 2 | Normal + equal var | Independent t-test | Cohen's d (0.2 / 0.5 / 0.8) |
| 2 | Normal + unequal var | Welch t-test | Cohen's d |
| 2 | Non-normal | Mann-Whitney U | Rank-biserial r (0.1 / 0.3 / 0.5) |
| ≥ 3 | Normal + equal var | One-way ANOVA | **Tukey HSD** + η² (0.01 / 0.06 / 0.14) |
| ≥ 3 | Non-normal | Kruskal-Wallis | Dunn + Bonferroni |

**Pitfall**: ANOVA significant ≠ all pairs differ — always run post-hoc (Tukey).

## Workflow 3 — Associations

| Data | Correlation | Follow-up |
|------|-------------|-----------|
| Linear, continuous | Pearson | 95% CI, R²; CI includes 0 → not significant |
| Nonlinear / outliers / ranks | Spearman | Same CI discipline |
| Two categorical | Chi-square | Phi or Cramér's V; Fisher if expected &lt; 5 |

**Partial correlation**: control confounders before claiming X–Y linkage.

## Workflow 4 — Regression diagnostics & scales

| Task | Method | Remedy |
|------|--------|--------|
| Multicollinearity | VIF &gt; 10 (strict: &gt; 5) | Drop highest VIF, Ridge, or PCA regression |
| Heteroscedasticity | Residual funnel | Log(Y), HC3 robust SE |
| Influential points | Cook's D &gt; 1 or 4/n | Inspect business meaning; sensitivity analysis |
| Scale reliability | Cronbach's α &gt; 0.7 | If α &lt; 0.6, check α if item deleted |
| EFA | KMO &gt; 0.6, Bartlett p &lt; 0.05, cumulative variance &gt; 60% | Drop loadings &lt; 0.4 or cross-loadings |

---

*This document drives threshold defaults in `config/config.yaml` and the four-stage pipeline in `src/stages/`.*
