# Config-Driven Data Analysis Pipeline

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-oriented Python pipeline for **overview → visualization → preprocessing → statistical inference**.  
All decision thresholds live in `config/config.yaml` — no hard-coded cutoffs in business logic.

> **Methodology (中文)**: [overview.md](overview.md) · **English**: [overview.en.md](overview.en.md)  
> **中文 README**: [README.md](README.md)

---

## Features

| Stage | Module | Capabilities |
|-------|--------|--------------|
| Stage 0 | `stage_0_overview` | Missing-rate rules, descriptive stats, skewness/CV guidance |
| Stage 1 | `stage_1_viz` | Hist+box plots, scatter matrix, heatmaps, violin plots |
| Stage 2 | `stage_2_preprocess` | Cleaning, Log/sqrt/Box-Cox, PCA, t-SNE |
| Stage 3 | `stage_3_eda` | Normality/homogeneity, t-test/ANOVA, correlation+VIF, Cronbach's α |

**Extras**: CSV/Excel auto-load · ID column as index · sentinel → NaN · iterative VIF rescue + PCA fallback · significant p-values highlighted · cleaned data & processing log export

---

## Project layout

```
analysis_code/
├── config/config.yaml
├── data/                    # Local raw data (gitignored — see data/README.en.md)
├── src/stages/
├── src/utils/
├── main.py
├── overview.md / overview.en.md
├── requirements.txt
└── reports/                 # Generated at runtime (gitignored)
```

---

## Quick start

### Install

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Demo (no data file)

```bash
python main.py
```

### Your own data

Place files under `data/`, then in `main.py`:

```python
run_pipeline(data_path="data/your_data.csv")
run_pipeline(data_path="data/your_data.xlsx", sheet_name=0)
```

### Custom columns

```python
run_pipeline(
    data_path="data/your_data.csv",
    group_col="group",
    value_col="spend",
    scale_columns=["Q1", "Q2", "Q3"],
    regression_columns=["age", "income", "satisfaction"],
)
```

---

## Outputs

| Path | Description |
|------|-------------|
| `reports/analysis_report.md` | Full Markdown report (p&lt;0.05 highlighted in red) |
| `reports/figures/` | Plots |
| `reports/cleaned_data.csv` | Final modeling dataset |
| `reports/variable_processing_log.json` | Per-variable processing history |
| `reports/analysis.log` | Run log |

---

## Configuration

Edit `config/config.yaml`:

| Section | Example thresholds |
|---------|-------------------|
| `missing_rate` | &lt;5% drop rows · 5–20% impute · &gt;20% unknown · &gt;40% drop column |
| `descriptive_stats.skewness` | ±0.5 symmetric · ±1.0 moderate · &gt;±1.0 severe |
| `inference.vif` | warning=5 · critical=10 (auto iterative removal) |

---

## Publish to GitHub (private first)

```bash
git init
git add .
git status    # ensure reports/, data/*.csv, .venv/ are NOT listed
git commit -m "Initial commit: config-driven analysis pipeline"

git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Review for secrets and PII before switching the repo to **Public**.

---

## Dependencies

pandas · numpy · matplotlib · seaborn · scipy · statsmodels · scikit-learn · pingouin · factor-analyzer · PyYAML · openpyxl · tabulate

---

## License

MIT — see [LICENSE](LICENSE)
