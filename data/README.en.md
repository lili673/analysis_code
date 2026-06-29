# Data Directory

This folder holds **local raw datasets**. Files here are **not** tracked by Git (see root `.gitignore`).

## Usage

1. Place your files here, for example:
   ```
   data/raw_survey.csv
   data/customer_2024.xlsx
   ```

2. From the project root, run:
   ```bash
   python main.py
   ```
   with `main.py` configured as:
   ```python
   run_pipeline(data_path="data/raw_survey.csv")
   # Excel:
   # run_pipeline(data_path="data/customer_2024.xlsx", sheet_name=0)
   ```

## Supported formats

| Format | Extensions | Notes |
|--------|------------|-------|
| CSV | `.csv` | UTF-8 recommended |
| Excel | `.xlsx`, `.xls` | Requires `openpyxl` |

## Automatic ingestion rules

| Rule | Behavior |
|------|----------|
| Sentinel missing values | `-999`, `-99`, `-99.0` → `NaN` |
| ID column | First column whose name contains `ID`, `id`, or `编号` becomes the index |
| Missing-value policy | Driven by `config/config.yaml` → `missing_rate` |

## Data layout recommendations

- One row per observation, one column per variable
- Use consistent column names without leading/trailing spaces
- Categorical variables: text or integer codes are both fine
- Likert / scale items: use a consistent prefix (e.g. `Q1`…`Q5`) for Cronbach's α auto-detection

## Privacy

- Do **not** commit files with PII (names, phone numbers, national IDs, etc.)
- Prefer de-identified columns even in private repos
- For public sharing later, provide a redacted `data/sample_public.csv` only after review

## Outputs (generated under `reports/`, not here)

```
reports/cleaned_data.csv
reports/variable_processing_log.json
```
