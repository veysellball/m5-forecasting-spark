# Forecasting 30k Walmart Series at Scale — PySpark, LightGBM, Honest Backtests

[![tests](https://github.com/veysellball/m5-forecasting-spark/actions/workflows/tests.yml/badge.svg)](https://github.com/veysellball/m5-forecasting-spark/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PySpark](https://img.shields.io/badge/PySpark-Databricks-E25A1C)
![LightGBM](https://img.shields.io/badge/LightGBM-Tweedie%20%2B%20Quantile-2E8B57)
![MLflow](https://img.shields.io/badge/MLflow-tracked-0194E2)

> **On backtest folds (F1 & F2), LightGBM reduced store-level Dollar-WAPE by 23–37% vs. Seasonal Naive (6.74% vs. 10.67% on F2) across 30,490 item-store series, achieving 4.51% all-stores WAPE and 87.64% coverage with 80% prediction intervals on holdout.**

![Error analysis: share of dollar error by demand class, WAPE by horizon, day type and aggregation level](reports/08_error_decomposition.png)

## Problem
A retailer reorders every item in every store each week. Under-forecasting empties shelves; over-forecasting ties up cash and wastes food. How much will each item sell over the next 28 days — and how sure are we?

## Decision
Use the LightGBM forecast for **store-level staffing, finance planning, and high-velocity core items**, and rely on **P90 quantile forecasts** for safety-stock ordering; keep **new, lumpy/intermittent, and event-driven items** under human planner review. → [`reports/forecast_report.md`](reports/forecast_report.md)

## Data
M5 (Walmart): 3,049 items × 10 stores × 1,941 days ≈ 59M rows, plus `sell_prices.csv` and `calendar.csv`.

## Architecture
```text
Raw CSVs → Databricks (PySpark): unpivot → base table → leakage-free features → per-series baselines (applyInPandas)
        → Parquet export → Laptop: LightGBM per store (tweedie + quantile) → MLflow → error analysis & SHAP
```
PySpark handles the ~59M-row feature engineering and 30k parallel baseline models on Databricks, while LightGBM training, quantile intervals, and SHAP run locally on aggregated/exported Parquet tables.

## Method
1. **Validation plan first** — rolling-origin backtest (2 dev months + 1 holdout), committed before any model ([`reports/validation_plan.md`](reports/validation_plan.md)).
2. **Feature pipeline (PySpark)** — lags and rolling windows shifted ≥ 28 days; `pytest` proves no feature sees the future.
3. **Baselines** — seasonal naive, AutoETS, Croston: 30k models in parallel with `applyInPandas`.
4. **LightGBM** — one global model per store, `tweedie` objective, early stopping on training data only; Optuna tuning on a sample.
5. **Uncertainty** — quantile models (P10/P90), evaluated with empirical coverage and pinball loss.
6. **Error analysis & Explainability** — error decomposition by department, aggregation level, and Pareto concentration; SHAP (`pred_contrib`) for demand drivers.

## Key Results

| WAPE by level | F1: LightGBM vs. Seasonal Naive | F2: LightGBM vs. Seasonal Naive | Holdout (LightGBM) |
|---|---|---|---|
| All stores × day | **4.23%** vs. 7.16% | **4.72%** vs. 8.43% | **4.51%** |
| Store × day | **7.40%** vs. 9.58% | **6.74%** vs. 10.67% | **7.42%** |
| Item × store × day | **82.45%** vs. 94.42% | **80.15%** vs. 93.89% | **75.15%** |

## Key Findings
1. **Aggregation accuracy:** **4.51% WAPE** across all stores and **7.42% WAPE** at the store level (vs. **75.15% WAPE** at the noisy daily item level).
2. **Uncertainty calibration:** 80% prediction intervals (P10–P90) achieved **87.64% coverage** on the holdout month (pinball loss: **0.136** P10, **0.313** P90).
3. **Error concentration (Pareto):** The top 20% of series account for **50.7% of total dollar error**; `FOODS_3` drives **34.93% of revenue** but only **28.60% of dollar error**, whereas `HOBBIES_1` accounts for **12.24% of revenue** and **14.79% of error**.
4. **Demand drivers:** Recent sales levels, day-of-week seasonality, SNAP days, and price-related features dominate predictions (correlational via SHAP, not causal elasticities).

![SHAP summary of demand drivers](reports/09_shap_summary.png)

## Limitations
- Daily item-level forecasts are noisy (75% WAPE); use store-level forecasts or P90 buffers for ordering, not raw point forecasts.
- Intervals are conservative: 87.64% observed coverage vs. 80% nominal.
- `sell_price` is assumed known over the 28-day horizon (invalid for reactive markdowns).
- Evaluation uses WAPE at three levels, not the full 12-level official M5 WRMSSE.

## Repository Structure
```text
databricks/   PySpark ingest, features, baselines, export (run on Databricks)
notebooks/    06 LightGBM backtest · 07 intervals & errors · 08 SHAP
src/          features, baselines, metrics, backtest, modeling
tests/        pytest incl. leakage tests (run in CI)
reports/      forecast_report.md, validation_plan.md, figures, mlflow_runs.csv
```

## Engineering
`src/` package · `pytest` on a local SparkSession · GitHub Actions CI · MLflow experiment tracking · [`reports/forecast_report.md`](reports/forecast_report.md)

## Tech Stack
PySpark · Databricks · Spark SQL · statsforecast · LightGBM · MLflow · Optuna · SHAP · pytest · GitHub Actions

## How to Run
```bash
# Databricks: upload the 3 M5 CSVs to /Volumes/workspace/m5/raw, clone this repo as a Git folder,
# run databricks/01 → 05 in order. Then locally:
databricks fs cp -r dbfs:/Volumes/workspace/m5/exports data/exports
pip install -r requirements.txt
pytest -q
jupyter notebook   # run notebooks/06 → 08 in order
```

## Data & License
Code is released under the [MIT License](LICENSE). M5 Forecasting competition data (Kaggle / University of Nicosia); raw data is not redistributed and remains subject to its original terms.

## Author
Veysel Bal · [LinkedIn](https://linkedin.com/in/veyselball) · [veyselballl3@gmail.com](mailto:veyselballl3@gmail.com)
