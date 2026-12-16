# Store Sales Data Cleaning & Machine Learning Forecasting

A focused, end-to-end **Data Preprocessing & Time-Series Machine Learning** project built in Python over US retail transaction logs (`2015–2018`).

> **Scope Notice:** This repository covers **Data Cleaning & Validation** (`Notebook 1`) and **Supervised Time-Series Forecasting** (`Notebook 2`) only. The source dataset contains **Gross Sales only** (no `Cost`, `Profit`, or `Discount` columns).

---

## Project Structure

```text
Store-Sales-ML-Forecasting/
├── data/
│   ├── raw/
│   │   └── Superstore Sales Dataset.csv
│   └── processed/
│       ├── superstore_clean.csv
│       ├── model_metrics.csv
│       ├── sales_forecast_2019.csv
│       └── category_forecast_2019.csv
├── notebooks/
│   ├── 1_data_cleaning.ipynb
│   └── 2_ml_sales_forecasting.ipynb
├── reports/
│   └── figures/
│       ├── 01_sales_distribution_outliers.png
│       ├── 02_monthly_sales_clean.png
│       ├── 03_time_series_decomposition.png
│       ├── 04_model_benchmark_2018.png
│       ├── 05_residual_diagnostics.png
│       ├── 06_feature_importance.png
│       ├── 07_forecast_2019.png
│       └── 08_category_forecast_2019.png
├── .vscode/
│   └── settings.json
├── requirements.txt
└── README.md
```

---

## Part 1 — Data Cleaning & Validation (`notebooks/1_data_cleaning.ipynb`)

Starting from **`9,800` raw rows × `18` columns**, six concrete data quality issues were identified and resolved:

| Issue | Scope | Resolution |
|---|---|---|
| Inconsistent column naming | `18` columns | Standardized all columns to `snake_case` |
| Dates stored as text | `9,800` rows | Parsed `order_date` & `ship_date` from `%d/%m/%Y` to native ISO `datetime64` |
| Business-key duplicate | `1` row (`row_id == 3407`) | Identical in every field except `row_id` — removed; preserved `14` distinct `(order_id, product_id)` order lines |
| Missing ZIP codes | `11` rows | All from **Burlington, Vermont** — imputed with `05401` and formatted as 5-char strings |
| Conflicting product names | `32` SKUs (`331` rows) | Standardized each `product_id` to its mode for 1-to-1 SKU integrity (`1,861` unique SKUs) |
| High-value sales outliers | `1,145` rows (`11.68%`) | Retained and flagged (`is_sales_outlier`) above IQR Upper Fence **`$500.56`** (`$1,454,775.41` = `64.33%` of gross sales) |

- **Engineered Preprocessing Columns (`24` total):** `ship_days` (order-to-ship warehouse processing days = `ship_date - order_date`, mean `3.96` days), `order_year`, `order_quarter`, `order_month`, `year_month`, and `is_sales_outlier`.
- **Output (`data/processed/superstore_clean.csv`):** **`9,799` clean rows**, **`$2,261,255.41`** gross sales, **`4,922` unique orders**, **`793` customers**, **`48 US states + District of Columbia`**, and **11/11 automated quality checks passed**.

---

## Part 2 — ML Time-Series Forecasting (`notebooks/2_ml_sales_forecasting.ipynb`)

### 1. Monthly Series & Leakage-Free Feature Engineering
- Aggregated transactions into **`48` continuous months** (`2015-01` to `2018-12`; linear upward slope **`+$888.94/month`**, **Q4 share = `38.52%`** of total 2015–2018 revenue).
- Engineered **`11` time-series features**: `trend`, `month`, `quarter`, `sin_month`, `cos_month`, `lag_1`, `lag_2`, `lag_3`, `lag_12`, `rolling_mean_3` (`shift(1).rolling(3).mean()`), and `rolling_std_3` (`shift(1).rolling(3).std()`).
- Consumed **2015 (`12` months)** strictly as lag history, leaving **`36` supervised monthly targets** split chronologically with zero lookahead leakage:
  - **Training Set (`2016–2017`):** `24` target months
  - **Holdout Test Set (`2018`):** `12` target months

### 2. Model Benchmarking (`2018` Chronological Holdout)
All scalers (`StandardScaler` for `Ridge Regression`) were fitted exclusively inside a `scikit-learn` `Pipeline` on `X_train`.

| Model | MAE ($) | RMSE ($) | MAPE | $R^2$ (Variance Explained) |
|---|---:|---:|---:|---:|
| **Random Forest Regressor** | **$12,353.03** | **$14,828.85** | **24.58%** | **0.670** |
| Gradient Boosting Regressor | $13,332.94 | $16,147.95 | 27.30% | 0.609 |
| Ridge Regression (`Pipeline`) | $13,448.60 | $16,641.58 | 31.56% | 0.584 |
| Seasonal Baseline (`Lag-12`) | $15,444.18 | $18,932.10 | 24.86% | 0.462 |

- **Empirical Recursive Backtest (`2018` 12-step recursive simulation):** **Random Forest Regressor** also achieved lower multi-step recursive error (`MAE = $12,817.21`, `MAPE = 24.30%`, $R^2 = 0.616$) compared to Gradient Boosting (`MAE = $13,770.06`, `MAPE = 28.25%`, $R^2 = 0.616$), so **Random Forest** was selected as the final 2019 forecaster.
- **Top Feature Drivers (Retrained Random Forest on 2016–2018):** `lag_12` (`59.2%`), `month` (`13.8%`), `trend` (`9.9%`), `lag_2` (`6.7%`), and `rolling_mean_3` (`3.3%`).

### 3. 2019 Forecast & Category Reconciliation
- **Total 2019 Projected Revenue (Random Forest Recursive):** **`$780,790.21`** (**`+8.13%` YoY** over 2018 `$722,052.02`), peaking in **`2019-12` (`$104,419.29`)**.
- **Illustrative `±12%` Projected Scenario Range:** `$687,095.39 – $874,485.04` *(planning sensitivity band, not a parametric confidence interval)*.
- **Top-Down Reconciled Category Totals (`$0.00` gap):**
  - `Technology`: **`$287,559.15`** (`+6.8%` vs 2018)
  - `Office Supplies`: **`$286,385.99`** (`+19.1%` vs 2018)
  - `Furniture`: **`$206,845.08`** (`-2.6%` vs 2018)

### 4. Limitations
- Small monthly horizon (`48` raw months / `24` training targets after `lag_12`).
- Gross Sales target only (excludes `Cost`, `Profit`, `Discounts`, and external marketing/macro signals).

---

## How to Run (VS Code / Jupyter)

1. Open `C:\Users\ahmed\.gemini\antigravity\scratch\Store-Sales-ML-Forecasting` in **Visual Studio Code**.
2. Open `notebooks/1_data_cleaning.ipynb` → select the Python 3.14 kernel → click **Run All**.
3. Open `notebooks/2_ml_sales_forecasting.ipynb` → click **Run All** to regenerate `model_metrics.csv`, `sales_forecast_2019.csv`, `category_forecast_2019.csv`, and all PNG figures in `reports/figures/`.
