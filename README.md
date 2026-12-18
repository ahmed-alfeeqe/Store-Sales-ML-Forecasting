# Store Sales Data Cleaning & Machine Learning Forecasting

An end-to-end **Data Preprocessing, Supervised Time-Series Forecasting & Unsupervised Customer Clustering** project in Python over US retail transaction logs (`2015–2018`).

> **Scope & Precision Notes:**
> - This repository implements **Data Cleaning** (`Notebook 1`), **4 Supervised Forecasting Algorithms** (`Random Forest`, `XGBoost`, `Decision Tree`, `KNN` in `Notebook 2`), and **Unsupervised Customer Segmentation** (`K-Means` in `Notebook 3`).
> - The dataset contains **Gross Sales only** (no `Cost`, `Profit`, or `Discount` columns).
> - **$R^2$** reports share of variance explained — never "model accuracy %".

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
│       ├── recursive_metrics_2018.csv
│       ├── sales_forecast_2019.csv
│       ├── category_forecast_2019.csv
│       ├── customer_clusters_kmeans.csv
│       └── kmeans_cluster_summary.csv
├── notebooks/
│   ├── 1_data_cleaning.ipynb
│   ├── 2_ml_sales_forecasting.ipynb
│   └── 3_kmeans_customer_clustering.ipynb
├── reports/
│   ├── Store_Sales_ML_Project_Report.pdf
│   └── figures/
│       ├── 01_sales_distribution_outliers.png
│       ├── 02_monthly_sales_clean.png
│       ├── 03_time_series_decomposition.png
│       ├── 04_model_benchmark_2018.png
│       ├── 05_residual_diagnostics.png
│       ├── 06_feature_importance.png
│       ├── 07_forecast_2019.png
│       ├── 08_category_forecast_2019.png
│       ├── 09_kmeans_elbow_silhouette.png
│       ├── 10_kmeans_pca_clusters.png
│       └── 11_kmeans_cluster_profiles.png
├── .vscode/
│   └── settings.json
├── requirements.txt
└── README.md
```

---

## Part 1 — Data Cleaning & Validation (`notebooks/1_data_cleaning.ipynb`)

Starting from **`9,800` raw rows × `18` columns**, six concrete data quality issues were resolved:

| Issue | Scope | Resolution |
|---|---|---|
| Inconsistent column naming | `18` columns | Standardized all column names to `snake_case` |
| Dates stored as text | `9,800` rows | Parsed `order_date` & `ship_date` from `%d/%m/%Y` to native ISO `datetime64` |
| Business-key duplicate | `1` row (`row_id == 3407`) | Identical in every field except `row_id` — removed; preserved `14` distinct `(order_id, product_id)` order lines |
| Missing ZIP codes | `11` rows | All from **Burlington, Vermont** — imputed with `05401` and formatted as 5-char zero-padded strings |
| Conflicting product names | `32` SKUs (`331` rows) | Standardized each `product_id` to its statistical mode (`1,861` unique SKUs) |
| High-value sales outliers | `1,145` rows (`11.68%`) | Retained and flagged (`is_sales_outlier`) above IQR Upper Fence **`$500.56`** (`$1,454,775.41` = `64.33%` of gross sales) |

- **Output (`data/processed/superstore_clean.csv`):** **`9,799` clean rows × `24` columns**, **`$2,261,255.41`** gross sales, **`4,922` unique orders**, **`793` customers**, **`48 US states + District of Columbia`**, mean `ship_days` (order-to-ship processing time) **`3.96` days**, and **11/11 automated quality checks passed**.

---

## Part 2 — Supervised Time-Series Forecasting (`notebooks/2_ml_sales_forecasting.ipynb`)

### 1. Features & Chronological Split
- Aggregated transactions into **`48` continuous months** (`2015-01` to `2018-12`; linear upward slope **`+$888.94/month`**, **Q4 share = `38.52%`** of total 2015–2018 sales).
- Engineered **`11` leakage-free features**: `trend`, `month`, `quarter`, `sin_month`, `cos_month`, `lag_1`, `lag_2`, `lag_3`, `lag_12`, `rolling_mean_3` (`shift(1).rolling(3).mean()`), and `rolling_std_3` (`shift(1).rolling(3).std()`).
- Consumed **2015 (`12` months)** strictly as lag history → **`36` supervised rows**: **`24` training targets (`2016–2017`)** and **`12` held-out test months (`2018`)**.

### 2. Model Benchmarking (`2018` Static Holdout & `2018` 12-Step Recursive Backtest)
`KNN Regressor` uses `StandardScaler` fit strictly inside a `scikit-learn` `Pipeline` on `X_train` only.

| Model | Static MAE ($) | Static $R^2$ | Recursive 2018 MAE ($) | Recursive 2018 RMSE ($) | Recursive 2018 $R^2$ |
|---|---:|---:|---:|---:|---:|
| **XGBoost Regressor** | $12,674.43 | 0.647 | **$11,355.87** | **$14,347.57** | **0.691** |
| Random Forest Regressor | **$12,353.03** | **0.670** | $12,817.21 | $16,002.83 | 0.616 |
| KNN Regressor (`k=5`, `Pipeline`) | $11,969.51 | 0.585 | $13,418.76 | $18,299.56 | 0.497 |
| Decision Tree Regressor (`max_depth=5`) | $16,743.96 | 0.383 | $14,361.63 | $18,824.53 | 0.468 |

- While `Random Forest` ranked highest on 1-step static holdout ($R^2 = 0.670$), **`XGBoost Regressor`** achieved the strongest performance under **true 12-step recursive simulation** ($R^2 = 0.691$, `MAE = $11,355.87`), making it the empirically selected forecaster for 2019.
- **Top Feature Drivers (Retrained XGBoost on `2016–2018`):** `lag_12` (`66.7%`), `month` (`10.2%`), `trend` (`7.3%`), `rolling_mean_3` (`4.9%`), `cos_month` (`2.9%`).

### 3. Reconciled 2019 Forecast
- **Total 2019 Projected Revenue (`XGBoost` Recursive):** **`$850,534.88`** (**`+17.79%` YoY** vs 2018 `$722,052.02`), peaking in **`2019-11` (`$100,323.34`)**.
- **Illustrative `±12%` Projected Scenario Range:** `$748,470.70 – $952,599.07` *(planning sensitivity range, not a statistical confidence interval)*.
- **Top-Down Reconciled Category Totals (`$0.00` gap):**
  - `Technology`: **`$313,896.28`** (`+16.5%` vs 2018)
  - `Office Supplies`: **`$312,033.04`** (`+29.8%` vs 2018)
  - `Furniture`: **`$224,605.57`** (`+5.8%` vs 2018)

---

## Part 3 — Unsupervised Customer Clustering (`notebooks/3_kmeans_customer_clustering.ipynb`)

- Engineered customer-level RFM features (`recency_days`, `frequency_orders`, `monetary_sales`) for all **`793` unique customers** as of Snapshot Date **`2018-12-31`**, compressed skewed metrics via `np.log1p`, and standardized via `StandardScaler`.
- Swept `k = 2..8`: selected **`k = 2`** objectively by peak **Silhouette Score = `0.3501`** (WCSS Inertia = `1,481.26`).
- `2D PCA` captures **`87.6%`** of feature variance (`PC1 = 60.3%`, `PC2 = 27.4%`):

| Cluster | Label | Customers | Share | Mean Recency | Mean Orders | Mean Historical Spend | Total Historical Sales |
|---|---|---:|---:|---:|---:|---:|---:|
| **0** | **High-Value Frequent Buyers** | 508 | 64.1% | 77.35 days | 7.47 | $3,809.20 | $1,935,076.05 |
| **1** | **Lower-Spend / Infrequent Buyers** | 285 | 35.9% | 277.51 days | 3.95 | $1,144.49 | $326,179.36 |

*(Historical cluster revenue reflects cumulative past purchases across 2015–2018, not projected future revenue loss.)*

---

## Full Project Report & Execution

- **Formal PDF Report:** [`reports/Store_Sales_ML_Project_Report.pdf`](reports/Store_Sales_ML_Project_Report.pdf)
- **Run Locally in VS Code:** Open the folder, verify Python 3.14 interpreter, and run `1_data_cleaning.ipynb` → `2_ml_sales_forecasting.ipynb` → `3_kmeans_customer_clustering.ipynb`.
