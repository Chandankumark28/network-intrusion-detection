# Architecture

```
            ┌──────────────── offline (scripts/run_pipeline.py) ────────────────┐
CICIDS2017  │ download → clean (Pandas/NumPy) → EDA (Seaborn) → features        │
 8 CSVs ───▶│ → split 70/15/15 (dedupe first, stratified) → train:              │──▶ models/*.joblib, tf_dnn.keras,
            │   Random Forest, DT, LR (Scikit-learn) · Neural Network (TF)      │    metrics.json, reports/figures
            │   risk-score regressor · K-Means anomaly detector                 │
            └───────────────────────────────────────────────────────────────────┘

 Browser (app/static: HTML/CSS/JS + Chart.js)
      │  fetch JSON
      ▼
 FastAPI (app/main.py) ── loads models ONCE at startup (lifespan) ── Predictor (app/predictor.py)
      │                                                               FeaturePipeline → model → risk, cluster, action
      │ SQLAlchemy 2 + psycopg 3
      ▼
 PostgreSQL: traffic_predictions (JSONB features/probabilities), upload_batches
      ▲  dashboard SQL: COUNT(*) FILTER, date_trunc, string_agg, array_position (app/storage.py)
```

## Data science
- **Cleaning** (`data_science/preprocessing`): strip column names, fix mis-encoded web-attack labels, ±inf → missing, impossible negatives → missing, drop exact and conflicting duplicates (2,830,743 → 2,498,824 flows), map 15 labels to 8 categories.
- **Leakage control**: dedupe before splitting; stratified 70/15/15 split; only the training split is rebalanced (Normal ≤ 250k, other classes ≤ 50k); the feature pipeline (imputation, scaling) is fitted on train only; the model is selected on validation, and test is reported once.
- **Feature engineering** (`data_science/feature_engineering/features.py`): ratio features, well-known-port one-hot, signed log1p, removal of constant and highly correlated (|r| > 0.98) columns, median imputation and standardisation. 48 raw inputs become 56 features.
- **Models**:
  - Random Forest (150 trees, depth 25) is the default because it has the best validation macro-F1.
  - The TensorFlow neural network is Dense 256 → 128 → 64 with dropout and a softmax over 8 classes, trained with early stopping.
  - Decision Tree and Logistic Regression are baselines.
  - A HistGradientBoosting regressor predicts the 0–100 risk score.
  - K-Means (k = 12) flags flows far from every cluster as anomalies.

## Serving
- `Predictor.load()` runs once in the FastAPI lifespan. Requests reuse the loaded models.
- Every prediction is written to PostgreSQL, including the raw features (JSONB), so history and dashboards survive restarts.
- Input is validated with Pydantic: features must be finite numbers, required columns must be present, and unknown columns are rejected.

## Deployment
- `docker/Dockerfile`: python:3.12-slim, `tensorflow-cpu`, runs as a non-root user, with a HEALTHCHECK on `/health`.
- `docker-compose.yml`: `db` (postgres:17, named volume, `pg_isready` health check) and `app` (starts after the db is healthy, published on `APP_PORT`, 8095 by default).
- Configuration comes only from environment variables / `.env`: `DATABASE_URL`, `LOAD_TENSORFLOW`, `MAX_BATCH_SIZE`, `APP_PORT`, `POSTGRES_PASSWORD`.
