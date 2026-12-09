# NetGuard API

Base URL: `http://localhost:8095`. Interactive docs: `/docs` (Swagger) and `/redoc`. All responses are JSON unless noted.

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status, loaded models, PostgreSQL version (503 if the database is unreachable) |
| GET | `/model-info` | Default model, available models, categories with descriptions, required / accepted feature names, severity bands |
| GET | `/metrics` | Saved evaluation results of every trained model (validation + test) |
| POST | `/predict` | Classify one flow and store it |
| POST | `/predict/batch` | Classify up to `MAX_BATCH_SIZE` (5000) flows and store them |
| POST | `/predict/upload` | Upload a CSV (multipart `file`, optional `model`), max 50 MB / 5000 rows. Optional `Label` column is used to report accuracy |
| GET | `/samples/random?category=DoS` | A real held-out CICIDS2017 flow (features + true label) |
| GET | `/samples/template.csv` | Ready-to-upload CSV with 40 real flows |
| GET | `/detections?limit=20&offset=0&category=&malicious=` | Stored predictions, newest first |
| GET | `/detections/{id}` | One stored prediction including its features and probabilities |
| DELETE | `/detections` | Delete the stored history |
| GET | `/stats?hours=24` | Dashboard data computed with SQL: summary, categories, severity, timeline, top ports, live accuracy, recent alerts |

## POST /predict
Request:
```json
{
  "features": {"Destination Port": 80, "Flow Duration": 1452, "Total Fwd Packets": 3, "...": 0},
  "model": "random_forest",
  "true_label": "DDoS",
  "source": "api"
}
```
- `features`: CICIDS2017 / CICFlowMeter column names (see `required_features` in `/model-info`). `null` is allowed and is imputed with the training median. NaN / Infinity are rejected.
- `model`: `random_forest` (default) or `tf_dnn`.
- `true_label`, `source` (`api` | `manual` | `sample`): optional.

Response:
```json
{
  "id": 224,
  "predicted_class": "Malicious",
  "is_malicious": true,
  "attack_category": "DDoS",
  "category_description": "Distributed Denial of Service: many machines flood a server ...",
  "confidence": 1.0,
  "class_probabilities": {"Normal": 0.0, "DoS": 0.0, "DDoS": 1.0, "...": 0.0},
  "threat_risk_score": 76.1,
  "severity": "Critical",
  "is_anomaly": false,
  "cluster_id": 9,
  "recommended_action": "Activate upstream DDoS mitigation ...",
  "model": "random_forest",
  "true_label": "DDoS",
  "correct": true,
  "latency_ms": 12.4
}
```

## Errors
| Code | When |
|---|---|
| 400 | Unknown model name, unreadable or empty CSV |
| 404 | Unknown detection id or sample category |
| 413 | Too many records / rows, or file > 50 MB |
| 422 | Missing required features, unknown feature names, non-finite values, CSV without the required columns |
| 503 | `/health` when PostgreSQL is down |
