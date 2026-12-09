# 🛡️ NetGuard: Network Intrusion Detection & Threat Prediction System

**FastAPI · PostgreSQL · Scikit-learn · TensorFlow · Pandas · Seaborn · Docker**

NetGuard looks at a network connection (a "flow") and tells you, in a few milliseconds, whether it is **normal or an attack**, **which kind of attack** (DoS, DDoS, port scan, brute force, web attack, botnet, infiltration), **how dangerous** it is (0–100 risk score), and **what to do about it**. Every result is stored in **PostgreSQL** and shown on a live dashboard.

It is trained and tested on the real, public **CICIDS2017** dataset from the Canadian Institute for Cybersecurity (2.8 million labelled flows). This is a defensive project: everything runs offline on recorded data.

![Attack detected](docs/screenshots/2_attack_detected.png)

---

## In one line
> A web app where you give it network traffic, and machine-learning models trained on 2.8M real flows tell you whether it is an attack, what type, and how risky, then save everything to a database.

## What I did (resume points)
- **EDA & feature engineering** with Pandas, NumPy and Seaborn on the CICIDS2017 network-traffic data:
  - cleaned 2,830,743 flows: infinities, negative values and missing values handled; 331,200 exact duplicates removed;
  - studied class imbalance, correlations, ports and a PCA view;
  - engineered ratio, port-group and log-scaled features (48 raw inputs become 56 model features).
- **Trained a Random Forest (Scikit-learn) and a neural network (TensorFlow/Keras)** to detect malicious traffic across 8 categories. Decision Tree and Logistic Regression are included as baselines. A risk-score regressor and K-Means anomaly detection are added on top.
- **Deployed predictions through FastAPI endpoints:** single, batch and CSV upload. Every result is **stored in PostgreSQL** (JSONB features, SQL analytics for the dashboard), and the project is **containerised with Docker** (`docker compose up`).

## Results (held-out test set: 374,824 flows the models never saw)

| Model | Accuracy | Attacks caught (detection rate) | Alerts that were real (precision) | Macro F1 (8 classes) | Time per 1,000 flows |
|---|---|---|---|---|---|
| 🌲 **Random Forest** (Scikit-learn), *default* | **99.90%** | **99.92%** | 99.52% | **93.4%** | 13.5 ms |
| 🧠 **Neural Network** (TensorFlow) | 99.35% | 99.72% | 96.59% | 79.0% | 1.6 ms |
| Decision Tree (baseline) | 99.86% | 99.95% | 99.30% | 89.9% | 0.5 ms |
| Logistic Regression (baseline) | 98.75% | 99.81% | 93.37% | 77.2% | 0.4 ms |

The model was chosen on the **validation** set, never on the test set. Rare classes are the hardest: there are only 47 Infiltration and 1,953 Botnet flows in the whole dataset, so their per-class scores are lower. See the **Models** tab or [reports/model_comparison.md](reports/model_comparison.md).

---

## The interface

| | |
|---|---|
| **🔍 Check traffic**: click an attack type, and a real unseen flow is analysed with a verdict, risk gauge, confidence, action and "was it right?" check | ![](docs/screenshots/1_check_traffic.png) |
| **📂 Upload CSV**: drag & drop a file and every row is analysed and saved. A sample file is provided. | ![](docs/screenshots/3_upload_csv.png) |
| **📊 Dashboard**: KPIs, timeline, attack types, severity, most attacked ports and latest alerts, all computed with SQL in PostgreSQL | ![](docs/screenshots/4_dashboard.png) |
| **🧠 Models**: both models explained in plain English, per-attack scores, confusion matrices and EDA charts | ![](docs/screenshots/5_models.png) |
| **💡 How it works**: the whole pipeline and a glossary | ![](docs/screenshots/6_how_it_works.png) |

Interactive API documentation is at **`/docs`** (Swagger UI).

---

## How to run

### Option A: Docker (easiest, any OS)
Needs [Docker Desktop](https://www.docker.com/products/docker-desktop/) and the trained models in `models/` (included, or rebuild them with the pipeline below).
```bash
cp .env.example .env          # then set POSTGRES_PASSWORD to anything you like
docker compose up --build
```
Open **http://localhost:8095**. This starts two containers: `db` (PostgreSQL 17, data kept in a volume) and `app` (FastAPI and the models).

### Option B: Local Python (Windows / Linux / macOS)
1. Python 3.12 and PostgreSQL 15+ installed. Create a database:
   ```sql
   CREATE ROLE nids LOGIN PASSWORD 'your-password';
   CREATE DATABASE nids OWNER nids;
   CREATE DATABASE nids_test OWNER nids;   -- only for the tests
   ```
2. Install and configure:
   ```bash
   python -m venv venv && venv\Scripts\activate      # Linux/macOS: source venv/bin/activate
   pip install -r requirements.txt
   copy .env.example .env                             # set DATABASE_URL / TEST_DATABASE_URL
   ```
3. Start:
   ```bash
   uvicorn app.main:app --port 8095
   ```
   On Windows, `scripts\start_local.ps1` starts PostgreSQL and the app and opens the browser, and `scripts\stop_local.ps1` stops both.

Tables are created automatically on first start ([database/schema.sql](database/schema.sql) shows them).

### Rebuild everything from the raw data (optional)
```bash
python scripts/run_pipeline.py                 # download → clean → EDA → train ML → train TensorFlow → compare
python scripts/run_pipeline.py --only eda      # or run one stage
```
The CSVs (about 840 MB) are downloaded from a public mirror of CICIDS2017, checked with SHA-256, into `~/nids-data` (change with `NIDS_DATA_DIR`). Charts go to `reports/figures/` and models to `models/`.

### Tests
```bash
pytest
```
The 38 tests cover data cleaning and feature engineering, model loading, and the full API against a real PostgreSQL test database: predictions, storage, CSV upload, bad inputs, dashboard SQL and the Docker config. The Docker CLI check is skipped when Docker is not installed.

---

## Using the API
```bash
# one flow (feature names = CICIDS2017 columns; GET /model-info lists them)
curl -X POST http://localhost:8095/predict -H "Content-Type: application/json" \
     -d '{"features": {"Destination Port": 80, "Flow Duration": 1234, "...": 0}, "model": "random_forest"}'

# a whole CSV file
curl -X POST http://localhost:8095/predict/upload -F "file=@traffic.csv" -F "model=tf_dnn"
```
All endpoints are listed in [docs/api.md](docs/api.md). The design is described in [docs/architecture.md](docs/architecture.md).

## Project layout
```
app/                FastAPI app: main.py (endpoints), predictor.py (models), storage.py (PostgreSQL + SQL), static/ (web UI)
data_science/       loading, cleaning, EDA, feature engineering, Scikit-learn training, evaluation
deep_learning/      TensorFlow neural network training
models/             trained models + metrics.json + demo_test_sample.csv (real held-out flows)
reports/            EDA and evaluation charts, data report, model comparison
database/           PostgreSQL schema and example analytics queries
docker/, docker-compose.yml   container setup (PostgreSQL + app)
scripts/            pipeline, dataset download, start/stop, screenshots
tests/              pytest suite
```

## Honest notes
- The models learn from CICIDS2017 (recorded in 2017 in a lab network). Real networks differ, so in production they would need retraining on local traffic.
- The Docker files are validated by tests. On the development machine Docker was not installed, so `docker compose up` was not executed there.
- Dataset: Sharafaldin, Lashkari & Ghorbani, *"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization"*, ICISSP 2018.
