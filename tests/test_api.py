"""End-to-end tests of the FastAPI app against a real PostgreSQL test database (TEST_DATABASE_URL).

Uses the real trained models and real held-out CICIDS2017 flows (models/demo_test_sample.csv).
"""
import io
import math
import os

import pandas as pd
import pytest
from dotenv import dotenv_values

from tests.conftest import MODELS_DIR, ROOT

pytestmark = [pytest.mark.models, pytest.mark.database]

TEST_DB = os.environ.get("TEST_DATABASE_URL") or dotenv_values(ROOT / ".env").get("TEST_DATABASE_URL")


@pytest.fixture(scope="module")
def client():
    if not TEST_DB:
        pytest.skip("TEST_DATABASE_URL not set")
    from sqlalchemy import create_engine, text

    try:
        with create_engine(TEST_DB).connect() as c:
            c.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database unreachable: {exc.__class__.__name__}")

    os.environ["DATABASE_URL"] = TEST_DB  # never touch the real 'nids' database
    from fastapi.testclient import TestClient

    from app import main
    from app.predictor import Predictor

    calls = {"n": 0}
    original = Predictor.load

    def counting_load(self):
        calls["n"] += 1
        return original(self)

    Predictor.load = counting_load
    try:
        with TestClient(main.app) as c:
            c.load_calls = calls
            c.delete("/detections")
            yield c
            c.delete("/detections")
    finally:
        Predictor.load = original


@pytest.fixture(scope="module")
def demo():
    return pd.read_csv(MODELS_DIR / "demo_test_sample.csv")


def features(row: pd.Series) -> dict:
    return {k: (None if pd.isna(v) else float(v)) for k, v in row.drop(["Label", "Category"]).items()}


def first(demo, category):
    return demo[demo["Category"] == category].iloc[0]


# ------------------------------------------------------------------ service
def test_health_reports_models_and_postgres(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["models_loaded"]) == {"random_forest", "tf_dnn"}
    assert body["database"].startswith("PostgreSQL")


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["default_model"] == "random_forest"
    assert len(info["categories"]) == 8
    assert len(info["required_features"]) > 20
    assert set(info["required_features"]) <= set(info["accepted_features"])


def test_metrics_are_the_real_saved_results(client):
    m = client.get("/metrics").json()
    assert m["models"]["random_forest"]["test"]["accuracy"] > 0.99
    assert m["selection"]["best_classifier"]["name"] == "random_forest"


def test_interface_and_figures_are_served(client):
    assert "NetGuard" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/figures/model_comparison.png").headers["content-type"] == "image/png"


# ------------------------------------------------------------------ predictions
@pytest.mark.parametrize("model", ["random_forest", "tf_dnn"])
def test_predict_attack_and_normal(client, demo, model):
    attack = first(demo, "DDoS")
    r = client.post("/predict", json={"features": features(attack), "model": model, "true_label": attack["Label"]})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["is_malicious"] and p["attack_category"] == "DDoS" and p["correct"] is True
    assert p["model"] == model and p["id"] > 0
    assert 0 <= p["threat_risk_score"] <= 100 and p["severity"] in {"Low", "Medium", "High", "Critical"}
    assert math.isclose(sum(p["class_probabilities"].values()), 1.0, abs_tol=1e-2)

    normal = first(demo, "Normal")
    n = client.post("/predict", json={"features": features(normal), "model": model, "true_label": "BENIGN"}).json()
    assert not n["is_malicious"] and n["attack_category"] == "Normal"


def test_prediction_is_stored_in_postgres(client, demo):
    row = first(demo, "PortScan")
    p = client.post("/predict", json={"features": features(row), "true_label": row["Label"], "source": "sample"}).json()
    stored = client.get(f"/detections/{p['id']}").json()
    assert stored["attack_category"] == p["attack_category"]
    assert stored["source"] == "sample" and stored["true_label"] == row["Label"]
    assert stored["features"]["Destination Port"] == row["Destination Port"]
    assert client.get("/detections/999999999").status_code == 404


def test_null_values_are_imputed(client, demo):
    f = features(first(demo, "Normal"))
    f["Flow Bytes/s"] = None
    assert client.post("/predict", json={"features": f}).status_code == 200


def test_batch(client, demo):
    rows = pd.concat([demo[demo["Category"] == c].head(3) for c in ["Normal", "DoS", "BruteForce"]])
    r = client.post("/predict/batch", json={"records": [features(x) for _, x in rows.iterrows()]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 9 and body["malicious"] >= 5
    assert sum(body["by_category"].values()) == 9


def test_csv_upload_with_labels(client, demo):
    sample = demo.groupby("Category").head(4).drop(columns=["Category"])
    files = {"file": ("traffic.csv", sample.to_csv(index=False), "text/csv")}
    r = client.post("/predict/upload", files=files, data={"model": "random_forest"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == len(sample) and body["batch_id"] > 0
    assert body["accuracy_vs_labels"] >= 0.8


def test_template_csv_can_be_uploaded_back(client):
    t = client.get("/samples/template.csv")
    assert t.status_code == 200 and "Label" in t.text.splitlines()[0]
    r = client.post("/predict/upload", files={"file": ("t.csv", t.content, "text/csv")})
    assert r.status_code == 200 and r.json()["count"] == len(pd.read_csv(io.BytesIO(t.content)))


def test_random_sample_endpoint(client):
    s = client.get("/samples/random", params={"category": "WebAttack"}).json()
    assert s["true_category"] == "WebAttack" and len(s["features"]) > 20
    assert client.get("/samples/random", params={"category": "Nope"}).status_code == 404


# ------------------------------------------------------------------ bad input
def test_invalid_inputs_are_rejected_cleanly(client, demo):
    good = features(first(demo, "Normal"))
    missing = dict(good)
    missing.pop("Destination Port")
    assert client.post("/predict", json={"features": missing}).status_code == 422
    assert client.post("/predict", json={"features": {**good, "Not A Feature": 1}}).status_code == 422
    assert client.post("/predict", json={"features": {}}).status_code == 422
    assert client.post("/predict", json={"features": good, "model": "svm"}).status_code == 400
    bad = '{"features": {"Destination Port": NaN}}'
    r = client.post("/predict", content=bad, headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["detail"]


def test_bad_uploads(client):
    assert client.post("/predict/upload", files={"file": ("x.csv", "a,b\n1,2\n", "text/csv")}).status_code == 422
    assert client.post("/predict/upload", files={"file": ("x.csv", "", "text/csv")}).status_code == 400


def test_batch_size_limit(client, demo):
    rec = features(first(demo, "Normal"))
    limit = client.app.state.settings.max_batch_size
    assert client.post("/predict/batch", json={"records": [rec] * (limit + 1)}).status_code == 413


# ------------------------------------------------------------------ dashboard SQL
def test_stats_and_history(client):
    s = client.get("/stats", params={"hours": 24}).json()
    assert s["summary"]["total"] >= 10
    assert s["summary"]["malicious"] + s["summary"]["normal"] == s["summary"]["total"]
    assert sum(c["count"] for c in s["categories"]) == s["summary"]["total"]
    assert [x["severity"] for x in s["severity"]] == sorted(
        [x["severity"] for x in s["severity"]], key=["Low", "Medium", "High", "Critical"].index)
    assert s["timeline"] and s["live_accuracy"]
    assert all(r["is_malicious"] for r in s["recent"])

    h = client.get("/detections", params={"malicious": True, "limit": 5}).json()
    assert h["total"] >= 1 and all(i["is_malicious"] for i in h["items"])


def test_models_loaded_once(client):
    for _ in range(3):
        client.get("/model-info")
    assert client.load_calls["n"] == 1


def test_clear_history(client):
    assert client.delete("/detections").json()["deleted"] > 0
    assert client.get("/stats").json()["summary"]["total"] == 0
