"""Network Intrusion Detection & Threat Prediction System - FastAPI app.

Serves the web interface, the prediction endpoints and the dashboard data. Every prediction is stored in PostgreSQL.

Run:   uvicorn app.main:app --port 8000
Open:  http://localhost:8000        (interface)   http://localhost:8000/docs   (API docs)
"""
from __future__ import annotations

import io
import logging
import math
import time
from contextlib import asynccontextmanager
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import storage
from app.config import PROJECT_ROOT, get_settings
from app.database import Base, UploadBatch, make_engine, make_session_factory
from app.predictor import FeatureError, Predictor
from app.schemas import BatchRequest, BatchResponse, Prediction, PredictRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC_DIR = PROJECT_ROOT / "app" / "static"
STARTED = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)              # creates the PostgreSQL tables if they don't exist yet
    app.state.engine = engine
    app.state.sessions = make_session_factory(engine)
    app.state.predictor = Predictor(settings).load()  # models are loaded ONCE, not per request
    yield
    engine.dispose()


app = FastAPI(
    title="Network Intrusion Detection & Threat Prediction API",
    version="2.0.0",
    description="Detects malicious network traffic with a Random Forest (Scikit-learn) and a neural network (TensorFlow) "
                "trained on CICIDS2017. Every prediction is stored in PostgreSQL.",
    lifespan=lifespan,
)


def db(request: Request):
    session: Session = request.app.state.sessions()
    try:
        yield session
    finally:
        session.close()


def predictor(request: Request) -> Predictor:
    return request.app.state.predictor


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    # Never echo the raw input back: NaN/Infinity would make the error response itself invalid JSON.
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": list(e.get("loc", [])), "msg": e.get("msg", "")} for e in exc.errors()]})


@app.exception_handler(FeatureError)
async def feature_error(_: Request, exc: FeatureError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _run(p: Predictor, records: list[dict], model: str | None):
    try:
        return p.predict(records, model)
    except KeyError:
        raise HTTPException(400, detail=f"Unknown model '{model}'. Use one of: {list(p.models)}")


def _batch_response(rows, results, model, latency, batch_id=None) -> dict:
    preds = []
    for row, r in zip(rows, results):
        preds.append({**r, "id": row.id, "true_label": row.true_label,
                      "correct": storage.label_matches(row.true_label, r["attack_category"])})
    judged = [p["correct"] for p in preds if p["correct"] is not None]
    return {"batch_id": batch_id, "count": len(preds), "malicious": sum(p["is_malicious"] for p in preds),
            "model": model, "latency_ms": latency, "accuracy_vs_labels": round(sum(judged) / len(judged), 4) if judged else None,
            "by_category": storage.category_counts(results), "predictions": preds}


# ------------------------------------------------------------------ service info
@app.get("/health", tags=["service"])
def health(request: Request):
    body = {"status": "ok", "models_loaded": list(request.app.state.predictor.models), "uptime_seconds": round(time.time() - STARTED)}
    try:
        with request.app.state.engine.connect() as c:
            body["database"] = c.execute(text("SELECT version()")).scalar().split(",")[0]
    except Exception as exc:
        body.update(status="degraded", database=f"unreachable ({exc.__class__.__name__})")
    return JSONResponse(status_code=200 if body["status"] == "ok" else 503, content=body)


@app.get("/model-info", tags=["models"])
def model_info(p: Predictor = Depends(predictor)):
    return p.info()


@app.get("/metrics", tags=["models"])
def metrics(p: Predictor = Depends(predictor)):
    """Evaluation results of every trained model on the held-out CICIDS2017 test set."""
    return {"model_version": p.version, **p.metrics}


# ------------------------------------------------------------------ predictions
@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(body: PredictRequest, p: Predictor = Depends(predictor), session: Session = Depends(db)):
    """Classify one network flow and store the result in PostgreSQL."""
    results, model, latency = _run(p, [body.features], body.model)
    [row] = storage.save(session, [body.features], results, body.source, latency, [body.true_label])
    return {**results[0], "id": row.id, "true_label": row.true_label, "latency_ms": latency,
            "correct": storage.label_matches(row.true_label, results[0]["attack_category"])}


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(body: BatchRequest, request: Request, p: Predictor = Depends(predictor), session: Session = Depends(db)):
    """Classify many flows at once (up to MAX_BATCH_SIZE) and store them."""
    if len(body.records) > request.app.state.settings.max_batch_size:
        raise HTTPException(413, detail=f"At most {request.app.state.settings.max_batch_size} records per request")
    results, model, latency = _run(p, body.records, body.model)
    rows = storage.save(session, body.records, results, "api", latency)
    return _batch_response(rows, results, model, latency)


@app.post("/predict/upload", response_model=BatchResponse, tags=["prediction"])
async def predict_upload(request: Request, file: UploadFile = File(...), model: str | None = Form(None),
                         p: Predictor = Depends(predictor), session: Session = Depends(db)):
    """Upload a CSV of flows (CICIDS2017 / CICFlowMeter columns; optional 'Label' column) and analyse every row."""
    raw = await file.read()
    if len(raw) > 50 * 2**20:
        raise HTTPException(413, detail="File larger than 50 MB")
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1", low_memory=False)
    except Exception:
        raise HTTPException(400, detail="Could not read the file as CSV")
    df.columns = df.columns.str.strip()
    if df.empty:
        raise HTTPException(400, detail="The CSV file has no rows")
    limit = request.app.state.settings.max_batch_size
    if len(df) > limit:
        raise HTTPException(413, detail=f"At most {limit} rows per file (this one has {len(df)})")
    labels = df["Label"].astype(str).tolist() if "Label" in df.columns else None
    feats = df[[c for c in df.columns if c in set(p.pipeline.raw_features_)]]
    missing = [c for c in p.pipeline.required_features_ if c not in feats.columns]
    if missing:
        raise HTTPException(422, detail=f"CSV is missing required columns: {missing[:10]}{' ...' if len(missing) > 10 else ''}. "
                                        "Download the template to see the expected format.")
    feats = feats.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    records = [{k: (None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)) for k, v in row.items()}
               for row in feats.to_dict(orient="records")]
    results, model_name, latency = _run(p, records, model or None)
    batch = UploadBatch(filename=(file.filename or "upload.csv")[:255], model_name=model_name, total_rows=len(results),
                        malicious_rows=sum(r["is_malicious"] for r in results))
    session.add(batch)
    rows = storage.save(session, records, results, "csv", latency, labels, batch)
    return _batch_response(rows, results, model_name, latency, batch.id)


# ------------------------------------------------------------------ real example flows
@lru_cache(maxsize=1)
def _samples() -> pd.DataFrame:
    return pd.read_csv(get_settings().models_dir / "demo_test_sample.csv")


@app.get("/samples/random", tags=["samples"])
def random_sample(category: str | None = Query(None, description="Normal, DoS, DDoS, PortScan, BruteForce, WebAttack, Botnet, Infiltration")):
    """A real flow from the held-out CICIDS2017 test set (never used for training)."""
    df = _samples()
    if category:
        df = df[df["Category"] == category]
        if df.empty:
            raise HTTPException(404, detail=f"No sample for category '{category}'")
    row = df.sample(1, random_state=np.random.randint(0, 2**31 - 1)).iloc[0]
    feats = {k: (None if pd.isna(v) else float(v)) for k, v in row.drop(["Label", "Category"]).items()}
    return {"true_label": row["Label"], "true_category": row["Category"], "features": feats}


@app.get("/samples/template.csv", tags=["samples"])
def template_csv():
    """A ready-to-upload CSV with 40 real test flows (mixed categories) to try the upload feature."""
    df = _samples()
    out = pd.concat([g.sample(min(len(g), 5), random_state=1) for _, g in df.groupby("Category")]).sample(frac=1, random_state=2)
    return Response(out.drop(columns=["Category"]).to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=nids_sample_traffic.csv"})


# ------------------------------------------------------------------ history & dashboard
@app.get("/detections", tags=["history"])
def detections(limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0), category: str | None = None,
               malicious: bool | None = None, session: Session = Depends(db)):
    """Stored predictions, newest first."""
    return storage.history(session, limit, offset, category, malicious)


@app.get("/detections/{prediction_id}", tags=["history"])
def detection(prediction_id: int, session: Session = Depends(db)):
    from app.database import TrafficPrediction

    row = session.get(TrafficPrediction, prediction_id)
    if row is None:
        raise HTTPException(404, detail="Not found")
    return storage.to_dict(row, include_features=True)


@app.delete("/detections", tags=["history"])
def clear_detections(session: Session = Depends(db)):
    """Delete the stored history (start the dashboard fresh)."""
    return {"deleted": storage.clear(session)}


@app.get("/stats", tags=["history"])
def stats(hours: int = Query(24, ge=1, le=24 * 365), session: Session = Depends(db)):
    """Dashboard numbers, computed with SQL in PostgreSQL."""
    return storage.dashboard(session, hours)


# ------------------------------------------------------------------ web interface
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
_fig = get_settings().figures_dir
if _fig.exists():
    app.mount("/figures", StaticFiles(directory=_fig), name="figures")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
