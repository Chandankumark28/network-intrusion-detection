"""Saving predictions to PostgreSQL and the SQL behind the dashboard."""
from __future__ import annotations

from collections import Counter

from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session

from app.database import TrafficPrediction, UploadBatch
from data_science.config import LABEL_TO_CATEGORY, normalize_label


def label_matches(true_label: str | None, category: str) -> bool | None:
    """Did the model get the CICIDS2017 label right (same attack category)?"""
    if not true_label:
        return None
    truth = LABEL_TO_CATEGORY.get(normalize_label(true_label))
    return None if truth is None else truth == category


def save(session: Session, records: list[dict], results: list[dict], source: str, latency_ms: float,
         true_labels: list[str | None] | None = None, batch: UploadBatch | None = None) -> list[TrafficPrediction]:
    rows = []
    per_row = latency_ms / max(len(results), 1)
    for i, (feat, r) in enumerate(zip(records, results)):
        port = feat.get("Destination Port")
        row = TrafficPrediction(
            batch=batch, source=source, model_name=r["model"], predicted_class=r["predicted_class"],
            is_malicious=r["is_malicious"], attack_category=r["attack_category"], confidence=r["confidence"],
            risk_score=r["threat_risk_score"], severity=r["severity"], is_anomaly=r["is_anomaly"], cluster_id=r["cluster_id"],
            destination_port=int(port) if port is not None else None,
            true_label=(true_labels[i] if true_labels else None) or None,
            recommended_action=r["recommended_action"], class_probabilities=r["class_probabilities"],
            features=feat, latency_ms=round(per_row, 3),
        )
        session.add(row)
        rows.append(row)
    session.commit()
    return rows


def to_dict(row: TrafficPrediction, include_features: bool = False) -> dict:
    d = {
        "id": row.id, "created_at": row.created_at.isoformat() if row.created_at else None, "source": row.source,
        "model": row.model_name, "predicted_class": row.predicted_class, "is_malicious": row.is_malicious,
        "attack_category": row.attack_category, "confidence": row.confidence, "threat_risk_score": row.risk_score,
        "severity": row.severity, "is_anomaly": row.is_anomaly, "destination_port": row.destination_port,
        "true_label": row.true_label, "correct": label_matches(row.true_label, row.attack_category),
        "recommended_action": row.recommended_action, "batch_id": row.batch_id,
    }
    if include_features:
        d["features"] = row.features
        d["class_probabilities"] = row.class_probabilities
    return d


def history(session: Session, limit: int, offset: int, category: str | None, malicious: bool | None) -> dict:
    q = select(TrafficPrediction)
    if category:
        q = q.where(TrafficPrediction.attack_category == category)
    if malicious is not None:
        q = q.where(TrafficPrediction.is_malicious == malicious)
    total = session.scalar(select(func.count()).select_from(q.subquery()))
    rows = session.scalars(q.order_by(TrafficPrediction.created_at.desc(), TrafficPrediction.id.desc()).limit(limit).offset(offset)).all()
    return {"total": total, "items": [to_dict(r) for r in rows]}


# --------------------------------------------------------------- dashboard SQL (PostgreSQL)
SUMMARY_SQL = text("""
    SELECT COUNT(*)                                        AS total,
           COUNT(*) FILTER (WHERE is_malicious)            AS malicious,
           COUNT(*) FILTER (WHERE NOT is_malicious)        AS normal,
           COUNT(*) FILTER (WHERE is_anomaly)              AS anomalies,
           COUNT(*) FILTER (WHERE severity = 'Critical')   AS critical,
           COALESCE(ROUND(AVG(risk_score)::numeric, 1), 0) AS avg_risk,
           COALESCE(ROUND(AVG(latency_ms)::numeric, 2), 0) AS avg_latency_ms
    FROM traffic_predictions
""")
CATEGORY_SQL = text("""
    SELECT attack_category AS category, COUNT(*) AS count, ROUND(AVG(risk_score)::numeric, 1) AS avg_risk
    FROM traffic_predictions
    GROUP BY attack_category
    ORDER BY count DESC
""")
SEVERITY_SQL = text("""
    SELECT severity, COUNT(*) AS count
    FROM traffic_predictions
    GROUP BY severity
    ORDER BY array_position(ARRAY['Low','Medium','High','Critical']::varchar[], severity)
""")
TIMELINE_SQL = text("""
    SELECT to_char(date_trunc(:bucket, created_at), 'YYYY-MM-DD HH24:MI') AS period,
           COUNT(*) FILTER (WHERE NOT is_malicious) AS normal,
           COUNT(*) FILTER (WHERE is_malicious)     AS malicious
    FROM traffic_predictions
    WHERE created_at >= now() - make_interval(hours => :hours)
    GROUP BY 1
    ORDER BY 1
""")
PORTS_SQL = text("""
    SELECT destination_port AS port, COUNT(*) AS attacks,
           string_agg(DISTINCT attack_category, ', ' ORDER BY attack_category) AS categories
    FROM traffic_predictions
    WHERE is_malicious AND destination_port IS NOT NULL
    GROUP BY destination_port
    ORDER BY attacks DESC
    LIMIT 8
""")
ACCURACY_SQL = text("""
    SELECT model_name AS model, COUNT(*) AS labelled,
           COUNT(*) FILTER (WHERE (true_label = 'BENIGN') = (attack_category = 'Normal')) AS correct
    FROM traffic_predictions
    WHERE true_label IS NOT NULL AND true_label <> ''
    GROUP BY model_name
    ORDER BY labelled DESC
""")


def _rows(session: Session, stmt, **params) -> list[dict]:
    out = []
    for r in session.execute(stmt, params).mappings():
        out.append({k: (float(v) if hasattr(v, "is_finite") else v) for k, v in r.items()})  # Decimal -> float
    return out


def dashboard(session: Session, hours: int = 24) -> dict:
    bucket = "minute" if hours <= 2 else "hour" if hours <= 72 else "day"
    acc = _rows(session, ACCURACY_SQL)
    for a in acc:
        a["accuracy"] = round(a["correct"] / a["labelled"], 4) if a["labelled"] else None
    return {
        "summary": _rows(session, SUMMARY_SQL)[0],
        "categories": _rows(session, CATEGORY_SQL),
        "severity": _rows(session, SEVERITY_SQL),
        "timeline": _rows(session, TIMELINE_SQL, bucket=bucket, hours=hours),
        "top_ports": _rows(session, PORTS_SQL),
        "live_accuracy": acc,
        "recent": [to_dict(r) for r in session.scalars(
            select(TrafficPrediction).where(TrafficPrediction.is_malicious)
            .order_by(TrafficPrediction.created_at.desc(), TrafficPrediction.id.desc()).limit(8)).all()],
        "window_hours": hours,
    }


def clear(session: Session) -> int:
    n = session.scalar(select(func.count()).select_from(TrafficPrediction))
    session.execute(delete(TrafficPrediction))
    session.execute(delete(UploadBatch))
    session.commit()
    return int(n or 0)


def category_counts(results: list[dict]) -> dict[str, int]:
    return dict(Counter(r["attack_category"] for r in results).most_common())
