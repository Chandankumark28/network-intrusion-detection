"""PostgreSQL connection (SQLAlchemy 2 + psycopg 3) and table definitions.

Tables
  upload_batches     one row per CSV file analysed
  traffic_predictions one row per analysed network flow (the prediction result + the flow's features as JSONB)
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, create_engine, func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

JSONType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class UploadBatch(Base):
    __tablename__ = "upload_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    model_name: Mapped[str] = mapped_column(String(64))
    total_rows: Mapped[int] = mapped_column(Integer)
    malicious_rows: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    predictions: Mapped[list["TrafficPrediction"]] = relationship(back_populates="batch")


class TrafficPrediction(Base):
    __tablename__ = "traffic_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    batch_id: Mapped[int | None] = mapped_column(ForeignKey("upload_batches.id", ondelete="CASCADE"), nullable=True)
    source: Mapped[str] = mapped_column(String(16))  # manual | sample | csv | api
    model_name: Mapped[str] = mapped_column(String(64))
    predicted_class: Mapped[str] = mapped_column(String(16))  # Normal | Malicious
    is_malicious: Mapped[bool] = mapped_column(Boolean)
    attack_category: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float] = mapped_column(Float)
    risk_score: Mapped[float] = mapped_column(Float)
    severity: Mapped[str] = mapped_column(String(16))
    is_anomaly: Mapped[bool] = mapped_column(Boolean, default=False)
    cluster_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    destination_port: Mapped[int | None] = mapped_column(Integer, nullable=True)
    true_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    recommended_action: Mapped[str] = mapped_column(Text)
    class_probabilities: Mapped[dict] = mapped_column(JSONType)
    features: Mapped[dict] = mapped_column(JSONType)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)

    batch: Mapped[UploadBatch | None] = relationship(back_populates="predictions")

    __table_args__ = (
        Index("idx_pred_category_created", "attack_category", "created_at"),
        Index("idx_pred_malicious_created", "is_malicious", "created_at"),
        Index("idx_pred_severity", "severity"),
    )


def make_engine(url: str):
    return create_engine(url, pool_pre_ping=True, future=True)


def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)
