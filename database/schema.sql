-- NetGuard PostgreSQL schema (PostgreSQL 15+).
-- The app creates these tables automatically on startup (SQLAlchemy create_all);
-- this file is the same schema written out for reading / manual setup:
--   psql -U nids -d nids -f database/schema.sql

-- One row per uploaded CSV file
CREATE TABLE IF NOT EXISTS upload_batches (
    id              SERIAL PRIMARY KEY,
    filename        VARCHAR(255) NOT NULL,
    model_name      VARCHAR(64)  NOT NULL,
    total_rows      INTEGER      NOT NULL,
    malicious_rows  INTEGER      NOT NULL,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

-- One row per analysed network flow (every prediction the API makes)
CREATE TABLE IF NOT EXISTS traffic_predictions (
    id                   SERIAL PRIMARY KEY,
    batch_id             INTEGER REFERENCES upload_batches(id) ON DELETE CASCADE,
    source               VARCHAR(16)  NOT NULL,          -- api | manual | sample | csv
    model_name           VARCHAR(64)  NOT NULL,          -- random_forest | tf_dnn
    predicted_class      VARCHAR(16)  NOT NULL,          -- Normal | Malicious
    is_malicious         BOOLEAN      NOT NULL,
    attack_category      VARCHAR(32)  NOT NULL,          -- Normal, DoS, DDoS, PortScan, BruteForce, WebAttack, Botnet, Infiltration
    confidence           DOUBLE PRECISION NOT NULL,
    risk_score           DOUBLE PRECISION NOT NULL,      -- 0-100
    severity             VARCHAR(16)  NOT NULL,          -- Low | Medium | High | Critical
    is_anomaly           BOOLEAN      NOT NULL,
    cluster_id           INTEGER,
    destination_port     INTEGER,
    true_label           VARCHAR(64),                    -- original CICIDS2017 label, if known
    recommended_action   TEXT         NOT NULL,
    class_probabilities  JSONB        NOT NULL,
    features             JSONB        NOT NULL,          -- the raw flow features that were submitted
    latency_ms           DOUBLE PRECISION,
    created_at           TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_traffic_predictions_created_at ON traffic_predictions (created_at);
CREATE INDEX IF NOT EXISTS idx_pred_category_created  ON traffic_predictions (attack_category, created_at);
CREATE INDEX IF NOT EXISTS idx_pred_malicious_created ON traffic_predictions (is_malicious, created_at);
CREATE INDEX IF NOT EXISTS idx_pred_severity          ON traffic_predictions (severity);
