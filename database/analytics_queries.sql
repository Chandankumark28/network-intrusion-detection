-- Useful PostgreSQL queries on the stored predictions (the dashboard uses the same ideas, see app/storage.py).

-- 1. Overall summary
SELECT COUNT(*)                                      AS total,
       COUNT(*) FILTER (WHERE is_malicious)          AS malicious,
       COUNT(*) FILTER (WHERE severity = 'Critical') AS critical,
       ROUND(AVG(risk_score)::numeric, 1)            AS avg_risk
FROM traffic_predictions;

-- 2. Attacks per category with average risk
SELECT attack_category, COUNT(*) AS flows, ROUND(AVG(risk_score)::numeric, 1) AS avg_risk
FROM traffic_predictions
GROUP BY attack_category
ORDER BY flows DESC;

-- 3. Hourly timeline of the last 24 hours
SELECT date_trunc('hour', created_at)          AS hour,
       COUNT(*) FILTER (WHERE NOT is_malicious) AS normal,
       COUNT(*) FILTER (WHERE is_malicious)     AS malicious
FROM traffic_predictions
WHERE created_at >= now() - interval '24 hours'
GROUP BY 1
ORDER BY 1;

-- 4. Most attacked destination ports
SELECT destination_port, COUNT(*) AS attacks,
       string_agg(DISTINCT attack_category, ', ') AS categories
FROM traffic_predictions
WHERE is_malicious
GROUP BY destination_port
ORDER BY attacks DESC
LIMIT 10;

-- 5. Live accuracy per model (attack vs normal) where the true label is known
SELECT model_name, COUNT(*) AS labelled,
       ROUND(AVG(((true_label = 'BENIGN') = (attack_category = 'Normal'))::int)::numeric, 4) AS accuracy
FROM traffic_predictions
WHERE true_label IS NOT NULL
GROUP BY model_name;

-- 6. Query inside the JSONB columns: attacks with a very high packet rate
SELECT id, attack_category, (features ->> 'Flow Packets/s')::float AS packets_per_s
FROM traffic_predictions
WHERE is_malicious AND (features ->> 'Flow Packets/s')::float > 100000
ORDER BY packets_per_s DESC
LIMIT 10;

-- 7. Uploaded files and how many attacks each contained
SELECT b.id, b.filename, b.model_name, b.total_rows, b.malicious_rows, b.created_at
FROM upload_batches b
ORDER BY b.created_at DESC;
