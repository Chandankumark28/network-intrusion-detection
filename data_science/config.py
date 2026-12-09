"""Central configuration for the data-science and deep-learning pipelines."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Large data lives outside the repository (and outside cloud-synced folders) by default.
DATA_DIR = Path(os.environ.get("NIDS_DATA_DIR", Path.home() / "nids-data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = Path(os.environ.get("NIDS_MODELS_DIR", PROJECT_ROOT / "models"))
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_FILE = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
LABEL_COLUMN = "Label"
CATEGORY_COLUMN = "Category"

# Split sizes (fractions of the de-duplicated dataset).
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Training-set rebalancing: majority classes are randomly undersampled to these caps.
# Validation and test sets keep the natural class distribution.
TRAIN_CAP_NORMAL = 250_000
TRAIN_CAP_ATTACK = 50_000

# Original CICIDS2017 labels -> attack category used by the models.
LABEL_TO_CATEGORY = {
    "BENIGN": "Normal",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Bot": "Botnet",
    "Infiltration": "Infiltration",
    # Heartbleed has only 11 flows in the whole dataset; it is grouped with
    # Infiltration as a "host compromise / exploitation" category.
    "Heartbleed": "Infiltration",
}

CATEGORIES = ["Normal", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet", "Infiltration"]

# Base severity (0-1) of each category, used to build the risk-score target.
CATEGORY_SEVERITY = {
    "Normal": 0.0,
    "PortScan": 0.40,
    "BruteForce": 0.60,
    "WebAttack": 0.70,
    "Botnet": 0.75,
    "DoS": 0.80,
    "DDoS": 0.90,
    "Infiltration": 0.95,
}

RECOMMENDED_ACTIONS = {
    "Normal": "No action required. Continue routine monitoring.",
    "DoS": "Rate-limit or block the offending source, enable SYN cookies / connection limits on the target service and check service availability.",
    "DDoS": "Activate upstream DDoS mitigation (scrubbing / CDN), apply geo or ASN filtering and scale the targeted service.",
    "PortScan": "Block the scanning source at the perimeter firewall, review exposed ports and increase logging for follow-up activity.",
    "BruteForce": "Lock or throttle targeted accounts, enforce MFA, block the source IP and audit authentication logs for successful logins.",
    "WebAttack": "Enable/verify WAF rules (SQLi/XSS), review application input validation and inspect web-server logs for compromise.",
    "Botnet": "Isolate the internal host, block command-and-control destinations and run endpoint malware scanning.",
    "Infiltration": "Isolate affected hosts immediately, start incident response, preserve forensic evidence and rotate credentials.",
}

SEVERITY_BANDS = [(25.0, "Low"), (50.0, "Medium"), (75.0, "High"), (100.1, "Critical")]


def severity_from_score(score: float) -> str:
    for upper, name in SEVERITY_BANDS:
        if score < upper:
            return name
    return "Critical"


def normalize_label(raw: str) -> str:
    """Normalise the label spellings found in the CSV files (e.g. the mis-encoded dash)."""
    import re

    label = str(raw).strip()
    if label.lower().startswith("web attack"):
        tail = re.sub(r"^[^A-Za-z0-9]+", "", label[len("web attack"):]).strip()
        return f"Web Attack - {tail}"
    return label


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
