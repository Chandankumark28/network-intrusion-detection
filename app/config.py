"""Settings read from environment variables (a local .env file is loaded automatically)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: os.environ.get(
        "DATABASE_URL", "postgresql+psycopg://nids:nids@127.0.0.1:5432/nids"))
    models_dir: Path = field(default_factory=lambda: Path(os.environ.get("NIDS_MODELS_DIR", PROJECT_ROOT / "models")))
    figures_dir: Path = field(default_factory=lambda: Path(os.environ.get("NIDS_FIGURES_DIR", PROJECT_ROOT / "reports" / "figures")))
    load_tensorflow: bool = field(default_factory=lambda: os.environ.get("LOAD_TENSORFLOW", "true").lower() in {"1", "true", "yes"})
    max_batch_size: int = field(default_factory=lambda: int(os.environ.get("MAX_BATCH_SIZE", "5000")))


def get_settings() -> Settings:
    return Settings()
