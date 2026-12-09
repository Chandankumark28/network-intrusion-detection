"""Static validation of the Docker setup (+ `docker compose config` when the Docker CLI is installed)."""
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())


def test_services_db_and_app(compose):
    s = compose["services"]
    assert {"db", "app"} <= set(s)
    assert s["db"]["image"].startswith("postgres")
    assert "healthcheck" in s["db"]
    assert s["app"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert "HEALTHCHECK" in (ROOT / "docker" / "Dockerfile").read_text()


def test_persistent_postgres_volume(compose):
    assert "pg_data" in compose["volumes"]
    assert any(v.startswith("pg_data:") for v in compose["services"]["db"]["volumes"])


def test_no_hardcoded_secrets():
    text = (ROOT / "docker-compose.yml").read_text()
    assert "${POSTGRES_PASSWORD" in text
    assert "change-me" in (ROOT / ".env.example").read_text()
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()


def test_dockerfile_copies_existing_paths():
    for line in (ROOT / "docker" / "Dockerfile").read_text().splitlines():
        if line.startswith("COPY "):
            for src in line.split()[1:-1]:
                assert (ROOT / src).exists(), f"{src} missing"


@pytest.mark.skipif(shutil.which("docker") is None, reason="Docker CLI not installed on this machine")
def test_docker_compose_config_is_valid():
    env = ROOT / ".env" if (ROOT / ".env").exists() else ROOT / ".env.example"
    r = subprocess.run(["docker", "compose", "--env-file", str(env), "config", "--quiet"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
