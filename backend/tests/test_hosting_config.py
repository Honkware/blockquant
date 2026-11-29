"""Static validation tests for production Dockerfiles, Compose topology, Caddyfile, and hosting config."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def test_docker_compose_topology_is_hardened_and_minimal():
    cfg = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))
    services = cfg["services"]
    assert set(services.keys()) == {"api", "bot", "caddy"}
    assert "redis" not in services
    assert "worker" not in services

    api = services["api"]
    assert "ports" not in api
    assert api["environment"]["BLOCKQUANT_DB_PATH"] == "/data/blockquant.db"
    assert "blockquant-data:/data" in api["volumes"]
    assert api["restart"] == "unless-stopped"
    assert "healthcheck" in api
    assert "/api/v1/health" in " ".join(str(x) for x in api["healthcheck"]["test"])

    bot = services["bot"]
    assert "ports" not in bot
    assert bot["environment"]["BLOCKQUANT_API_URL"] == "http://api:8000"
    assert bot["depends_on"]["api"]["condition"] == "service_healthy"
    assert bot["restart"] == "unless-stopped"

    caddy = services["caddy"]
    assert caddy["image"] == "caddy:2-alpine"
    assert "80:80" in caddy["ports"]
    assert "443:443" in caddy["ports"]
    assert "./Caddyfile:/etc/caddy/Caddyfile:ro" in caddy["volumes"]
    assert "caddy-data:/data" in caddy["volumes"]
    assert "caddy-config:/config" in caddy["volumes"]
    assert caddy["restart"] == "unless-stopped"

    volumes = cfg["volumes"]
    assert {"blockquant-data", "caddy-data", "caddy-config"}.issubset(volumes.keys())


def test_backend_dockerfile_is_multistage_non_root_and_control_plane_only():
    text = (REPO / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert text.count("FROM python:3.12-slim") == 2
    assert "USER blockquant" in text
    assert "HEALTHCHECK" in text
    assert "http://127.0.0.1:8000/api/v1/health" in text
    assert "uvicorn" in text and "api.main:app" in text
    for asset in ("gpu_table.json", "arch_support.json", "templates"):
        assert asset in text
    for forbidden in ("torch", "celery", "redis", ".[dev]", ".[ml]"):
        assert forbidden not in text


def test_root_dockerfile_and_package_start_are_production_safe():
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    assert text.count("FROM node:20-slim") == 2
    assert "npm ci --omit=dev" in text
    assert "ENV NODE_ENV=production" in text
    assert "USER node" in text
    assert 'CMD ["node", "src/index.js"]' in text
    assert "COPY scripts" not in text
    assert "python" not in text.lower()

    pkg = json.loads((REPO / "package.json").read_text(encoding="utf-8"))
    assert "cross-env" not in pkg["scripts"]["start"]
    assert pkg["scripts"]["start"] == "node src/index.js"


def test_caddyfile_proxies_api_sse_and_colab_oauth_only():
    text = (REPO / "Caddyfile").read_text(encoding="utf-8")
    assert "path /api/*" in text
    assert "flush_interval -1" in text
    assert "path /auth/colab/*" in text
    assert "reverse_proxy api:8000" in text
    assert "respond 404" in text


def test_env_example_and_docs_have_current_keys_and_no_stale_references():
    env_text = (REPO / ".env.example").read_text(encoding="utf-8")
    for required_key in (
        "BLOCKQUANT_API_URL=",
        "BLOCKQUANT_API_TOKEN=",
        "BLOCKQUANT_ADMIN_TOKEN=",
        "BLOCKQUANT_SECRET_KEY=",
        "BLOCKQUANT_DB_PATH=",
        "CADDY_DOMAIN=",
        "COLAB_OAUTH_CLIENT_ID=",
        "COLAB_OAUTH_CLIENT_SECRET=",
        "COLAB_OAUTH_REDIRECT_URI=",
        "BLOCKQUANT_CHECKPOINT_REPO=",
        "RUNPOD_SSH_KEY_PATH=",
    ):
        assert required_key in env_text

    doc_paths = [
        REPO / ".env.example",
        REPO / "README.md",
        REPO / "CONTRIBUTING.md",
        REPO / "docs" / "API.md",
        REPO / "docs" / "COLAB.md",
        REPO / "docs" / "RUNPOD.md",
        REPO / "docs" / "LOCAL.md",
        REPO / "docs" / "RECEIPTS.md",
    ]
    stale_tokens = (
        "celery",
        "redis",
        "log_dashboard",
        "Field Journal",
        "KIMI_",
        "CHAT_",
        "data/jobs.json",
        "EXLLAMAV3_DIR",
        "PYTHON_BIN",
        "pipeline.py",
        "detached.js",
    )
    for path in doc_paths:
        assert path.is_file(), f"Missing doc file: {path}"
        content = path.read_text(encoding="utf-8")
        low = content.lower()
        for tok in stale_tokens:
            assert tok.lower() not in low, f"Stale reference {tok!r} found in {path.name}"

