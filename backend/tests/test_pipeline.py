"""Tests for QuantConfig defaults and monitoring helpers."""
import tempfile
from pathlib import Path

import pytest

from blockquant.models import QuantConfig, QuantFormat
from blockquant.monitoring import (
    record_job_start,
    record_job_complete,
    get_daily_stats,
    get_leaderboard,
    get_recent_jobs,
)


@pytest.fixture
def workspace():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_quant_config_defaults():
    config = QuantConfig(model_id="test/model")
    assert config.format == QuantFormat.EXL3
    assert config.variants == ["4.0"]
    assert config.provider == "local"
    assert config.verify_quality is True


def test_monitoring_roundtrip(workspace):
    record_job_start(workspace, "job-1", "model/a", "exl3", ["4.0"], "local")
    record_job_complete(workspace, "job-1", True, 120.0, "local")

    stats = get_daily_stats(workspace)
    assert stats["jobs_started"] == 1
    assert stats["jobs_completed"] == 1
    assert stats["successes"] == 1
    assert stats["success_rate"] == 1.0

    leaderboard = get_leaderboard(workspace, limit=10)
    assert len(leaderboard) == 1
    assert leaderboard[0]["model_id"] == "model/a"

    recent = get_recent_jobs(workspace, limit=5)
    assert len(recent) == 1
    assert recent[0]["success"] is True
