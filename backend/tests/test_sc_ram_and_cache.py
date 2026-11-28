"""What sc_measure is told it may spend on pending states, and what survives a crash."""
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner import cli as runner_cli  # noqa: E402
from blockquant.runner.selfcal_runner import (  # noqa: E402
    _container_ram_budget_gb,
    _heartbeat,
    _run_sc_stages,
)

GB = 1024 ** 3


def _v2(root, limit, current, inactive=0):
    root.mkdir(parents=True, exist_ok=True)
    (root / "memory.max").write_text(str(limit))
    (root / "memory.current").write_text(str(current))
    (root / "memory.stat").write_text(f"anon 1\ninactive_file {inactive}\nactive_file 2\n")
    return root


def _v1(root, limit, usage, inactive=0):
    m = root / "memory"
    m.mkdir(parents=True, exist_ok=True)
    (m / "memory.limit_in_bytes").write_text(str(limit))
    (m / "memory.usage_in_bytes").write_text(str(usage))
    (m / "memory.stat").write_text(f"cache 1\ntotal_inactive_file {inactive}\n")
    return root


def test_v2_budget_comes_from_the_container_limit(tmp_path):
    root = _v2(tmp_path, 120 * GB, 20 * GB)
    assert _container_ram_budget_gb(0.4, str(root)) == pytest.approx(40.0)


def test_v1_budget_comes_from_the_container_limit(tmp_path):
    root = _v1(tmp_path, 120 * GB, 20 * GB)
    assert _container_ram_budget_gb(0.4, str(root)) == pytest.approx(40.0)


def test_page_cache_is_not_counted_as_used(tmp_path):
    root = _v2(tmp_path, 120 * GB, 80 * GB, inactive=60 * GB)
    assert _container_ram_budget_gb(0.4, str(root)) == pytest.approx(40.0)


def test_no_limit_means_no_override(tmp_path):
    assert _container_ram_budget_gb(0.4, str(_v2(tmp_path / "a", "max", 1 * GB))) is None
    assert _container_ram_budget_gb(0.4, str(_v1(tmp_path / "b", 2 ** 63 - 4096, 1 * GB))) is None


def test_no_cgroup_at_all_means_no_override(tmp_path):
    assert _container_ram_budget_gb(0.4, str(tmp_path / "nothing-here")) is None


def test_it_never_hands_back_less_than_a_floor(tmp_path):
    root = _v2(tmp_path, 10 * GB, 9 * GB)
    assert _container_ram_budget_gb(0.4, str(root)) == 4.0


def test_an_exhausted_container_returns_none_rather_than_a_negative(tmp_path):
    root = _v2(tmp_path, 10 * GB, 11 * GB)
    assert _container_ram_budget_gb(0.4, str(root)) is None


def test_the_cache_saves_after_each_expensive_stage():
    fn = inspect.getsource(_run_sc_stages)
    assert "on_built(name)" in fn
    assert '("sc_trace", "sc_rfn_probe", "sc_measure")' in fn
    caller = inspect.getsource(runner_cli.run_job)
    assert "on_built=_save" in caller
    assert "_built = any(" not in caller, "the all-stages-or-nothing save is back"


def test_a_status_line_is_forwarded_before_the_next_beat(capsys):
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c",
         "print(' -- Fan-out: 9001 experiments in 1 pass(es); budget 512.0 GiB');"
         "print('noise'); print('more noise')"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    _heartbeat(proc, "sc_measure", every=3600)
    proc.wait()
    out = capsys.readouterr().out
    assert "Fan-out: 9001 experiments" in out
    assert "noise" not in out, "ordinary lines should still wait for a beat"


def test_a_warning_line_is_forwarded_too(capsys):
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", "print(' !! Collected only 400,000 of 512,000')"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    _heartbeat(proc, "sc_trace", every=3600)
    proc.wait()
    assert "Collected only 400,000" in capsys.readouterr().out
