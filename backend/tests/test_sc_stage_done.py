"""A streaming stage is finished when its file has contents, not when it exists."""
import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner.selfcal_runner import _measured_all  # noqa: E402

SRC = ROOT / "src/blockquant/runner/selfcal_runner.py"


@pytest.fixture
def done(tmp_path):
    """done(measure_obj, n_rfn) -> the predicate's verdict."""
    def run(measure_obj, n_rfn=151):
        m = tmp_path / "measure.json"
        r = tmp_path / "rfn.json"
        m.write_text(measure_obj if isinstance(measure_obj, str) else json.dumps(measure_obj))
        r.write_text(json.dumps({"results": [{"key": f"t{i}"} for i in range(n_rfn)]}))
        return _measured_all(m, r)
    return run


HEADER = {"model": "/m", "rows": 10, "length": 1024, "mode": "iid", "results": []}


def _measured(n):
    return {**HEADER, "results": [{"key": f"t{i}", "rfn": 0.07} for i in range(n)]}


def test_the_header_sc_measure_writes_first_is_not_a_finished_stage(done):
    assert not done(HEADER)


def test_a_partial_measurement_is_not_a_finished_stage(done):
    assert not done(_measured(50))


def test_a_complete_measurement_is_done(done):
    assert done(_measured(151))


def test_more_results_than_expected_is_still_done(done):
    assert done(_measured(151), n_rfn=140)


@pytest.mark.parametrize("content", ["", "{", '{"results": null}', "not json"])
def test_an_unreadable_or_truncated_file_is_not_done(done, content):
    assert not done(content)


def test_an_empty_probe_means_re_run_not_trust(done):
    assert not done(_measured(151), n_rfn=0)


def test_a_missing_probe_means_re_run_not_trust(tmp_path):
    m = tmp_path / "measure.json"
    m.write_text(json.dumps(_measured(151)))
    assert not _measured_all(m, tmp_path / "nope.json")


def test_sc_measure_is_the_stage_that_gets_the_content_check():
    src = SRC.read_text()
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "stage"
                and node.args and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "sc_measure"):
            assert any(k.arg == "done" for k in node.keywords), \
                "sc_measure is judged on file size again"
            return
    pytest.fail("no sc_measure stage() call in selfcal_runner.py")


def test_sc_measure_is_not_forced_onto_the_streaming_path():
    from test_sc_invocation import _stage_argv
    argv = _stage_argv("sc_measure")
    assert "--streaming" not in argv, "sc_measure pinned to the CPU-bound path"
    assert "auto" in argv, f"sc_measure should pick its load mode: {argv}"
