"""Which corpus the KL number is measured on."""
import ast
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner.eval_kl import _kl_div_eval, _trace_subset  # noqa: E402


def _trace(tmp_path, n):
    rows = [{"conversation": i, "turn": 0,
             "input_ids": [1, 2, 3], "response_ids": [4, 5]} for i in range(n)]
    f = tmp_path / "trace.json"
    f.write_text(json.dumps({"model": "m", "rows": rows}))
    return f


def test_a_large_trace_is_cut_to_the_requested_rows(tmp_path):
    out = _trace_subset(_trace(tmp_path, 300), 40)
    assert len(json.loads(out.read_text())["rows"]) == 40


def test_it_strides_rather_than_taking_a_prefix(tmp_path):
    out = _trace_subset(_trace(tmp_path, 300), 40)
    picked = [r["conversation"] for r in json.loads(out.read_text())["rows"]]
    assert picked != list(range(40))
    assert max(picked) > 200


def test_a_small_trace_is_used_whole(tmp_path):
    out = _trace_subset(_trace(tmp_path, 12), 40)
    assert len(json.loads(out.read_text())["rows"]) == 12


def test_it_keeps_the_qbench_row_shape(tmp_path):
    row = json.loads(_trace_subset(_trace(tmp_path, 50), 10).read_text())["rows"][0]
    assert "input_ids" in row and "response_ids" in row


@pytest.mark.parametrize("content", ["", "{}", '{"rows": []}', "not json"])
def test_an_unusable_trace_falls_back_rather_than_failing(tmp_path, content):
    f = tmp_path / "trace.json"
    f.write_text(content)
    assert _trace_subset(f, 40) is None


def test_a_missing_trace_falls_back(tmp_path):
    assert _trace_subset(tmp_path / "nope.json", 40) is None


def test_the_eval_prefers_a_trace_and_keeps_wiki2_as_the_fallback():
    body = inspect.getsource(_kl_div_eval)
    assert "test_trace" in body, "the eval cannot use a self-sampled trace"
    assert '"source": "wiki2"' in body, "wiki2 fallback is gone for models with no trace"
    assert "self-sampled trace" in body


def test_any_variant_with_a_trace_on_disk_is_scored_on_it():
    calls = []
    for path in (
        ROOT / "src/blockquant/runner/cli.py",
        ROOT / "src/blockquant/runner/eval_kl.py",
        ROOT / "src/blockquant/runner/kl_backfill.py",
    ):
        calls.extend(
            n for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_kl_div_eval"
        )
    assert calls, "no _kl_div_eval call in runner"
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        if "trace_path" not in kw:
            continue
        expr = ast.unparse(kw["trace_path"])
        assert "is_file" in expr, f"the trace is not chosen by whether it exists: {expr}"
        assert "sc" not in expr.split("."), f"still gated on the job being SC: {expr}"
