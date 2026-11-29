"""The KL eval has to give recurrent state slots back between rows."""
import ast
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner.config import RunnerConfig  # noqa: E402
from blockquant.runner.eval_kl import _kl_div_eval  # noqa: E402


def _forward_rows():
    tree = ast.parse(inspect.getsource(_kl_div_eval))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_forward_rows":
            return node
    pytest.fail("_forward_rows is gone from eval_kl.py")


def test_the_row_loop_returns_its_slots():
    fn = _forward_rows()
    calls = {n.func.attr for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert {"reset_states"} & calls, (
        "the row loop never returns recurrent state slots; with kl_rows over "
        "max_batch_size the eval dies partway and the card loses its KL column")


def test_the_reset_is_inside_the_row_loop():
    fn = _forward_rows()
    loops = [n for n in ast.walk(fn) if isinstance(n, ast.For)]
    assert loops, "no row loop in _forward_rows"
    assert any(
        isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
        and c.func.attr == "reset_states"
        for loop in loops for c in ast.walk(loop)
    ), "slots are returned outside the per-row loop"


def test_kl_rows_can_exceed_the_default_slot_pool():
    cfg = RunnerConfig.from_dict({"model_id": "Qwen/Qwen2.5-7B", "variants": ["4.0"]})
    assert cfg.kl_rows == 40
    assert cfg.kl_rows > 16
