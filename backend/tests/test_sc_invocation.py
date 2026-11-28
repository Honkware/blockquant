"""How sc_measure is invoked, against what its own documentation asks for."""
import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner.selfcal_runner import _sc_cache_key  # noqa: E402

SRC = ROOT / "src/blockquant/runner/selfcal_runner.py"
MEASURE = ROOT / "src/blockquant/selfcal/sc_measure.py"


def _runner():
    for node in ast.walk(ast.parse(SRC.read_text())):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_sc_stages":
            return node
    pytest.fail("_run_sc_stages is gone from selfcal_runner.py")


def _elts(lst):
    return [e.value if isinstance(e, ast.Constant) else ast.unparse(e) for e in lst.elts]


def _stage_argv(name: str) -> list:
    fn = _runner()
    for node in ast.walk(fn):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "stage"
                and node.args and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == name):
            continue
        arg = node.args[1]
        if isinstance(arg, ast.BinOp):
            arg = arg.left
        if isinstance(arg, ast.List):
            return _elts(arg)
        if isinstance(arg, ast.Name):
            parts = []
            for n in ast.walk(fn):
                if (isinstance(n, ast.Assign) and isinstance(n.value, ast.List)
                        and any(getattr(t, "id", "") == arg.id for t in n.targets)):
                    parts.append((n.lineno, _elts(n.value)))
                elif (isinstance(n, ast.AugAssign) and isinstance(n.value, ast.List)
                        and getattr(n.target, "id", "") == arg.id):
                    parts.append((n.lineno, _elts(n.value)))
            return [e for _, elts in sorted(parts) for e in elts]
    pytest.fail(f"no stage({name!r}) call in selfcal_runner.py")


def _follows(argv, flag, value) -> bool:
    return any(a == flag and b == value for a, b in zip(argv, argv[1:]))


def test_the_measurement_uses_shaped_noise():
    argv = _stage_argv("sc_measure")
    assert "--shaped" in argv or "-sh" in argv, (
        "sc_measure is measuring with iid noise, which its own header documents as "
        "a median 1.95x KL overestimate, up to 5.8x per-type")


def test_shaped_is_what_the_script_recommends():
    help_text = MEASURE.read_text()
    m = re.search(r'"-sh",\s*"--shaped".*?help\s*=\s*"([^"]+)"', help_text, re.S)
    assert m, "the --shaped flag is gone from sc_measure"
    assert "recommend" in m.group(1).lower(), m.group(1)


def test_the_measurement_is_anchored_to_the_probe():
    argv = _stage_argv("sc_measure")
    assert "-rr" in argv or "--rfn_ref" in argv, (
        "sc_rfn_probe's per-tensor anchors never reach sc_measure, so every tensor "
        "is probed at the same global --rfn")


def test_the_probe_output_is_what_gets_passed():
    argv = _stage_argv("sc_measure")
    assert _follows(argv, "-rr", "str(rfn)"), argv


def test_optimize_still_gets_its_own_anchors():
    argv = _stage_argv("sc_optimize")
    assert "-rr" in argv, "sc_optimize lost its rfn anchors"


def test_the_trace_is_the_packed_safetensors_not_the_json():
    argv = _stage_argv("sc_measure")
    assert _follows(argv, "-tr", "str(cal)"), argv


def test_a_shaped_measurement_cannot_be_served_from_an_iid_cache():
    key = _sc_cache_key("Qwen/Qwen2.5-7B", "rev", "Honkware/d", 250, 2048)
    assert "noise" in key, "cache key does not record the noise model"
    assert key["schema"] == 2, "cache schema was not bumped past the iid entries"


def test_the_measurement_is_told_what_ram_it_actually_has():
    assert "--max-sys" in _stage_argv("sc_measure")
