"""Every long phase the runner prints has to reach the controller."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.providers.runpod.provider import RunPodProvider  # noqa: E402

RUNNER_DIR = ROOT / "src/blockquant/runner"

QUIET = {
    "gpu", "disk", "config", "tokenizer", "preprocess",
    "skip", "collection",
}


def _printed_prefixes() -> set[str]:
    out = set()
    for py_file in sorted(RUNNER_DIR.rglob("*.py")):
        for node in ast.walk(ast.parse(py_file.read_text())):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print"):
                continue
            if not node.args:
                continue
            a = node.args[0]
            first = a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else (
                a.values[0].value if isinstance(a, ast.JoinedStr) and a.values
                and isinstance(a.values[0], ast.Constant) else "")
            if (m := re.match(r"\[([a-z_]+)\]", str(first))):
                out.add(m.group(1))
    return out


def test_every_phase_the_pod_prints_is_a_marker_or_declared_quiet():
    markers = RunPodProvider._PROGRESS_MARKERS
    missing = sorted(p for p in _printed_prefixes()
                     if p not in QUIET and rf"\[{p}\]" not in markers)
    assert not missing, (
        f"blockquant.runner prints {missing} and the controller filters it out. A phase with no "
        f"marker freezes the stall clock -- add it to _PROGRESS_MARKERS, or to QUIET here "
        f"if it is genuinely brief.")


def test_the_prefix_scan_actually_finds_things():
    found = _printed_prefixes()
    assert {"sc", "kl", "download", "upload"} <= found, found
