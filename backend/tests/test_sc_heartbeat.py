"""_heartbeat: a long SC stage has to keep talking."""
import ast
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner.selfcal_runner import _heartbeat, _run_sc_stages  # noqa: E402


def _run(script: str):
    return subprocess.Popen([sys.executable, "-u", "-c", script],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def test_a_tqdm_bar_is_split_on_carriage_returns(capsys):
    proc = _run("import sys\n"
                "for i in range(5): sys.stdout.write(f'\\rstep {i}/5')\n"
                "sys.stdout.write('\\ndone\\n')")
    tail = _heartbeat(proc, "sc_trace", every=0)
    proc.wait()
    assert "step 4/5" in tail
    assert tail[-1] == "done"


def test_it_reports_while_the_stage_is_still_running(capsys):
    proc = _run("import sys,time\n"
                "sys.stdout.write('\\rrow 0')\n"
                "time.sleep(0.6)\n"
                "sys.stdout.write('\\rrow 1\\n')\n")
    _heartbeat(proc, "sc_trace", every=0)
    proc.wait()
    out = capsys.readouterr().out
    assert "[sc] sc_trace:" in out and "row 0" in out, out


def test_it_does_not_print_every_fragment(capsys):
    proc = _run("import sys\n"
                "for i in range(200): sys.stdout.write(f'\\rrow {i}')\n")
    _heartbeat(proc, "sc_trace", every=3600)
    proc.wait()
    assert "[sc] sc_trace:" not in capsys.readouterr().out


def test_a_silent_stage_still_reports(capsys):
    proc = _run("import time\ntime.sleep(2.4)\n")
    _heartbeat(proc, "sc_trace", every=0.6)
    proc.wait()
    beats = [l for l in capsys.readouterr().out.splitlines() if "[sc] sc_trace:" in l]
    assert len(beats) >= 2, beats


def test_every_beat_differs_even_when_the_stage_says_nothing_new(capsys):
    proc = _run("import sys,time\nsys.stdout.write('\\rrow 0')\ntime.sleep(3.4)\n")
    _heartbeat(proc, "sc_trace", every=1.1)
    proc.wait()
    beats = [l for l in capsys.readouterr().out.splitlines() if "[sc] sc_trace:" in l]
    assert len(beats) >= 3, beats
    assert len(set(beats)) == len(beats), beats
    assert all("row 0" in b for b in beats), beats


def test_the_stages_run_unbuffered():
    runner = ast.parse(inspect.getsource(_run_sc_stages))
    for node in ast.walk(runner):
        if (isinstance(node, ast.Call)
                and getattr(getattr(node.func, "value", None), "id", "") == "subprocess"
                and getattr(node.func, "attr", "") == "Popen"):
            flags = [e.value for e in node.args[0].elts if isinstance(e, ast.Constant)]
            assert "-u" in flags, f"sc stages launched buffered: {flags}"
            return
    pytest.fail("no subprocess.Popen inside _run_sc_stages")


def test_the_last_lines_survive_for_the_error_message():
    proc = _run("import sys\nsys.stdout.write('boom: no such file\\n')")
    tail = _heartbeat(proc, "sc_measure", every=0)
    proc.wait()
    assert "boom: no such file" in tail
