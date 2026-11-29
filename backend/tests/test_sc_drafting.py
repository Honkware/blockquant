"""Drafting on the trace stage, and refusing to guess about it."""
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner.selfcal_runner import _has_mtp, _run_sc_stages  # noqa: E402


def _index(tmp_path, keys):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "m.safetensors" for k in keys}}))
    return tmp_path


def test_weights_present_means_yes(tmp_path):
    assert _has_mtp(_index(tmp_path, [
        "mtp.fc.weight", "mtp.layers.0.mlp.down_proj.weight",
        "model.layers.0.self_attn.q_proj.weight"]))


def test_no_weights_means_no(tmp_path):
    assert not _has_mtp(_index(tmp_path, [
        "model.layers.0.self_attn.q_proj.weight", "lm_head.weight"]))


def test_a_directory_with_nothing_readable_is_no(tmp_path):
    assert not _has_mtp(tmp_path)
    assert not _has_mtp(tmp_path / "nope")


def test_a_broken_index_is_no_rather_than_a_crash(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text("{not json")
    assert not _has_mtp(tmp_path)


def test_drafting_is_attempted_only_where_the_weights_are():
    src = inspect.getsource(_run_sc_stages)
    i = src.index("trace_argv = [")
    j = src.index("sc_rfn_probe", i)
    block = src[i:j]
    assert "_has_mtp(donor_dir)" in block, (
        "drafting is not gated on the donor actually having MTP weights")
    assert '"-mtp"' in block


def test_a_drafting_failure_falls_back_instead_of_losing_the_pod():
    src = inspect.getsource(_run_sc_stages)
    i = src.index("trace_argv = [")
    j = src.index("sc_rfn_probe", i)
    block = src[i:j]
    assert "except RuntimeError" in block, "an MTP failure would kill the job"
    assert block.count('stage("sc_trace"') >= 2, "there is no retry without -mtp"


def test_the_trace_is_not_run_tensor_parallel():
    src = inspect.getsource(_run_sc_stages)
    i = src.index("trace_argv = [")
    j = src.index("sc_rfn_probe", i)
    assert '"-tp"' not in src[i:j]
