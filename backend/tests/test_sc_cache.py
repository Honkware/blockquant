"""The self-calibration cache, and above all when it must refuse."""
import inspect
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner import cli as runner_cli  # noqa: E402
from blockquant.runner.selfcal_runner import (  # noqa: E402
    _sc_cache_key,
    _sc_cache_repo,
    _sc_cache_restore,
    _sc_cache_save,
)


class _Api:
    token = "t"

    def __init__(self):
        self.uploaded = []
        self.created = []

    def create_repo(self, repo_id, **kw):
        self.created.append((repo_id, kw.get("repo_type")))

    def upload_file(self, **kw):
        self.uploaded.append(kw.get("path_in_repo"))


def _store(tmp_path, key, files=None):
    d = tmp_path / "remote"
    d.mkdir(exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(key))
    for name in (files if files is not None else ["trace.json", "cal.safetensors",
                                                  "rfn.json", "measure.json"]):
        (d / name).write_text(f"contents of {name}")

    def download(repo_id, filename, **kw):
        f = d / filename
        if not f.exists():
            raise FileNotFoundError(filename)
        return str(f)
    return download


def _patch_download(monkeypatch, fn):
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = fn
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)


KEY = {"model_id": "Qwen/Qwen3.5-0.8B", "model_rev": "", "donor_repo": "o/d-exl3-4.0bpw",
       "cal_rows": 250, "cal_cols": 2048, "exllamav3": "1.5.0", "schema": 1}


def test_the_repo_name_is_predictable_and_not_tied_to_a_bitrate():
    name = _sc_cache_repo("Honkware", "Qwen3.5-0.8B")
    assert name == "Honkware/Qwen3.5-0.8B-exl3-selfcal"
    assert "bpw" not in name


def test_the_key_covers_what_the_artifacts_depend_on():
    k = _sc_cache_key("m", "rev", "o/d", 250, 2048)
    for field in ("model_id", "model_rev", "donor_repo", "cal_rows", "cal_cols", "exllamav3"):
        assert field in k, field
    assert not any("bpw" in str(v) or k_ == "bits" for k_, v in k.items())


def test_a_matching_cache_is_restored(monkeypatch, tmp_path):
    _patch_download(monkeypatch, _store(tmp_path, KEY))
    work = tmp_path / "work"
    assert _sc_cache_restore(_Api(), "o/r", dict(KEY), work) is True
    assert (work / "measure.json").read_text() == "contents of measure.json"


@pytest.mark.parametrize("field,value", [
    ("model_id", "someone/else"),
    ("donor_repo", "o/other-exl3-6.0bpw"),
    ("cal_rows", 100),
    ("cal_cols", 1024),
    ("exllamav3", "1.4.9"),
])
def test_a_cache_under_a_different_key_is_refused(monkeypatch, tmp_path, field, value):
    stored = {**KEY, field: value}
    _patch_download(monkeypatch, _store(tmp_path, stored))
    work = tmp_path / "work"
    assert _sc_cache_restore(_Api(), "o/r", dict(KEY), work) is False
    assert not (work / "measure.json").exists()


def test_no_manifest_is_a_miss_not_a_crash(monkeypatch, tmp_path):
    def download(**kw):
        raise FileNotFoundError("manifest.json")
    _patch_download(monkeypatch, download)
    assert _sc_cache_restore(_Api(), "o/r", dict(KEY), tmp_path / "w") is False


def test_a_partial_cache_reports_incomplete(monkeypatch, tmp_path):
    _patch_download(monkeypatch, _store(tmp_path, KEY, files=["trace.json", "rfn.json"]))
    work = tmp_path / "work"
    assert _sc_cache_restore(_Api(), "o/r", dict(KEY), work) is False
    assert (work / "trace.json").exists()


def test_saving_puts_the_manifest_last(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    for name in ("trace.json", "cal.safetensors", "rfn.json", "measure.json"):
        (work / name).write_text("x")
    api = _Api()
    _sc_cache_save(api, "o/r", dict(KEY), work)
    assert api.uploaded[-1] == "manifest.json"
    assert api.created == [("o/r", "dataset")]


def test_saving_skips_empty_artifacts(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    (work / "trace.json").write_text("x")
    (work / "measure.json").write_text("")
    api = _Api()
    _sc_cache_save(api, "o/r", dict(KEY), work)
    assert "trace.json" in api.uploaded
    assert "measure.json" not in api.uploaded


def test_a_save_failure_is_not_fatal(tmp_path):
    class _Broken(_Api):
        def upload_file(self, **kw):
            raise RuntimeError("hub down")
    work = tmp_path / "w"
    work.mkdir()
    (work / "trace.json").write_text("x")
    _sc_cache_save(_Broken(), "o/r", dict(KEY), work)


def test_the_cache_is_consulted_before_the_donor_is_fetched():
    src = inspect.getsource(runner_cli.run_job)
    restore = src.index("_sc_cache_restore(")
    fetch = src.index("repo_id=cfg.donor_repo")
    assert restore < fetch, "the donor is fetched before the cache is checked"


def test_the_donor_fetch_is_conditional_on_a_cache_miss():
    src = inspect.getsource(runner_cli.run_job)
    i = src.index("if cfg.sc and not sc_cached:")
    j = src.index("repo_id=cfg.donor_repo", i)
    assert "def " not in src[i:j], "the donor fetch drifted out of the miss branch"


def test_a_cached_run_still_has_a_donor_path_for_the_skipped_stages():
    src = inspect.getsource(runner_cli.run_job)
    assert 'donor_dir = workspace / "donor" if cfg.sc else None' in src
