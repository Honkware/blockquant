"""Unit tests for the portable blockquant.runner package and local CLI."""
from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant import __main__ as local_cli  # noqa: E402
from blockquant import cards  # noqa: E402
from blockquant.remote import quant as remote_quant_shim  # noqa: E402
from blockquant.runner import cli as runner_cli  # noqa: E402
from blockquant.runner import config as runner_config  # noqa: E402
from blockquant.runner import hub as runner_hub  # noqa: E402
from blockquant.runner import load_job_config as pkg_load_job_config  # noqa: E402
from blockquant.runner.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    DEFAULT_PROVIDER,
    DEFAULT_RESULT_PATH,
    DEFAULT_WORK_ROOT,
    RunnerConfig,
    RunnerPaths,
    _finish,
    emit_event,
    load_job_config,
)


def test_runner_paths_from_env_defaults_and_overrides(tmp_path):
    defaults = RunnerPaths.from_env({})
    assert defaults.work_root == Path(DEFAULT_WORK_ROOT)
    assert defaults.config_path == Path(DEFAULT_CONFIG_PATH)
    assert defaults.result_path == Path(DEFAULT_RESULT_PATH)
    assert defaults.events_path is None
    assert defaults.provider == DEFAULT_PROVIDER

    custom = RunnerPaths.from_env(
        {
            "BQ_WORK_ROOT": str(tmp_path / "work"),
            "BQ_CONFIG_PATH": str(tmp_path / "cfg.json"),
            "BQ_RESULT_PATH": str(tmp_path / "res.json"),
            "BQ_EVENTS_PATH": str(tmp_path / "events.jsonl"),
            "BQ_PROVIDER": "  COLAB ",
        }
    )
    assert custom.work_root == tmp_path / "work"
    assert custom.config_path == tmp_path / "cfg.json"
    assert custom.result_path == tmp_path / "res.json"
    assert custom.events_path == tmp_path / "events.jsonl"
    assert custom.provider == "colab"
    assert custom.model_dir == tmp_path / "work" / "blockquant" / "model"


def test_runner_config_load_and_unlink(tmp_path):
    cfg_path = tmp_path / "bq-config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0", "5.0"],
                "sc": True,
                "sc_lite": True,
                "subfolder": "/BF16/",
                "codebook": "MUL1",
                "gpu_count": 2,
            }
        ),
        encoding="utf-8",
    )

    keep = RunnerConfig.load_and_unlink(cfg_path, unlink=False)
    assert cfg_path.exists()
    assert keep.hq == 2
    assert keep.subfolder == "BF16"
    assert keep.codebook == "mul1"
    assert keep.gpu_count == 2

    loaded = RunnerConfig.load_and_unlink(cfg_path, unlink=True)
    assert not cfg_path.exists()
    assert loaded.model_id == "Qwen/Qwen2.5-7B-Instruct"
    assert loaded.variants == ["4.0", "5.0"]


def test_load_job_config_helper_unlinks_and_honors_env(tmp_path, monkeypatch):
    assert pkg_load_job_config is load_job_config

    explicit_path = tmp_path / "explicit-config.json"
    explicit_path.write_text(
        json.dumps({"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"]}),
        encoding="utf-8",
    )
    kept = load_job_config(explicit_path, unlink=False)
    assert explicit_path.exists()
    assert kept.model_id == "Qwen/Qwen2.5-7B-Instruct"

    loaded = load_job_config(explicit_path)
    assert not explicit_path.exists()
    assert loaded.model_id == "Qwen/Qwen2.5-7B-Instruct"
    assert loaded.variants == ["4.0"]

    env_path = tmp_path / "env-config.json"
    env_path.write_text(
        json.dumps({"model_id": "google/gemma-3-12b-it", "variants": ["5.0"]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("BQ_CONFIG_PATH", str(env_path))
    env_loaded = load_job_config()
    assert not env_path.exists()
    assert env_loaded.model_id == "google/gemma-3-12b-it"
    assert env_loaded.variants == ["5.0"]


def test_emit_event_writes_thread_safe_jsonl_and_noops_without_path(tmp_path, monkeypatch):
    monkeypatch.delenv("BQ_EVENTS_PATH", raising=False)
    ev = emit_event("progress", "quantize", variant="4.0", pct=50, layer=16, layers=32, eta_s=12.5, msg="halfway")
    assert set(ev) >= {"ts", "kind", "stage", "variant", "pct", "layer", "layers", "eta_s", "msg"}

    events_file = tmp_path / "sub" / "events.jsonl"
    threads = [
        threading.Thread(
            target=emit_event,
            args=("progress", "quantize"),
            kwargs={"variant": "4.0", "pct": i, "layer": i, "layers": 10, "events_path": events_file},
        )
        for i in range(10)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = events_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    parsed = [json.loads(line) for line in lines]
    assert sorted(p["pct"] for p in parsed) == list(range(10))
    for p in parsed:
        assert set(p) >= {"ts", "kind", "stage", "variant", "pct", "layer", "layers", "eta_s", "msg"}


@pytest.mark.parametrize("provider,should_arm", [("runpod", True), ("colab", False), ("local", False)])
def test_finish_gates_self_terminate_backstop_strictly_on_runpod(
    monkeypatch, tmp_path, capsys, provider, should_arm
):
    armed = []
    monkeypatch.setattr(
        runner_config,
        "_arm_self_terminate_backstop",
        lambda pid, key, grace: armed.append((pid, key, grace)),
    )
    paths = RunnerPaths(
        work_root=tmp_path,
        config_path=tmp_path / "cfg.json",
        result_path=tmp_path / "res.json",
        events_path=tmp_path / "events.jsonl",
        provider=provider,
    )
    cfg = RunnerConfig.from_dict(
        {
            "model_id": "Qwen/Qwen2.5-7B-Instruct",
            "variants": ["4.0"],
            "pod_id": "pod-123",
            "runpod_api_key": "rpa_test",
            "self_terminate_grace_seconds": 120,
        }
    )
    rc = _finish(cfg, [{"variant": "4.0"}], None, 0.0, paths=paths)
    assert rc == 0
    assert json.loads(paths.result_path.read_text(encoding="utf-8"))["status"] == "complete"
    out = capsys.readouterr().out
    if should_arm:
        assert armed == [("pod-123", "rpa_test", 120.0)]
        assert "[self-terminate] backstop armed" in out
    else:
        assert armed == []
        assert f"[self-terminate] skipped (provider={provider})" in out


def test_finalize_cards_uses_single_atomic_create_commit(monkeypatch, tmp_path):
    commits = []
    uploads = []

    class FakeOp:
        def __init__(self, path_in_repo, path_or_fileobj):
            self.path_in_repo = path_in_repo
            self.path_or_fileobj = path_or_fileobj

    class FakeApi:
        def __init__(self, token=None):
            pass

        def upload_file(self, **kw):
            uploads.append(kw)

        def create_commit(self, repo_id, repo_type, operations, commit_message):
            commits.append((repo_id, [op.path_in_repo for op in operations]))

    hub_mod = types.ModuleType("huggingface_hub")
    hub_mod.CommitOperationAdd = FakeOp
    hub_mod.HfApi = FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_mod)
    monkeypatch.setattr(cards, "fetch_license", lambda *a, **k: "apache-2.0")
    monkeypatch.setattr(cards, "collection_url_for", lambda **k: None)
    monkeypatch.setattr(cards, "render_exl3_card", lambda **k: "# Card")

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    outputs = [
        {"variant": "4.0", "hf_repo_id": "Honkware/M-exl3-4.0bpw", "kl_div": 0.02, "kl_method": "qbench · wiki2 · 40×2048"},
    ]

    monkeypatch.setattr(cards, "build_kl_svg", lambda rows, rid: "<svg/>")
    runner_hub._finalize_cards(
        outputs, "base/M", "M", "Honkware", "tok", 6, 250, "mul1", model_dir
    )
    assert uploads == []
    assert commits == [("Honkware/M-exl3-4.0bpw", ["README.md", "kl.svg"])]

    commits.clear()
    monkeypatch.setattr(cards, "build_kl_svg", lambda rows, rid: None)
    runner_hub._finalize_cards(
        outputs, "base/M", "M", "Honkware", "tok", 6, 250, "mul1", model_dir
    )
    assert uploads == []
    assert commits == [("Honkware/M-exl3-4.0bpw", ["README.md"])]


def test_zero_hf_login_and_no_hardcoded_quant_root_outside_config():
    runner_dir = ROOT / "src/blockquant/runner"
    for py_file in sorted(runner_dir.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        assert "hf_login" not in text, py_file.name
        assert "huggingface_hub.login" not in text, py_file.name
        if py_file.name != "config.py":
            assert '"/quant"' not in text, f"hardcoded /quant in {py_file.name}"


def test_remote_quant_shim_delegates_to_runner_cli_main():
    assert remote_quant_shim.main is runner_cli.main


def test_local_cli_dry_run_and_run_job_wiring(monkeypatch, tmp_path, capsys):
    rc = local_cli.main(
        [
            "--model",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "--variants",
            "4.0,5.0",
            "--workspace",
            str(tmp_path / "ws"),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN: mistralai/Mistral-7B-Instruct-v0.3" in out
    assert "provider=local" in out

    seen = {}

    def fake_run_job(cfg, paths):
        seen["cfg"] = cfg
        seen["paths"] = paths
        return 0

    monkeypatch.setattr(local_cli, "run_job", fake_run_job)
    rc2 = local_cli.main(
        [
            "--model",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "--variants",
            "4.0",
            "--workspace",
            str(tmp_path / "ws2"),
            "--events-path",
            str(tmp_path / "ev.jsonl"),
        ]
    )
    assert rc2 == 0
    assert seen["cfg"].model_id == "mistralai/Mistral-7B-Instruct-v0.3"
    assert seen["paths"].provider == "local"
    assert seen["paths"].work_root == tmp_path / "ws2"
    assert seen["paths"].events_path == tmp_path / "ev.jsonl"


def test_runner_config_resolves_auto_codebook_and_hf_token_env_fallback(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_env_secret")

    auto_cfg = RunnerConfig.from_dict(
        {"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "codebook": "auto"}
    )
    assert auto_cfg.codebook == "mul1"
    assert auto_cfg.hf_token == "hf_env_secret"

    blank_cb_cfg = RunnerConfig.from_dict(
        {"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "codebook": "", "hf_token": None}
    )
    assert blank_cb_cfg.codebook == "mul1"
    assert blank_cb_cfg.hf_token == "hf_env_secret"

    # Explicit empty string disables token instead of inheriting env (used by offline tests).
    explicit_empty = RunnerConfig.from_dict(
        {"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "codebook": "mcg", "hf_token": ""}
    )
    assert explicit_empty.codebook == "mcg"
    assert explicit_empty.hf_token == ""

