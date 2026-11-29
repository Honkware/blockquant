"""Unit and integration tests for HF-backed checkpointing and resume (F17)."""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

from blockquant.runner.checkpoint import CheckpointManager, normalize_checkpoint_prefix
from blockquant.runner.cli import _all_variants_verified_published, run_job
from blockquant.runner.config import RunnerConfig, RunnerPaths
from blockquant.runner.convert import build_convert_argv, run_convert_variant
from blockquant.runner.selfcal_runner import _heartbeat


class _FakeDatasetHub:
    """In-memory HF dataset repo backing CheckpointManager tests."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.token = "hf-test-token"
        self.created_repos: list[dict[str, Any]] = []
        self.uploads: list[str] = []
        self.deleted_folders: list[str] = []
        self.files: dict[str, bytes] = {}

    def whoami(self) -> dict[str, str]:
        return {"name": "honkware"}

    def create_repo(self, *, repo_id: str, repo_type: str = "model", private: bool = False, exist_ok: bool = True):
        self.created_repos.append({"repo_id": repo_id, "repo_type": repo_type, "private": private})
        return repo_id

    def upload_file(
        self,
        *,
        path_or_fileobj: Any,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
        commit_message: str = "",
    ) -> None:
        if isinstance(path_or_fileobj, (bytes, bytearray)):
            data = bytes(path_or_fileobj)
        else:
            data = Path(path_or_fileobj).read_bytes()
        self.files[path_in_repo] = data
        self.uploads.append(path_in_repo)

    def delete_folder(
        self,
        *,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
        commit_message: str = "",
    ) -> None:
        self.deleted_folders.append(path_in_repo)
        prefix = path_in_repo.rstrip("/") + "/"
        for key in list(self.files):
            if key == path_in_repo or key.startswith(prefix):
                del self.files[key]

    def download(self, path_in_repo: str) -> Path:
        if path_in_repo not in self.files:
            raise FileNotFoundError(path_in_repo)
        dst = self.root / "dl" / path_in_repo
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(self.files[path_in_repo])
        return dst


def _valid_safetensors_bytes() -> bytes:
    hdr = json.dumps({"w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
    return len(hdr).to_bytes(8, "little") + hdr + b"\x00\x01\x02\x03"


def test_checkpoint_manager_private_dataset_incremental_sync_manifest_last_and_restore(tmp_path):
    hub = _FakeDatasetHub(tmp_path)
    ckpt = CheckpointManager(
        hub,
        "honkware/bq-checkpoints",
        "jobs/job-42",
        min_interval_s=0.0,
        download_fn=hub.download,
    )
    work_dir = tmp_path / "work-4.0"
    work_dir.mkdir()
    (work_dir / "job_new.json").write_text(json.dumps({"layer": 4, "bpw": 4.0}), encoding="utf-8")
    (work_dir / "layer_0001.safetensors").write_bytes(_valid_safetensors_bytes())
    (work_dir / "in_flight.tmp").write_bytes(b"ignore-me")

    assert ckpt.sync_work_dir("4.0", work_dir, model_id="Qwen/Qwen2.5-7B", base_revision="rev1", layer=4) is True
    assert hub.created_repos == [
        {"repo_id": "honkware/bq-checkpoints", "repo_type": "dataset", "private": True}
    ]
    # Temporary files excluded and manifest is always uploaded last.
    assert not any(p.endswith("in_flight.tmp") for p in hub.uploads)
    assert hub.uploads[-1] == "jobs/job-42/work-4.0/checkpoint_manifest.json"

    # Second sync with unchanged files skips re-uploading unchanged blobs.
    prev_count = len(hub.uploads)
    assert ckpt.sync_work_dir("4.0", work_dir, model_id="Qwen/Qwen2.5-7B", base_revision="rev1", layer=4) is False
    assert len(hub.uploads) == prev_count

    # Adding a new layer file uploads only the new file + updated manifest.
    (work_dir / "layer_0002.safetensors").write_bytes(_valid_safetensors_bytes())
    assert ckpt.sync_work_dir("4.0", work_dir, model_id="Qwen/Qwen2.5-7B", base_revision="rev1", layer=8) is True
    new_uploads = hub.uploads[prev_count:]
    assert new_uploads == [
        "jobs/job-42/work-4.0/layer_0002.safetensors",
        "jobs/job-42/work-4.0/checkpoint_manifest.json",
    ]

    # Restore onto a fresh machine verifies integrity and seeds files.
    fresh_work = tmp_path / "fresh-work"
    ckpt2 = CheckpointManager(
        hub,
        "honkware/bq-checkpoints",
        "jobs/job-42",
        min_interval_s=0.0,
        download_fn=hub.download,
    )
    assert ckpt2.restore_work_dir("4.0", fresh_work, model_id="Qwen/Qwen2.5-7B", base_revision="rev1") is True
    assert json.loads((fresh_work / "job_new.json").read_text(encoding="utf-8"))["layer"] == 4
    assert (fresh_work / "layer_0002.safetensors").read_bytes() == _valid_safetensors_bytes()


def test_corrupt_checkpoints_wipe_local_dir_and_return_false(tmp_path):
    hub = _FakeDatasetHub(tmp_path)
    ckpt = CheckpointManager(
        hub,
        "honkware/bq-checkpoints",
        "jobs/job-bad",
        min_interval_s=0.0,
        download_fn=hub.download,
    )
    sc_dir = tmp_path / "sc"
    sc_dir.mkdir()
    (sc_dir / "measure.json").write_text(json.dumps({"results": [{"key": "a"}]}), encoding="utf-8")
    (sc_dir / "cal.safetensors").write_bytes(_valid_safetensors_bytes())
    assert ckpt.sync_selfcal(sc_dir, model_id="Qwen/Qwen2.5-7B", stage="sc_measure", force=True) is True

    # Case 1: Corrupted JSON blob (SHA mismatch + bad JSON) wipes target_dir and returns False.
    hub.files["jobs/job-bad/selfcal/measure.json"] = b"{broken-json"
    target1 = tmp_path / "restore-1"
    target1.mkdir()
    (target1 / "stale.txt").write_text("old", encoding="utf-8")
    assert ckpt.restore_selfcal(target1, model_id="Qwen/Qwen2.5-7B") is False
    assert not target1.exists()

    # Case 2: Path traversal entry in manifest is rejected cleanly.
    bad_manifest = {
        "schema": 1,
        "model_id": "Qwen/Qwen2.5-7B",
        "files": {"../escape.json": {"size": 2, "sha256": ""}},
    }
    hub.files["jobs/job-bad/selfcal/checkpoint_manifest.json"] = json.dumps(bad_manifest).encode("utf-8")
    target2 = tmp_path / "restore-2"
    assert ckpt.restore_selfcal(target2, model_id="Qwen/Qwen2.5-7B") is False
    assert not target2.exists()

    # Case 3: Truncated safetensors file rejected even if manifest matches its checksum.
    work_bad = tmp_path / "work-trunc"
    work_bad.mkdir()
    (work_bad / "bad.safetensors").write_bytes(b"short")
    ckpt.sync_work_dir("4.0", work_bad, model_id="Qwen/Qwen2.5-7B", force=True)
    target3 = tmp_path / "restore-3"
    assert ckpt.restore_work_dir("4.0", target3, model_id="Qwen/Qwen2.5-7B") is False
    assert not target3.exists()

    # Case 4: Valid header JSON but tensor data_offsets extend past EOF (matching SHA-256).
    work_trunc_body = tmp_path / "work-trunc-body"
    work_trunc_body.mkdir()
    trunc_hdr = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "t": {"dtype": "F16", "shape": [100, 100], "data_offsets": [0, 20000]},
        }
    ).encode("utf-8")
    trunc_st = len(trunc_hdr).to_bytes(8, "little") + trunc_hdr + b"\x00\x00\x00\x00"
    (work_trunc_body / "layer_0001.safetensors").write_bytes(trunc_st)
    assert ckpt.sync_work_dir("5.0", work_trunc_body, model_id="Qwen/Qwen2.5-7B", force=True) is True
    target4 = tmp_path / "restore-4"
    target4.mkdir()
    (target4 / "stale.bin").write_bytes(b"old")
    assert ckpt.restore_work_dir("5.0", target4, model_id="Qwen/Qwen2.5-7B") is False
    assert not target4.exists()

    # Case 5: Empty or root-slash prefix is rejected and prune refuses empty prefix defensively.
    for bad_prefix in ("", "   ", "/", "///"):
        with pytest.raises(ValueError, match="non-empty"):
            CheckpointManager(hub, "honkware/bq-checkpoints", bad_prefix, download_fn=hub.download)
    guarded = CheckpointManager(hub, "honkware/bq-checkpoints", "jobs/valid", download_fn=hub.download)
    guarded.prefix = ""
    assert guarded.prune() is False
    assert hub.deleted_folders == []

    # Case 6: Corrupt checkpoint_manifest.json itself (truncated, invalid UTF-8, non-object)
    # wipes target_dir, emits checkpoint_corrupt, and returns False.
    for idx, raw_manifest in enumerate(
        (b"{broken json truncated", b"\xff\xfe\x00\x01", b"[1, 2, 3]"),
        start=1,
    ):
        ev_file = tmp_path / f"events-manifest-{idx}.jsonl"
        ckpt_corrupt = CheckpointManager(
            hub,
            "honkware/bq-checkpoints",
            f"jobs/corrupt-manifest-{idx}",
            events_path=ev_file,
            min_interval_s=0.0,
            download_fn=hub.download,
        )
        hub.files[f"jobs/corrupt-manifest-{idx}/selfcal/checkpoint_manifest.json"] = raw_manifest
        out_dir = tmp_path / f"restore-manifest-{idx}"
        out_dir.mkdir()
        (out_dir / "stale.bin").write_bytes(b"stale")
        assert ckpt_corrupt.restore_selfcal(out_dir, model_id="Qwen/Qwen2.5-7B") is False
        assert not out_dir.exists()
        events = [json.loads(line) for line in ev_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert any(ev.get("kind") == "checkpoint_corrupt" for ev in events)



def test_convert_resume_flag_periodic_checkpoint_and_corrupt_prepare_fallback(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 16}), encoding="utf-8")
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "corrupt.state").write_text("bad", encoding="utf-8")

    argv_no_r = build_convert_argv(
        model_dir=model_dir,
        out_dir=out_dir,
        work_dir=work_dir,
        bpw=4.0,
        codebook="mul1",
        resume=False,
    )
    assert "-r" not in argv_no_r

    argv_r = build_convert_argv(
        model_dir=model_dir,
        out_dir=out_dir,
        work_dir=work_dir,
        bpw=4.0,
        codebook="mul1",
        resume=True,
    )
    assert "-r" in argv_r

    parser = argparse.ArgumentParser()
    parser.add_argument("-i")
    parser.add_argument("-o")
    parser.add_argument("-w")
    parser.add_argument("-b")
    parser.add_argument("--codebook")
    parser.add_argument("--parallel_mode", action="store_true")
    parser.add_argument("-r", action="store_true")

    prepare_calls: list[bool] = []

    def _prepare(args):
        prepare_calls.append(bool(args.r))
        if args.r:
            return None, None, False, "corrupt job_new.json"
        return args, {"ok": True}, True, None

    ckpt_layers: list[int] = []

    def _exl_main(in_args, job_state):
        for layer in (2, 4, 8):
            print(f"Quantized model.layers.{layer}.self_attn.q_proj", flush=True)
            time.sleep(0.03)

    run_convert_variant(
        variant="4.0",
        model_dir=model_dir,
        argv=argv_r,
        parser=parser,
        prepare=_prepare,
        exl_main=_exl_main,
        work_dir=work_dir,
        resume=True,
        on_checkpoint=ckpt_layers.append,
        checkpoint_layer_interval=2,
        checkpoint_interval_s=0.01,
        progress_poll_s=0.01,
    )

    # First prepare failed with -r, wiped bad work_dir, and retried fresh without -r.
    assert prepare_calls == [True, False]
    assert not (work_dir / "corrupt.state").exists()
    assert len(ckpt_layers) >= 1


def test_selfcal_heartbeat_invokes_checkpoint_callback():
    import subprocess

    seen: list[str] = []
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", "print('-- [pass 1/4] measured'); print('-- [pass 2/4] measured')"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    _heartbeat(proc, "sc_measure", every=30.0, on_heartbeat=seen.append)
    proc.wait()
    assert seen == ["sc_measure", "sc_measure"]


def test_prune_runs_only_after_verified_publish_and_retains_on_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = _FakeDatasetHub(tmp_path)
    ckpt = CheckpointManager(
        hub,
        "honkware/bq-checkpoints",
        "jobs/job-prune",
        min_interval_s=0.0,
        download_fn=hub.download,
    )
    assert _all_variants_verified_published(["4.0"], [{"variant": "4.0", "hf_repo_id": "u/r", "hf_pinned": "abc"}]) is True
    assert _all_variants_verified_published(["4.0"], [{"variant": "4.0", "hf_repo_id": "u/r"}]) is False
    assert _all_variants_verified_published(["4.0", "6.0"], [{"variant": "4.0", "hf_repo_id": "u/r", "hf_pinned": "abc"}]) is False

    # End-to-end run_job test: multi-variant resume skips published variant and prunes only after verified publish.
    work_root = tmp_path / "work"
    paths = RunnerPaths(
        work_root=work_root,
        config_path=tmp_path / "cfg.json",
        result_path=tmp_path / "res.json",
        events_path=tmp_path / "events.jsonl",
        provider="colab",
        checkpoint_repo="honkware/bq-checkpoints",
        checkpoint_prefix="jobs/job-multi",
    )
    # Seed state.json showing variant "4.0" already published from attempt 1.
    pre_ckpt = CheckpointManager(
        hub,
        "honkware/bq-checkpoints",
        "jobs/job-multi",
        min_interval_s=0.0,
        download_fn=hub.download,
    )
    pre_ckpt.record_published_variant(
        {"variant": "4.0", "hf_repo_id": "honkware/m-4.0bpw", "hf_pinned": "sha-4"},
        model_id="Qwen/Qwen2.5-7B",
        base_revision="rev-base",
    )

    # Stub torch, huggingface_hub, and exllamav3 modules cleanly for in-process run_job verification.
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(device_count=lambda: 0, is_available=lambda: False)
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = lambda token=None: hub
    fake_hf.snapshot_download = lambda **kw: str(paths.model_dir)
    fake_hf.hf_hub_download = lambda *, repo_id, filename, repo_type=None, token=None: str(hub.download(filename))

    converted_variants: list[str] = []
    publish_should_fail = [False]
    pin_should_fail = [False]

    def _fake_convert_variant(**kw):
        converted_variants.append(kw["variant"])
        out_dir = Path(kw["argv"][kw["argv"].index("-o") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text("{}", encoding="utf-8")
        return 1.2

    def _fake_publish(variant, out_dir, work_dir, rec, **kw):
        if publish_should_fail[0]:
            raise RuntimeError("HF upload 500")
        rec["hf_repo_id"] = f"honkware/m-{variant}bpw"
        kw["repo_ids"].append(rec["hf_repo_id"])

    def _fake_pin_heads(api, outputs):
        if pin_should_fail[0]:
            return
        for o in outputs:
            o["hf_pinned"] = "sha-verified"

    fake_convert_mod = types.ModuleType("exllamav3.conversion.convert_model")
    fake_convert_mod.main = lambda *a, **k: None
    fake_convert_mod.parser = argparse.ArgumentParser()
    fake_convert_mod.prepare = lambda a: (a, {}, True, None)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "exllamav3", types.ModuleType("exllamav3"))
    monkeypatch.setitem(sys.modules, "exllamav3.conversion", types.ModuleType("exllamav3.conversion"))
    monkeypatch.setitem(sys.modules, "exllamav3.conversion.convert_model", fake_convert_mod)

    from blockquant.runner import cli as runner_cli

    def _fake_download_base(cfg, model_dir, events_path=None):
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        return model_dir, "rev-base"

    monkeypatch.setattr(runner_cli, "download_base_model", _fake_download_base)
    monkeypatch.setattr(runner_cli, "sanitize_model_dir", lambda d: None)
    monkeypatch.setattr(runner_cli, "run_convert_variant", _fake_convert_variant)
    monkeypatch.setattr(runner_cli, "publish_variant", _fake_publish)
    monkeypatch.setattr(runner_cli, "_finalize_cards", lambda *a, **k: None)
    monkeypatch.setattr(runner_cli.cards, "ensure_collection", lambda **k: None)
    monkeypatch.setattr(runner_cli, "_pin_heads", _fake_pin_heads)

    cfg = RunnerConfig(
        model_id="Qwen/Qwen2.5-7B",
        variants=["4.0", "6.0"],
        hf_token="hf-test-token",
        hf_org="honkware",
        kl_eval=False,
        job_id="job-multi",
    )

    # First run: publish fails -> checkpoints strictly retained (NOT pruned).
    publish_should_fail[0] = True
    rc_fail = run_job(cfg, paths)
    assert rc_fail == 1
    assert converted_variants == ["6.0"]  # 4.0 skipped via state.json!
    assert hub.deleted_folders == []
    assert "jobs/job-multi/state.json" in hub.files

    # Second run: publish succeeds, but pin verification fails -> checkpoints still retained!
    publish_should_fail[0] = False
    pin_should_fail[0] = True
    # Remove local output so variant 6.0 converts & publishes cleanly.
    for p in work_root.glob("output-*"):
        import shutil
        shutil.rmtree(p, ignore_errors=True)
    rc_unpinned = run_job(cfg, paths)
    assert rc_unpinned == 0
    assert hub.deleted_folders == []

    # Third run: verified publish + pin succeeds -> auto-prunes jobs/job-multi.
    pin_should_fail[0] = False
    rc_ok = run_job(cfg, paths)
    assert rc_ok == 0
    assert hub.deleted_folders == ["jobs/job-multi"]
    assert not any(k.startswith("jobs/job-multi/") for k in hub.files)


def test_checkpoint_prefix_normalization_prune_guard_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    # Empty, whitespace/slash-wrapped, and traversal prefixes normalize to empty string.
    for bad in (
        None,
        "",
        "   ",
        "/",
        "///",
        "   /  ",
        "/   /",
        "/ /",
        " / / ",
        "\u00a0/\u00a0",
        "../escape",
        "jobs/../other",
        ".",
        "./jobs",
        "jobs/.",
        "jobs\\sub",
        "jobs/\x00bad",
        "jobs//bad",
        "jobs/ /bad",
    ):
        assert normalize_checkpoint_prefix(bad) == ""

    assert normalize_checkpoint_prefix("  /jobs/job-42/  ") == "jobs/job-42"
    assert normalize_checkpoint_prefix("/  /jobs/job-42/  /") == "jobs/job-42"

    hub = _FakeDatasetHub(tmp_path)
    for bad_prefix in ("", "   ", "/", "///", "   /  ", "/   /", "/ /", " / / ", "../escape", "jobs\\sub"):
        with pytest.raises(ValueError, match="non-empty"):
            CheckpointManager(hub, "honkware/bq-checkpoints", bad_prefix, download_fn=hub.download)

    # Mutating mgr.prefix to empty/root/whitespace/traversal must never call delete_folder or delete_file.
    guarded = CheckpointManager(hub, "honkware/bq-checkpoints", "jobs/safe", download_fn=hub.download)
    for mutated in ("", "/", "   ", " / / ", "/   /", "../escape"):
        guarded.prefix = mutated
        assert guarded.prune() is False
    assert hub.deleted_folders == []

    class _FileOnlyHub:
        token = "hf-test"

        def __init__(self) -> None:
            self.listed = 0
            self.deleted: list[str] = []

        def list_repo_files(self, *, repo_id: str, repo_type: str = "dataset") -> list[str]:
            self.listed += 1
            return ["jobs/safe/state.json"]

        def delete_file(self, *, path_in_repo: str, repo_id: str, repo_type: str = "dataset", commit_message: str = ""):
            self.deleted.append(path_in_repo)

    file_hub = _FileOnlyHub()
    file_mgr = CheckpointManager(file_hub, "honkware/bq-checkpoints", "jobs/safe")
    for mutated in ("", "/", "   ", " / / "):
        file_mgr.prefix = mutated
        assert file_mgr.prune() is False
    assert file_hub.listed == 0
    assert file_hub.deleted == []

    # RunnerPaths.from_env and RunnerConfig.from_dict strip slash-wrapped whitespace to empty string.
    assert RunnerPaths.from_env({"BQ_CHECKPOINT_PREFIX": "/"}).checkpoint_prefix == ""
    assert RunnerPaths.from_env({"BQ_CHECKPOINT_PREFIX": "/   /"}).checkpoint_prefix == ""
    assert RunnerPaths.from_env({"BQ_CHECKPOINT_PREFIX": " /jobs/env-1/ "}).checkpoint_prefix == "jobs/env-1"
    cfg_slash = RunnerConfig.from_dict({"model_id": "org/m", "variants": ["4.0"], "checkpoint_prefix": "/   /"})
    assert cfg_slash.checkpoint_prefix == ""

    # JobExecutor falls back to jobs/{job_id} when BQ_CHECKPOINT_PREFIX is "/" or "/   /".
    from api.events import EventBus
    from api.executor import JobExecutor
    from blockquant.db import Database
    from blockquant.orchestrator import RunOutcome
    from blockquant.providers.base import BackendCapabilities, ComputeBackend, ExecResult, InstanceHandle, LogChunk, QuotaStatus

    class _StubBackend(ComputeBackend):
        name = "colab"

        def capabilities(self) -> BackendCapabilities:
            return BackendCapabilities(
                name="colab",
                max_gpu_count=1,
                supports_ssh=False,
                supports_spot_resume=True,
                supports_disk_sizing=False,
                gpu_tiers=("L4",),
                billing_unit="cu",
            )

        def quota_status(self) -> QuotaStatus:
            return QuotaStatus(provider="colab", available=True, unit="cu", balance=10.0)

        def provision(self, spec):
            return InstanceHandle(backend="colab", instance_id="ep-1", gpu_type="L4", vram_gb=24)

        def wait_ready(self, handle, timeout_s=600):
            return handle

        def is_alive(self, handle):
            return True

        def heartbeat(self, handle):
            return None

        def exec(self, handle, cmd, timeout_s=300, env=None):
            return ExecResult(stdout="", stderr="", code=0)

        def spawn_detached(self, handle, cmd, log_path, pid_path, env=None):
            return 1

        def upload_bytes(self, handle, data, remote_path, mode=None):
            return None

        def download_bytes(self, handle, remote_path):
            return b"{}"

        def tail_log(self, handle, log_path, offset_bytes=0):
            return LogChunk(text="", next_offset=offset_bytes)

        def terminate(self, handle):
            return True

    for env_val in ("/", "/   /"):
        monkeypatch.setenv("BQ_CHECKPOINT_PREFIX", env_val)
        seen_specs: list[Any] = []

        def _capture_runner(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
            class _R:
                def run(self, b, spec):
                    seen_specs.append(spec)
                    h = b.provision(spec.compute)
                    if on_handle:
                        on_handle(h)
                    return RunOutcome(status="complete", handle=h, result={"status": "complete", "outputs": []})

            return _R()

        db = Database(":memory:")
        try:
            executor = JobExecutor(
                db=db,
                event_bus=EventBus(),
                backends={"colab": _StubBackend()},
                runner_factory=_capture_runner,
                checkpoint_repo="honkware/private-ckpts",
            )
            job_id = f"job-{len(env_val)}"
            db.create_job(
                {
                    "id": job_id,
                    "kind": "quant",
                    "status": "queued",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "provider_requested": "colab",
                    "provider_selected": "colab",
                    "config": {
                        "model_id": "Qwen/Qwen2.5-7B-Instruct",
                        "variants": ["4.0"],
                        "checkpoint_prefix": "/   /",
                    },
                    "quote": {"provider_selected": "colab", "vram_gb": 24, "min_vram_gb": 24},
                }
            )
            executor.start_job(job_id)
            executor.wait_for_idle(timeout_s=5.0)
            assert len(seen_specs) == 1
            assert seen_specs[0].extra_env["BQ_CHECKPOINT_PREFIX"] == f"jobs/{job_id}"
            assert seen_specs[0].runner_config["checkpoint_prefix"] == f"jobs/{job_id}"
        finally:
            db.close()

    # runner/cli.py falls back to jobs/{cfg.job_id} even if paths.checkpoint_prefix is "/   /".
    cli_hub = _FakeDatasetHub(tmp_path / "cli_hub")
    work_root = tmp_path / "cli_work"
    paths = RunnerPaths(
        work_root=work_root,
        config_path=tmp_path / "cli_cfg.json",
        result_path=tmp_path / "cli_res.json",
        events_path=tmp_path / "cli_events.jsonl",
        provider="colab",
        checkpoint_repo="honkware/bq-checkpoints",
        checkpoint_prefix="/   /",
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(device_count=lambda: 0, is_available=lambda: False)
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = lambda token=None: cli_hub
    fake_hf.snapshot_download = lambda **kw: str(paths.model_dir)
    fake_hf.hf_hub_download = lambda *, repo_id, filename, repo_type=None, token=None: str(cli_hub.download(filename))
    fake_convert_mod = types.ModuleType("exllamav3.conversion.convert_model")
    fake_convert_mod.main = lambda *a, **k: None
    fake_convert_mod.parser = argparse.ArgumentParser()
    fake_convert_mod.prepare = lambda a: (a, {}, True, None)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "exllamav3", types.ModuleType("exllamav3"))
    monkeypatch.setitem(sys.modules, "exllamav3.conversion", types.ModuleType("exllamav3.conversion"))
    monkeypatch.setitem(sys.modules, "exllamav3.conversion.convert_model", fake_convert_mod)

    from blockquant.runner import cli as runner_cli

    def _fake_download_base(cfg, model_dir, events_path=None):
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        return model_dir, "rev-base"

    def _fake_convert_variant(**kw):
        out_dir = Path(kw["argv"][kw["argv"].index("-o") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text("{}", encoding="utf-8")
        return 0.5

    def _fake_publish(variant, out_dir, work_dir, rec, **kw):
        rec["hf_repo_id"] = f"honkware/m-{variant}bpw"
        kw["repo_ids"].append(rec["hf_repo_id"])

    def _fake_pin_heads(api, outputs):
        for o in outputs:
            o["hf_pinned"] = "sha-ok"

    monkeypatch.setattr(runner_cli, "download_base_model", _fake_download_base)
    monkeypatch.setattr(runner_cli, "sanitize_model_dir", lambda d: None)
    monkeypatch.setattr(runner_cli, "run_convert_variant", _fake_convert_variant)
    monkeypatch.setattr(runner_cli, "publish_variant", _fake_publish)
    monkeypatch.setattr(runner_cli, "_finalize_cards", lambda *a, **k: None)
    monkeypatch.setattr(runner_cli.cards, "ensure_collection", lambda **k: None)
    monkeypatch.setattr(runner_cli, "_pin_heads", _fake_pin_heads)

    cfg = RunnerConfig(
        model_id="Qwen/Qwen2.5-7B",
        variants=["4.0"],
        hf_token="hf-test-token",
        hf_org="honkware",
        kl_eval=False,
        job_id="fallback-job-9",
        checkpoint_prefix="/",
    )
    assert run_job(cfg, paths) == 0
    assert cli_hub.deleted_folders == ["jobs/fallback-job-9"]


def test_checkpoint_sync_facade_push_pull_measure_and_prune(tmp_path):
    from blockquant.runner.checkpoint import CheckpointSync

    hub = _FakeDatasetHub(tmp_path)
    sync = CheckpointSync(
        repo_id="honkware/bq-checkpoints",
        prefix="jobs/sync-1",
        token="hf-sync-tok",
        api=hub,
        download_fn=hub.download,
    )

    src = tmp_path / "src_sync"
    src.mkdir()
    (src / "layer_000.bin").write_bytes(b"LAYER0_STATE")
    (src / "measure.json").write_text(
        json.dumps({"model.layers.0.self_attn.q_proj": {"err": 0.015}}),
        encoding="utf-8",
    )
    assert sync.push(src, stage="sc_measure") is True

    dst = tmp_path / "dst_sync"
    assert sync.pull(dst) is True
    assert (dst / "layer_000.bin").read_bytes() == b"LAYER0_STATE"
    assert json.loads((dst / "measure.json").read_text(encoding="utf-8"))["model.layers.0.self_attn.q_proj"]["err"] == 0.015

    # Missing/corrupt manifest fails closed with False.
    empty_sync = CheckpointSync(
        repo_id="honkware/bq-checkpoints",
        prefix="jobs/missing-prefix",
        token="hf-sync-tok",
        api=hub,
        download_fn=hub.download,
    )
    assert empty_sync.pull(tmp_path / "dst_missing") is False

    assert sync.prune() is True
    assert hub.deleted_folders == ["jobs/sync-1"]

