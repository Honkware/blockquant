"""Tests for on-demand safetensors shard streaming and compile-time disk compaction."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from blockquant.runner import shard_stream
from blockquant.runner.sanitize import _model_has_tensor


def _build_safetensors_bytes(
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> bytes:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    offset = 0
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payload.extend(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload)


def test_parse_safetensors_header_bytes_validation_and_name_fixes():
    raw = _build_safetensors_bytes(
        {
            "model.layers.0.self_attn.weight": ("BF16", [2, 2], b"\x00" * 8),
            "model.embed_tokens.weight": ("I32", [1, 2], b"\x01" * 8),
        },
        metadata={"format": "pt"},
    )
    parsed = shard_stream.parse_safetensors_header_bytes(
        raw[: 8 + int.from_bytes(raw[:8], "little")],
        len(raw),
        filename="shard-00001.safetensors",
        tensor_name_fixes={".weight": ".qweight"},
    )
    assert "model.layers.0.self_attn.qweight" in parsed
    assert "model.embed_tokens.qweight" in parsed
    assert parsed["_header_offset"] == 8 + int.from_bytes(raw[:8], "little")

    with pytest.raises(ValueError, match="header size"):
        shard_stream.parse_safetensors_header_bytes(b"\x00" * 8 + b"{}", 10)

    with pytest.raises(ValueError, match="Truncated"):
        shard_stream.parse_safetensors_header_bytes(raw[:16], len(raw))

    with pytest.raises(ValueError, match="Truncated"):
        shard_stream.parse_safetensors_header_bytes(raw, len(raw) - 20)

    bad_dtype = _build_safetensors_bytes({"bad.weight": ("BF16", [4, 4], b"\x00" * 4)})
    with pytest.raises(ValueError, match="Size mismatch"):
        shard_stream.parse_safetensors_header_bytes(bad_dtype, len(bad_dtype))


def test_fetch_remote_safetensors_header_one_and_two_requests():
    small = _build_safetensors_bytes({"w": ("F16", [2, 2], b"\x00" * 8)})
    calls_small: list[tuple[int, int]] = []

    def _range_small(url: str, start: int, end: int) -> bytes:
        calls_small.append((start, end))
        return small[start : end + 1]

    hdr_small = shard_stream.fetch_remote_safetensors_header(
        "https://hf.co/test.safetensors",
        file_size=len(small),
        initial_chunk=4096,
        fetch_range_fn=_range_small,
    )
    assert len(calls_small) == 1
    assert "w" in hdr_small

    big_tensors = {f"model.layers.{i}.proj.weight": ("BF16", [2, 2], b"\x00" * 8) for i in range(40)}
    big = _build_safetensors_bytes(big_tensors)
    calls_big: list[tuple[int, int]] = []

    def _range_big(url: str, start: int, end: int) -> bytes:
        calls_big.append((start, end))
        return big[start : end + 1]

    hdr_big = shard_stream.fetch_remote_safetensors_header(
        "https://hf.co/big.safetensors",
        file_size=len(big),
        initial_chunk=64,
        fetch_range_fn=_range_big,
    )
    assert len(calls_big) == 2
    assert "model.layers.39.proj.weight" in hdr_big


def test_prepare_manifest_and_sanitize_model_has_tensor(tmp_path):
    s1 = _build_safetensors_bytes({"model.layers.0.weight": ("BF16", [2, 2], b"\x00" * 8)})
    s2 = _build_safetensors_bytes({"mtp.layers.0.weight": ("BF16", [2, 2], b"\x00" * 8)})
    blobs = {
        "model-00001-of-00002.safetensors": s1,
        "model-00002-of-00002.safetensors": s2,
    }
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    manifest_path = tmp_path / shard_stream.MANIFEST_FILENAME
    cache_dir = tmp_path / "shard_cache"

    shard_stream.prepare_streaming_manifest(
        model_id="org/m1",
        revision="rev1",
        subfolder="",
        hf_token="tok",
        model_dir=model_dir,
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        shard_files=[(k, len(v)) for k, v in blobs.items()],
        fetch_header_fn=lambda rp, url, sz: shard_stream.parse_safetensors_header_bytes(
            blobs[rp], sz, filename=rp
        ),
    )

    assert manifest_path.is_file()
    assert not list(model_dir.glob("*.safetensors"))
    assert _model_has_tensor(model_dir, lambda k: "mtp" in k) is True
    assert _model_has_tensor(model_dir, lambda k: "vision_tower" in k) is False


def test_streaming_cache_scan_resistant_mru_eviction_and_pinning(tmp_path):
    blobs = {
        f"model-0000{i + 1}-of-00004.safetensors": _build_safetensors_bytes(
            {f"layer.{i}.weight": ("F16", [4, 4], bytes([i]) * 32)}
        )
        for i in range(4)
    }
    shard_size = len(next(iter(blobs.values())))
    manifest_path = tmp_path / "manifest.json"
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    cache_dir = tmp_path / "shard_cache"

    shard_stream.prepare_streaming_manifest(
        model_id="org/m4",
        revision="main",
        subfolder="",
        hf_token="",
        model_dir=model_dir,
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        shard_files=[(k, len(v)) for k, v in blobs.items()],
        fetch_header_fn=lambda rp, url, sz: shard_stream.parse_safetensors_header_bytes(blobs[rp], sz, rp),
    )

    # Disk free capacity fits strictly 2 shards beyond reserve=0 so loading shard 3 evicts one behind cursor.
    max_cache_bytes = shard_size * 2

    def _free_fn(d: Path) -> int:
        used = sum(p.stat().st_size for p in Path(d).rglob("*.safetensors") if p.is_file())
        return max(0, max_cache_bytes - used)

    def _download_fn(*, filename, target_path, **kwargs) -> None:
        Path(target_path).write_bytes(blobs[filename])

    cache = shard_stream.StreamingShardCache.from_manifest(
        manifest_path,
        reserve_gb=0.0,
        download_fn=_download_fn,
        disk_free_fn=_free_fn,
        enable_prefetch=False,
    )
    try:
        p0, p1, p2, p3 = cache.shard_order
        # Pin shard 0 and load shard 1 -> neither evicted while shard 0 is pinned.
        cache.ensure_ready(p0)
        cache.ensure_ready(p1)
        assert Path(p0).is_file() and Path(p1).is_file()

        # Unpin shard 1, keep shard 0 pinned, request shard 2 -> must evict unpinned shard 1, NOT pinned shard 0.
        cache.unpin(p1)
        cache.ensure_ready(p2)
        assert Path(p0).is_file()
        assert not Path(p1).is_file()
        assert Path(p2).is_file()

        # Unpin shard 0 & shard 2, request shard 3 -> scan-resistant MRU evicts shard 2 before prefix shard 0!
        cache.unpin(p0)
        cache.unpin(p2)
        cache.ensure_ready(p3)
        assert Path(p0).is_file()
        assert not Path(p2).is_file()
        assert Path(p3).is_file()

        # Unpin shard 3 and evict all.
        cache.unpin(p3)
        reclaimed = cache.evict_all_unpinned()
        assert reclaimed == shard_size * 2
        assert not Path(p0).is_file()
        assert not Path(p3).is_file()
    finally:
        cache.close()


def test_activate_shard_streaming_and_deferred_cleanup(tmp_path):
    s0 = _build_safetensors_bytes({"model.layers.0.weight": ("F16", [2, 2], b"\x01" * 8)})
    model_dir = tmp_path / "model"
    other_dir = tmp_path / "other"
    model_dir.mkdir()
    other_dir.mkdir()
    manifest_path = tmp_path / "manifest.json"
    cache_dir = tmp_path / "shard_cache"

    shard_stream.prepare_streaming_manifest(
        model_id="org/m1",
        revision="main",
        subfolder="",
        hf_token="",
        model_dir=model_dir,
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        shard_files=[("model.safetensors", len(s0))],
        fetch_header_fn=lambda rp, url, sz: shard_stream.parse_safetensors_header_bytes(s0, sz, rp),
    )

    events: list[str] = []

    class _FakeDiskHandle:
        def __init__(self, filename: str) -> None:
            self.filename = filename

    class _FakeSTC:
        def __init__(self) -> None:
            self.tensor_files: list[str] = []
            self.handles: dict[str, object] = {}
            self.disk_handles: list[object] = []
            self.file_headers: dict[str, dict] = {}
            self.tensor_file_map: dict[str, str] = {}
            self.tensor_name_fixes: dict[str, str] = {}
            self.new_tensors: dict[str, object] | None = None

        def add_tensor_files(self, directory: str, warn_if_override: bool = True) -> None:
            events.append(f"orig_add:{directory}")

        def get_tensor(self, key: str):
            fn = self.tensor_file_map[key]
            assert Path(fn).is_file()
            self.handles[fn] = object()
            return key

        def get_codebook_marker(self, key: str, value: int):
            return value

        def get_tensor_handle(self, key: str, optional: bool = False):
            return self.tensor_file_map[key]

        def release_file(self, filename: str) -> None:
            self.handles[filename] = None
            events.append("orig_release")

        def close(self) -> None:
            events.append("orig_close")

        def end_deferred_load(self) -> str:
            return "ended"

        def abort_deferred_load(self) -> str:
            return "aborted"

    cache = shard_stream.StreamingShardCache.from_manifest(
        manifest_path,
        reserve_gb=0.0,
        download_fn=lambda *, target_path, **kw: Path(target_path).write_bytes(s0),
        disk_free_fn=lambda d: 10**11,
        enable_prefetch=False,
    )
    with shard_stream.activate_shard_streaming(cache, stc_cls=_FakeSTC):
        stc = _FakeSTC()
        stc.add_tensor_files(str(other_dir))
        assert events == [f"orig_add:{other_dir}"]

        stc.add_tensor_files(str(model_dir))
        shard_path = cache.shard_order[0]
        assert not Path(shard_path).is_file()

        assert stc.get_tensor("model.layers.0.weight") == "model.layers.0.weight"
        assert Path(shard_path).is_file()
        assert cache._pinned.get(shard_path, 0) == 1

        # end_deferred_load closes non-disk handles and unpins the shard.
        assert stc.end_deferred_load() == "ended"
        assert "orig_release" in events
        assert stc.handles[shard_path] is None
        assert cache._pinned.get(shard_path, 0) == 0

        # If listed in disk_handles, end_deferred_load preserves pin & handle.
        assert stc.get_tensor("model.layers.0.weight") == "model.layers.0.weight"
        stc.disk_handles = [_FakeDiskHandle(shard_path)]
        stc.end_deferred_load()
        assert stc.handles[shard_path] is not None
        assert cache._pinned.get(shard_path, 0) == 1

        # New in-memory tensors must not trigger disk download.
        stc.new_tensors = {"fresh.weight": object()}
        stc.tensor_file_map["fresh.weight"] = "/nonexistent/fresh.safetensors"
        assert cache._pinned.get("/nonexistent/fresh.safetensors", 0) == 0

        stc.disk_handles.clear()
        assert stc.abort_deferred_load() == "aborted"
        assert stc.handles[shard_path] is None
        assert cache._pinned.get(shard_path, 0) == 0

        stc.close()
        assert "orig_close" in events
    cache.close()


def test_write_subprocess_sitecustomize_and_compile_compaction(tmp_path):
    site_dir = tmp_path / ".bq-site"
    target = shard_stream.write_subprocess_sitecustomize(site_dir)
    assert target.is_file()
    text = target.read_text(encoding="utf-8")
    compile(text, str(target), "exec")
    assert "BQ_SHARD_MANIFEST" in text
    assert "activate_shard_streaming" in text

    work_dir = tmp_path / "work-4.0"
    qtensors = work_dir / "qtensors"
    qtensors.mkdir(parents=True)
    for d in ("ckpt", "ckpt_old"):
        (work_dir / d).mkdir()
        (work_dir / d / "dummy.bin").write_bytes(b"123")

    q0 = qtensors / "q_0000.safetensors"
    q1 = qtensors / "q_0001.safetensors"
    q0.write_bytes(
        _build_safetensors_bytes(
            {
                "a.weight": ("F16", [1, 2], b"\x00" * 4),
                "b.weight": ("F16", [1, 2], b"\x01" * 4),
            }
        )
    )
    q1.write_bytes(_build_safetensors_bytes({"c.weight": ("F16", [1, 2], b"\x02" * 4)}))

    cache_evicted = {"count": 0}

    class _FakeCache:
        def evict_all_unpinned(self) -> int:
            cache_evicted["count"] += 1
            return 2 * (1024**3)

    save_calls: list[str] = []

    class _FakeCompileMod:
        @staticmethod
        def save_file(file_dict, out_path, *args, **kwargs):
            save_calls.append(out_path)
            return "saved"

        @classmethod
        def compile_model(cls, *args, **kwargs):
            # Only 'a.weight' consumed; q0 still holds 'b.weight' so q0 stays on disk.
            cls.save_file({"a.weight": object()}, str(tmp_path / "out-0.safetensors"))
            assert q0.exists()
            assert q1.exists()
            # 'b.weight' consumed; q0 is drained and unlinked while q1 remains.
            cls.save_file({"b.weight": object()}, str(tmp_path / "out-1.safetensors"))
            assert not q0.exists()
            assert q1.exists()
            # 'c.weight' consumed; q1 is unlinked.
            cls.save_file({"c.weight": object()}, str(tmp_path / "out-2.safetensors"))
            assert not q1.exists()
            return "compiled"

    orig_compile = _FakeCompileMod.compile_model
    orig_save = _FakeCompileMod.save_file
    with shard_stream.activate_compile_compaction(
        work_dir,
        shard_cache=_FakeCache(),
        enabled=True,
        compile_mod=_FakeCompileMod,
        convert_mod=None,
    ):
        assert _FakeCompileMod.compile_model() == "compiled"

    assert cache_evicted["count"] == 1
    assert not (work_dir / "ckpt").exists()
    assert not (work_dir / "ckpt_old").exists()
    assert len(save_calls) == 3
    assert _FakeCompileMod.compile_model == orig_compile
    assert _FakeCompileMod.save_file is orig_save
