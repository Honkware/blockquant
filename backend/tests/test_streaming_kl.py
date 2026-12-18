"""Tests for layer-streaming KL evaluation and piggybacked FP16 reference capture."""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

from blockquant.runner import eval_kl, kl_stream


class _FakeTensor:
    """Tiny tensor stub supporting shapes, device hops, clone/detach, and simple linear transforms."""

    def __init__(self, data, *, device: str = "cpu", floating: bool = True) -> None:
        self.data = list(data) if isinstance(data, (list, tuple)) else [data]
        self.device = device
        self._floating = floating
        self.shape = (1, len(self.data))

    def is_floating_point(self) -> bool:
        return self._floating

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self.data, device=self.device, floating=self._floating)

    def detach(self) -> _FakeTensor:
        return self

    def to(self, device: str, copy: bool = False) -> _FakeTensor:
        return _FakeTensor(self.data, device=str(device), floating=self._floating)

    def __getitem__(self, item):
        return _FakeTensor(self.data[item], device=self.device, floating=self._floating)

    @property
    def ndim(self) -> int:
        return len(self.shape)


class _FakeArray:
    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def __getitem__(self, key):
        r_slice, c_slice = key
        rows = self._rows[r_slice]
        return _FakeTensor([c for row in rows for c in row[c_slice]], device="cpu", floating=False)


def _install_fake_ml(
    monkeypatch,
    *,
    free_vram_bytes: int = 24_000_000_000,
    oom_on_resident_load: bool = False,
    oom_on_row: int | None = None,
    events: list[str] | None = None,
):
    ev = events if events is not None else []

    class _OutOfMemoryError(RuntimeError):
        pass

    class _NoGradCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=_OutOfMemoryError,
        is_available=lambda: True,
        device_count=lambda: 1,
        mem_get_info=lambda d=0: (free_vram_bytes, free_vram_bytes),
        empty_cache=lambda: ev.append("empty_cache"),
    )
    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        inference_mode=lambda: _NoGradCtx(),
        cat=lambda rows: rows,
    )

    class _FakeSTC:
        def __init__(self) -> None:
            self.new_tensors = None
            self.begin_calls = 0
            self.end_calls = 0
            self.abort_calls = 0

        def begin_deferred_load(self):
            self.begin_calls += 1
            ev.append("stc.begin")

        def end_deferred_load(self):
            self.end_calls += 1
            ev.append("stc.end")

        def abort_deferred_load(self):
            self.abort_calls += 1
            ev.append("stc.abort")

        def close(self):
            ev.append("stc.close")

    class _FakeMod:
        def __init__(self, idx: int, scale: float, *, prefer_cpu: bool = False) -> None:
            self.idx = idx
            self.scale = scale
            self.caps = {"prefer_cpu": prefer_cpu}
            self.device = None
            self.loaded = False

        def can_defer_load(self) -> bool:
            return not self.caps.get("prefer_cpu", False)

        def load(self, device="cuda:0", source=None) -> None:
            ev.append(f"load:{self.idx}:{device}")
            loaded_now = [m for m in _ACTIVE_MODS if m.loaded]
            assert len(loaded_now) == 0 or device == "cpu" or source == "resident", (
                f"Expected at most 1 GPU module loaded in streaming mode, got {[m.idx for m in loaded_now]}"
            )
            self.device = str(device)
            self.loaded = True

        def unload(self) -> None:
            if self.loaded:
                ev.append(f"unload:{self.idx}")
            self.loaded = False
            self.device = None

        def prepare_for_device(self, x: _FakeTensor, params: dict) -> _FakeTensor:
            assert "input_ids" in params
            return x.to(self.device or "cpu")

        def forward(self, x: _FakeTensor, params: dict) -> _FakeTensor:
            return _FakeTensor([float(v) * self.scale + self.idx for v in x.data], device=self.device or "cpu")

    _ACTIVE_MODS: list[_FakeMod] = []

    class _FakeConfig:
        def __init__(self, model_dir: str) -> None:
            self.model_dir = model_dir
            self.stc = _FakeSTC()

        @classmethod
        def from_directory(cls, path: str) -> _FakeConfig:
            return cls(path)

        def override_dynamic_seq_len(self, n: int) -> None:
            pass

    class _FakeModel:
        def __init__(self, config: _FakeConfig, mods: list[_FakeMod] | None = None) -> None:
            self.config = config
            self.modules = (
                mods
                if mods is not None
                else [
                    _FakeMod(0, 1.0, prefer_cpu=True),
                    _FakeMod(1, 2.0),
                    _FakeMod(2, 0.5),
                    _FakeMod(3, 1.5),
                ]
            )
            _ACTIVE_MODS[:] = self.modules

        @classmethod
        def from_config(cls, config: _FakeConfig) -> _FakeModel:
            return cls(config)

        def load(self) -> None:
            if oom_on_resident_load:
                raise _OutOfMemoryError("CUDA out of memory during model.load()")
            for m in self.modules:
                m.load("cpu" if m.caps.get("prefer_cpu") else "cuda:0", source="resident")

        def unload(self) -> None:
            for m in self.modules:
                m.unload()

        def forward(self, seq: _FakeTensor, params: dict) -> _FakeTensor:
            if oom_on_row is not None and int(seq.data[0]) == oom_on_row:
                raise _OutOfMemoryError("CUDA out of memory during forward()")
            x = seq
            p = {"input_ids": seq, **params}
            for m in self.modules:
                x = m.prepare_for_device(x, p)
                x = m.forward(x, p)
            return x

    class _FakeCache:
        def __init__(self, model, max_num_tokens: int) -> None:
            pass

        def reset_states(self) -> None:
            pass

    class _FakeTokenizer:
        actual_vocab_size = 32

        @classmethod
        def from_config(cls, cfg) -> _FakeTokenizer:
            return cls()

    class _FakeGTensorCache:
        @staticmethod
        def drop_all() -> None:
            ev.append("g_tensor_cache.drop_all")

    fake_exl = types.SimpleNamespace(
        Cache=_FakeCache,
        Config=_FakeConfig,
        Model=_FakeModel,
        Tokenizer=_FakeTokenizer,
    )
    fake_exl_tensor = types.SimpleNamespace(g_tensor_cache=_FakeGTensorCache)

    class _FakeQCache:
        def __init__(self, cfg) -> None:
            pass

    def _get_test_rows(project, qcache):
        ids = _FakeArray([[1, 2, 3, 4], [5, 6, 7, 8]])
        ranges = [(0, 4), (0, 4)]
        return ids, ranges, 32

    def _save_reference_row(stage: str, row_idx: int, logits: _FakeTensor, r_range, conf_rows: list) -> None:
        (Path(stage) / f"row_{row_idx:06d}.safetensors").write_text(
            json.dumps({"logits": logits.data}),
            encoding="utf-8",
        )
        conf_rows.append(sum(logits.data))

    def _save_tensors(path: str, d: dict) -> None:
        Path(path).write_text(json.dumps({k: v for k, v in d.items()}), encoding="utf-8")

    class _FakeDiffStats:
        def __init__(self, ids, ranges, vocab, stage_dir: str) -> None:
            self.stage_dir = stage_dir
            self.rows_seen: list[tuple[int, list[float]]] = []
            self.kl_toks = []
            self.logprob_sum = 0.0
            self.logprob_count = 0
            self.total_count = 0

        def __call__(self, row_idx: int, logits: _FakeTensor) -> None:
            self.rows_seen.append((row_idx, list(logits.data)))

        def results(self) -> dict[str, float]:
            diffs = []
            for row_idx, q_vals in self.rows_seen:
                ref_vals = json.loads(
                    (Path(self.stage_dir) / f"row_{row_idx:06d}.safetensors").read_text(encoding="utf-8")
                )["logits"]
                diffs.extend(abs(a - b) for a, b in zip(q_vals, ref_vals))
            mean_diff = sum(diffs) / max(1, len(diffs))
            return {"kld": mean_diff, "kld_median": mean_diff, "ppl": math.exp(mean_diff)}

    fake_qbench_data = types.SimpleNamespace(QCache=_FakeQCache, get_test_rows=_get_test_rows, save_tensors=_save_tensors)
    fake_qbench_measure = types.SimpleNamespace(
        DiffStats=_FakeDiffStats,
        print_stats=lambda name, res: None,
        save_reference_row=_save_reference_row,
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl)
    monkeypatch.setitem(sys.modules, "exllamav3.util", types.SimpleNamespace(tensor=fake_exl_tensor))
    monkeypatch.setitem(sys.modules, "exllamav3.util.tensor", fake_exl_tensor)
    monkeypatch.setitem(sys.modules, "eval", types.SimpleNamespace(qbench=types.SimpleNamespace(data=fake_qbench_data, measure=fake_qbench_measure)))
    monkeypatch.setitem(sys.modules, "eval.qbench", types.SimpleNamespace(data=fake_qbench_data, measure=fake_qbench_measure))
    monkeypatch.setitem(sys.modules, "eval.qbench.data", fake_qbench_data)
    monkeypatch.setitem(sys.modules, "eval.qbench.measure", fake_qbench_measure)

    return _FakeConfig, _FakeModel, _FakeMod, fake_torch


def test_estimate_resident_vram_bytes_manifest_isolation_and_threshold(monkeypatch, tmp_path):
    _FakeConfig, _FakeModel, _FakeMod, fake_torch = _install_fake_ml(
        monkeypatch, free_vram_bytes=24_000_000_000
    )
    model_dir = tmp_path / "model"
    quant_dir = tmp_path / "output-4.0bpw"
    model_dir.mkdir()
    quant_dir.mkdir()
    (quant_dir / "out-0.safetensors").write_bytes(b"\x00" * 1_000_000_000)

    manifest = {
        "model_dir_real": str(model_dir.resolve()),
        "shards": [
            {"repo_path": "a.safetensors", "size_bytes": 11_000_000_000},
            {"repo_path": "b.safetensors", "size_bytes": 12_000_000_000},
        ],
    }
    (tmp_path / "shard_stream_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # model_dir matches manifest -> reads sum of size_bytes (23 GB).
    assert eval_kl._estimate_resident_vram_bytes(model_dir) == 23_000_000_000
    # Sibling quant_dir must NOT read FP16 manifest -> reads its own 1 GB safetensors!
    assert eval_kl._estimate_resident_vram_bytes(quant_dir) == 1_000_000_000

    assert eval_kl._should_stream_model(model_dir, None, fake_torch) is True
    assert eval_kl._should_stream_model(quant_dir, None, fake_torch) is False


def test_stream_forward_rows_lifecycle_and_exact_logits(monkeypatch, tmp_path):
    events: list[str] = []
    _FakeConfig, _FakeModel, _, _ = _install_fake_ml(monkeypatch, events=events)
    seqs = [_FakeTensor([1.0, 2.0]), _FakeTensor([3.0, 4.0])]
    streamed: dict[int, list[float]] = {}
    eval_kl._stream_forward_rows(tmp_path / "fp16", seqs, lambda r, out: streamed.setdefault(r, list(out.data)))

    assert streamed[0] == [8.25, 9.75]
    assert streamed[1] == [11.25, 12.75]
    resident = _FakeModel(_FakeConfig(str(tmp_path / "fp16")))
    resident.load()
    for r, seq in enumerate(seqs):
        assert streamed[r] == resident.forward(seq, {}).data
    # Layer 0 honored prefer_cpu, later layers ran on GPU, g_tensor_cache + stc.close cleaned per module.
    assert "load:0:cpu" in events
    assert "load:1:cuda:0" in events
    assert events.count("g_tensor_cache.drop_all") == 4
    assert events.count("stc.close") >= 4


def test_kl_div_eval_oom_fallback_resets_accumulated_state(monkeypatch, tmp_path):
    _install_fake_ml(monkeypatch, free_vram_bytes=0, oom_on_row=5)
    sc_dir = tmp_path / "selfcal"
    sc_dir.mkdir()
    monkeypatch.setattr(eval_kl, "_selfcal_dir", lambda: sc_dir)
    monkeypatch.setattr(kl_stream, "_selfcal_dir", lambda: sc_dir)
    monkeypatch.setattr(eval_kl, "_kl_kernel_usable", lambda: True)

    fp16_dir = tmp_path / "model"
    quant_dir = tmp_path / "output-4.0bpw"
    fp16_dir.mkdir()
    quant_dir.mkdir()
    ref_state: dict = {}

    stats, method = eval_kl._kl_div_eval(quant_dir, fp16_dir, rows=2, seq_len=4, ref_state=ref_state)
    assert stats is not None
    assert stats["kld"] == 0.0
    assert "fp16_oom" not in ref_state
    assert "wiki2" in method


def test_piggyback_kl_collector_deferred_gap_and_ignore_quant_reloads(monkeypatch, tmp_path):
    events: list[str] = []
    _FakeConfig, _FakeModel, _FakeMod, _ = _install_fake_ml(monkeypatch, events=events)
    sc_dir = tmp_path / "selfcal"
    sc_dir.mkdir()
    monkeypatch.setattr(eval_kl, "_selfcal_dir", lambda: sc_dir)
    monkeypatch.setattr(kl_stream, "_selfcal_dir", lambda: sc_dir)
    monkeypatch.setattr(eval_kl, "_kl_kernel_usable", lambda: True)

    fp16_dir = tmp_path / "model"
    quant_dir = tmp_path / "output-4.0bpw"
    fp16_dir.mkdir()
    quant_dir.mkdir()
    work_root = tmp_path / "quant_work"
    work_root.mkdir()
    ref_state: dict = {}

    cfg = _FakeConfig(str(fp16_dir))
    primary = _FakeModel(cfg)
    replica = _FakeModel(cfg)

    class _FakeConvertMod:
        @staticmethod
        def get_base_model():
            return primary

    collector = eval_kl.PiggybackKLCollector(
        fp16_dir=fp16_dir,
        ref_state=ref_state,
        work_dir=work_root,
        rows=2,
        seq_len=4,
    )
    with collector.attach_to_convert(_FakeConvertMod):
        model = _FakeConvertMod.get_base_model()
        assert model is primary
        # Conversion skips mod 0 (embedding) and loads mod 1 & mod 2 via deferred STC load.
        for idx in (1, 2):
            mod = model.modules[idx]
            cfg.stc.begin_deferred_load()
            mod.load("cuda:0")
            cfg.stc.end_deferred_load()
            cfg.stc.close()
            # Quantized write-back reload (with new_tensors populated) must be ignored cleanly.
            cfg.stc.new_tensors = {"qweight": object()}
            mod.load("cuda:0")
            cfg.stc.new_tensors = None
            mod.unload()
        # Replica loads must also be ignored cleanly.
        replica.modules[1].load("cuda:0")
        replica.modules[1].unload()
        # Finish exl_main before mod 3 -> finalize streams tail mod 3!
        collector.finalize()

    assert ref_state.get("stage")
    assert (Path(ref_state["stage"]) / "conf.safetensors").is_file()

    # Reuse the piggybacked reference stage directly inside _kl_div_eval (fail if FP16 model is loaded again!).
    orig_from_dir = _FakeConfig.from_directory

    def _forbid_fp16_reload(path: str):
        assert Path(path) != fp16_dir, "FP16 model should not be reloaded when piggyback stage is reused"
        return orig_from_dir(path)

    monkeypatch.setattr(_FakeConfig, "from_directory", staticmethod(_forbid_fp16_reload))
    stats, _ = eval_kl._kl_div_eval(quant_dir, fp16_dir, rows=2, seq_len=4, ref_state=ref_state)
    assert stats is not None
    assert stats["kld"] == 0.0
