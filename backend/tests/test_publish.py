"""publish_variant, run for real against a written conversion."""
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner import hub, provenance  # noqa: E402
from blockquant.runner.config import RunnerConfig  # noqa: E402


class _Api:
    def __init__(self):
        self.created = []
        self.uploaded = []

    def create_repo(self, repo_id, **kw):
        self.created.append(repo_id)

    def upload_file(self, **kw):
        self.uploaded.append(kw.get("repo_id"))


def _out_dir(tmp_path, **qc):
    d = tmp_path / "output-3.0bpw"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"quantization_config": qc}))
    return d


def _run_publish(
    monkeypatch,
    tmp_path,
    api,
    out,
    rec,
    variant,
    *,
    sc,
    vision_bits=None,
    head_bits=6,
    hf_token="t",
    sc_lite=False,
    pinned=None,
    has_ngram=False,
):
    pinned = pinned or {}
    cfg = RunnerConfig.from_dict(
        {
            "model_id": "Qwen/Qwen3.5-0.8B",
            "variants": [variant],
            "hf_token": hf_token,
            "hf_org": "Honkware",
            "head_bits": head_bits,
            "vision_bits": vision_bits,
            "sc": sc,
            "sc_lite": sc_lite,
            "mtp_bits": pinned.get("mtp_bits"),
            "ngram_bits": pinned.get("ngram_bits"),
            "hq": pinned.get("hq"),
            "cal_rows": 250,
            "codebook": "mul1",
            "job_id": "job-1",
        }
    )
    monkeypatch.setattr(
        hub,
        "_upload_folder_hb",
        lambda api_, src, repo_id, var, events_path=None: types.SimpleNamespace(oid="a" * 40),
    )
    monkeypatch.setattr(hub, "_dir_size_gb", lambda d: 0.5)
    monkeypatch.setattr(hub.shutil, "rmtree", lambda *a, **k: None)
    monkeypatch.setattr(provenance, "_model_has_tensor_substring", lambda d, part: has_ngram)

    repo_ids: list[str] = []
    hub.publish_variant(
        variant,
        out,
        tmp_path / "work",
        rec,
        cfg=cfg,
        api=api,
        owner="Honkware",
        model_name="Qwen3.5-0.8B",
        base_revision="a" * 40,
        exllamav3_src={"version": "1.6.5", "commit": None},
        model_dir=Path("/nonexistent"),
        repo_ids=repo_ids,
    )
    return repo_ids


def test_an_sc_quant_publishes_under_its_self_calibrated_name(monkeypatch, tmp_path):
    api = _Api()
    out = _out_dir(tmp_path, bits=3.0, head_bits=6, vision_bits=6, codebook="mul1")
    rec = {"variant": "3.0"}
    _run_publish(monkeypatch, tmp_path, api, out, rec, "3.0", sc=True)
    assert rec["hf_repo_id"] == "Honkware/Qwen3.5-0.8B-exl3-SC-3.0bpw-H6-V6"
    assert api.created == ["Honkware/Qwen3.5-0.8B-exl3-SC-3.0bpw-H6-V6"]
    assert rec["hf_url"].endswith("-SC-3.0bpw-H6-V6")


def test_an_sc_quant_with_a_copied_tower_carries_no_v(monkeypatch, tmp_path):
    out = _out_dir(tmp_path, bits=3.0, head_bits=6, codebook="mul1")
    rec = {"variant": "3.0"}
    _run_publish(monkeypatch, tmp_path, _Api(), out, rec, "3.0", sc=True)
    assert rec["hf_repo_id"] == "Honkware/Qwen3.5-0.8B-exl3-SC-3.0bpw-H6"


def test_a_plain_quant_states_nothing_it_did_not_choose(monkeypatch, tmp_path):
    out = _out_dir(tmp_path, bits=4.0, head_bits=6, vision_bits=6, codebook="mul1")
    rec = {"variant": "4.0"}
    _run_publish(monkeypatch, tmp_path, _Api(), out, rec, "4.0", sc=False)
    assert rec["hf_repo_id"] == "Honkware/Qwen3.5-0.8B-exl3-4.0bpw"


def test_a_plain_quant_names_a_tower_the_requester_pinned(monkeypatch, tmp_path):
    out = _out_dir(tmp_path, bits=4.0, head_bits=6, vision_bits=4, codebook="mul1")
    rec = {"variant": "4.0"}
    _run_publish(monkeypatch, tmp_path, _Api(), out, rec, "4.0", sc=False, vision_bits=4)
    assert rec["hf_repo_id"] == "Honkware/Qwen3.5-0.8B-exl3-4.0bpw-V4"


def test_without_a_token_it_records_the_readback_and_uploads_nothing(monkeypatch, tmp_path):
    api = _Api()
    out = _out_dir(tmp_path, bits=3.0, head_bits=6, vision_bits=6, codebook="mul1")
    rec = {"variant": "3.0"}
    _run_publish(monkeypatch, tmp_path, api, out, rec, "3.0", sc=True, hf_token="")
    assert api.created == []
    assert rec["_head_bits"] == 6 and rec["_vision_bits"] == 6
    assert rec["_name_parts"]["sc"] is True
