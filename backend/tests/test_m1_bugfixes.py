"""Regression tests for quant, self-cal, KL, preflight, publisher, and watchdog fixes."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

QUANT = ROOT / "src/blockquant/remote/quant.py"
CATBENCH = ROOT / "src/blockquant/remote/catbench.py"


def _lift(path: Path, names: tuple[str, ...], ns: dict) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in names)
        or (isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") in names for t in n.targets))
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_measured_all_counts_grouped_members(tmp_path):
    ns = _lift(QUANT, ("_rfn_count", "_measured_all"), {"json": json, "Path": Path})
    rfn = tmp_path / "rfn.json"
    measure = tmp_path / "measure.json"
    rfn.write_text(json.dumps({"results": [{"key": f"layer.{i}"} for i in range(6)]}), encoding="utf-8")

    # 2 grouped entries covering 6 members total satisfies exp=6 even though len(results)==2.
    measure.write_text(json.dumps({
        "results": [
            {"key": "group.0", "members": ["layer.0", "layer.1", "layer.2"]},
            {"key": "group.1", "members": ["layer.3", "layer.4", "layer.5"]},
        ]
    }), encoding="utf-8")
    assert ns["_measured_all"](measure, rfn) is True

    # Under-covered grouped entries must still return False.
    measure.write_text(json.dumps({
        "results": [
            {"key": "group.0", "members": ["layer.0", "layer.1"]},
            {"key": "layer.2"},
        ]
    }), encoding="utf-8")
    assert ns["_measured_all"](measure, rfn) is False


def test_sc_optimize_omits_head_bits_when_none(tmp_path):
    called_argvs = []

    def fake_stage(name, argv, out, done=None):
        called_argvs.append((name, argv))

    src = QUANT.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_sc_stages")
    segment = ast.unparse(fn_node)
    assert "if head_bits is not None:" in segment
    assert "'-hb', str(int(head_bits))" in segment or '"-hb", str(int(head_bits))' in segment
    assert "str(head_bits)" not in segment


def test_sc_cache_restore_trace_only_succeeds_without_rfn_and_measure(monkeypatch, tmp_path):
    ns = _lift(
        QUANT,
        ("_SC_CACHE_FILES", "_sc_cache_restore"),
        {"json": json, "Path": Path, "shutil": __import__("shutil"), "print": lambda *a, **k: None},
    )
    key = {"model_id": "qwen/Qwen3-8B", "schema": 1}
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "manifest.json").write_text(json.dumps(key), encoding="utf-8")
    (remote / "trace.json").write_text('{"rows": []}', encoding="utf-8")
    (remote / "cal.safetensors").write_bytes(b"cal")

    def download(repo_id, filename, **kw):
        p = remote / filename
        if not p.exists():
            raise FileNotFoundError(filename)
        return str(p)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    api = types.SimpleNamespace(token="t")
    work_lite = tmp_path / "lite"
    assert ns["_sc_cache_restore"](api, "o/r", dict(key), work_lite, trace_only=True) is True
    assert (work_lite / "trace.json").exists()
    assert (work_lite / "cal.safetensors").exists()

    work_full = tmp_path / "full"
    assert ns["_sc_cache_restore"](api, "o/r", dict(key), work_full, trace_only=False) is False


def test_kl_div_eval_short_circuits_after_fp16_oom(tmp_path):
    ns = _lift(QUANT, ("_kl_div_eval",), {"Path": Path, "print": lambda *a, **k: None})
    stats, method = ns["_kl_div_eval"](
        tmp_path / "q", tmp_path / "fp16", ref_state={"fp16_oom": True},
    )
    assert stats is None
    assert method == ""


def test_backfill_sibling_kl_keeps_same_bpw_plain_and_sc_distinct(monkeypatch, tmp_path):
    from blockquant import cards as real_cards

    rendered_cards = {}
    uploaded_quality = {}

    class FakeApi:
        def __init__(self, token=None):
            pass

        def list_models(self, author=None, search=None):
            return [
                types.SimpleNamespace(id="org/M-exl3-4.0bpw"),
                types.SimpleNamespace(id="org/M-exl3-SC-4.0bpw-H6"),
            ]

        def model_info(self, repo_id, files_metadata=True):
            return types.SimpleNamespace(
                siblings=[types.SimpleNamespace(rfilename="model.safetensors", size=4_000_000_000)]
            )

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id):
            if path_in_repo == "README.md":
                rendered_cards[repo_id] = path_or_fileobj.decode("utf-8")
            elif path_in_repo == "bq_quality.json":
                uploaded_quality[repo_id] = json.loads(path_or_fileobj.decode("utf-8"))

    class EntryNotFoundError(Exception):
        pass

    def hf_hub_download(repo_id, filename, token=None):
        p = tmp_path / repo_id.replace("/", "__") / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        if filename == "bq_quality.json":
            if repo_id == "org/M-exl3-4.0bpw":
                p.write_text(json.dumps({"kl_div": 0.041, "kl_method": "qbench · wiki2 · 40x2048"}))
                return str(p)
            raise EntryNotFoundError(filename)
        if filename == "blockquant.json":
            p.write_text(json.dumps({
                "quant": {
                    "codebook": "mul1",
                    "head_bits": 6,
                    "cal_rows": 250,
                    "calibration": "exllamav3 bundled",
                }
            }))
            return str(p)
        raise EntryNotFoundError(filename)

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = FakeApi
    hub.hf_hub_download = hf_hub_download
    hub.snapshot_download = lambda *a, **k: None
    hub_utils = types.ModuleType("huggingface_hub.utils")
    hub_utils.EntryNotFoundError = EntryNotFoundError
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", hub_utils)
    monkeypatch.setattr(real_cards, "fetch_license", lambda *a, **k: "apache-2.0")
    monkeypatch.setattr(real_cards, "collection_url_for", lambda **k: None)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 32}))

    ns = _lift(
        QUANT,
        ("_backfill_sibling_kl",),
        {
            "json": json,
            "Path": Path,
            "_repo_quant_config": lambda repo, tok: {"codebook": "mul1", "head_bits": 6},
            "_kl_div_eval": lambda *a, **k: (None, ""),
            "print": lambda *a, **k: None,
        },
    )
    outputs = [{
        "variant": "4.0",
        "hf_repo_id": "org/M-exl3-SC-4.0bpw-H6",
        "kl_div": 0.025,
        "kl_method": "qbench · self-sampled trace · 40 rows",
        "_size_gb": 4.2,
        "_head_bits": 6,
        "_codebook": "mul1",
        "_cal_rows": 250,
        "_name_parts": {"sc": True, "head_bits": 6},
    }]
    ns["_backfill_sibling_kl"](
        outputs=outputs, model_id="base/M", model_name="M", owner="org",
        hf_token="tok", head_bits=6, cal_rows=250, codebook="mul1",
        kl_rows=40, model_dir=model_dir, scratch_dir=tmp_path,
        donor_repo="org/M-exl3-6.0bpw",
    )
    assert set(rendered_cards) == {"org/M-exl3-4.0bpw", "org/M-exl3-SC-4.0bpw-H6"}
    assert "org/M-exl3-SC-4.0bpw-H6" in rendered_cards["org/M-exl3-4.0bpw"]
    assert "org/M-exl3-4.0bpw" in rendered_cards["org/M-exl3-SC-4.0bpw-H6"]


def test_backfill_runs_before_pin_heads_in_quant_main():
    src = QUANT.read_text(encoding="utf-8")
    main = src[src.index("def main() -> int:"):]
    assert main.index("_backfill_sibling_kl(") < main.index("_pin_heads(api, outputs)")
    assert "hf_login" not in src


def test_derive_model_facts_reads_nested_text_config():
    from blockquant.cards import derive_model_facts

    facts = derive_model_facts({
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "vision_config": {"depth": 24},
        "text_config": {"num_hidden_layers": 64, "num_experts": 128},
    }, model_name="Qwen3-VL-30B-A3B")
    assert facts["layers"] == 64
    assert facts["is_moe"] is True


def test_preflight_token_can_write_checks_fine_grained_permissions():
    preflight = _load_module("preflight_mod", REPO / "scripts/preflight.py")

    ok, err = preflight.token_can_write({"auth": {"accessToken": {"role": "read"}}})
    assert ok is False and "read-only" in err

    ok, err = preflight.token_can_write({
        "auth": {"accessToken": {"role": "fineGrained", "fineGrained": {"global": ["repo.content.read"]}}}
    })
    assert ok is False and "repo.write" in err

    ok, err = preflight.token_can_write({
        "auth": {"accessToken": {"role": "fineGrained", "fineGrained": {"global": ["repo.write"]}}}
    })
    assert ok is True and err is None

    ok, err = preflight.token_can_write({
        "auth": {
            "accessToken": {
                "role": "fineGrained",
                "fineGrained": {"global": [], "scoped": [{"permissions": ["repo.write"]}]},
            }
        }
    })
    assert ok is True and err is None


def test_publish_quant_uses_search_and_atomic_commit(monkeypatch, tmp_path):
    pub = _load_module("publish_quant_mod", ROOT / "scripts/publish_quant.py")

    seen_list_kwargs = {}

    class FakeApi:
        def list_models(self, **kw):
            seen_list_kwargs.update(kw)
            return [types.SimpleNamespace(id="org/Model-exl3-4.0bpw")]

        def create_commit(self, **kw):
            seen_list_kwargs["commit"] = kw

    repos = pub._discover_repos(FakeApi(), "Model", "org")
    assert seen_list_kwargs["search"] == "Model-exl3"
    assert [r["repo_id"] for r in repos] == ["org/Model-exl3-4.0bpw"]

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"quantization_config": {"bits": 4.5, "bits_per_weight": 4.5}}))

    class FakeOp:
        def __init__(self, path_in_repo, path_or_fileobj):
            self.path_in_repo = path_in_repo
            self.path_or_fileobj = path_or_fileobj

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda *a, **k: str(cfg_file)
    hub.CommitOperationAdd = FakeOp
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    api = FakeApi()
    pub._commit_card(api, "org/Model-exl3-4.5bpw", "4.5", "# Card", "<svg/>", "tok")
    ops = {o.path_in_repo: o.path_or_fileobj for o in seen_list_kwargs["commit"]["operations"]}
    assert set(ops) == {"README.md", "config.json", "kl.svg"}
    assert json.loads(ops["config.json"])["quantization_config"]["bits"] == 4


def test_catbench_backstop_uses_env_and_rest_delete():
    src = CATBENCH.read_text(encoding="utf-8")
    ns = _lift(
        CATBENCH,
        ("_arm_self_terminate_backstop",),
        {"os": __import__("os"), "sys": sys, "subprocess": MagicMock(), "print": lambda *a, **k: None},
    )
    ns["_arm_self_terminate_backstop"]("pod-1", "rpa_secret_value", 30.0)
    args, kwargs = ns["subprocess"].Popen.call_args
    assert "rpa_secret_value" not in " ".join(args[0])
    assert kwargs["env"]["BQ_KEY"] == "rpa_secret_value"
    assert kwargs["env"]["BQ_POD"] == "pod-1"
    assert "rest.runpod.io/v1/pods/" in args[0][2]
    assert "os.killpg(proc.pid, signal.SIGKILL)" in src


def test_run_catbench_job_omits_runpod_key_from_config():
    src = (ROOT / "scripts/run_catbench_job.py").read_text(encoding="utf-8")
    assert '"runpod_api_key"' not in src
    assert '"backstop_seconds"' not in src


def test_pod_watchdog_rest_parsing_and_delete(monkeypatch):
    wd = _load_module("pod_watchdog_mod", ROOT / "scripts/pod_watchdog.py")

    def fake_open(req, timeout=30):
        cm = MagicMock()
        cm.__enter__.return_value = types.SimpleNamespace(
            read=lambda: json.dumps({"pods": [{"id": "p1", "name": "bq-1-2-3", "desiredStatus": "RUNNING"}]}).encode()
        )
        cm.__exit__.return_value = False
        return cm

    with patch.object(wd.urllib.request, "urlopen", side_effect=fake_open):
        pods = wd.fetch_rest("rpa_key")
    assert [p.id for p in pods] == ["p1"]

    seen_req = {}

    def fake_delete(req, timeout=20):
        seen_req["method"] = req.get_method()
        seen_req["url"] = req.full_url
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    with patch.object(wd.urllib.request, "urlopen", side_effect=fake_delete):
        wd.terminate("rpa_key", "p1")
    assert seen_req == {"method": "DELETE", "url": "https://rest.runpod.io/v1/pods/p1"}


def test_run_runpod_job_is_moe_reads_subfolder(monkeypatch, tmp_path):
    sys.argv = ["run_runpod_job.py"]
    rj = _load_module("rj_sub", ROOT / "scripts/run_runpod_job.py")
    seen_filename = {}

    def fake_dl(model_id, filename, token=None):
        seen_filename["name"] = filename
        p = tmp_path / "config.json"
        p.write_text(json.dumps({"num_experts": 64}), encoding="utf-8")
        return str(p)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_dl)
    assert rj._default_codebook("org/multi", "tok", subfolder="BF16") == "mcg"
    assert seen_filename["name"] == "BF16/config.json"


def test_measured_all_rejects_empty_members_and_malformed_results(tmp_path):
    ns = _lift(QUANT, ("_rfn_count", "_measured_all"), {"json": json, "Path": Path})
    rfn = tmp_path / "rfn.json"
    measure = tmp_path / "measure.json"
    rfn.write_text(json.dumps({"results": [{"key": f"layer.{i}"} for i in range(6)]}), encoding="utf-8")

    # Empty members must count as 0, not 1.
    measure.write_text(json.dumps({
        "results": [
            {"key": "group.0", "members": [f"layer.{i}" for i in range(5)]},
            {"key": "empty", "members": []},
        ]
    }), encoding="utf-8")
    assert ns["_measured_all"](measure, rfn) is False

    # Non-list results and non-list members must return False without raising.
    for payload in (
        {"results": "123456"},
        {"results": 123},
        {"results": [{"key": "group.0", "members": 42}]},
        {"results": ["not-a-dict"] * 6},
    ):
        measure.write_text(json.dumps(payload), encoding="utf-8")
        assert ns["_measured_all"](measure, rfn) is False


def test_publish_quant_coerces_float_bits_on_integer_bpw_and_null_vision_bits(monkeypatch, tmp_path):
    pub = _load_module("publish_quant_mod_types", ROOT / "scripts/publish_quant.py")
    cfg_file = tmp_path / "config.json"
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda *a, **k: str(cfg_file)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    # Float 4.0 on integer bitrate 4.0 must still be coerced to int 4.
    cfg_file.write_text(json.dumps({"quantization_config": {"bits": 4.0, "bits_per_weight": 4.0}}))
    raw = pub._coerced_config_bytes("org/M-exl3-4.0bpw", "4.0", "tok")
    assert raw is not None
    qc = json.loads(raw)["quantization_config"]
    assert type(qc["bits"]) is int and qc["bits"] == 4
    assert type(qc["bits_per_weight"]) is float and qc["bits_per_weight"] == 4.0

    # Int bits_per_weight must also be coerced to float.
    cfg_file.write_text(json.dumps({"quantization_config": {"bits": 4, "bits_per_weight": 4}}))
    raw_bpw = pub._coerced_config_bytes("org/M-exl3-4.0bpw", "4.0", "tok")
    assert raw_bpw is not None
    assert type(json.loads(raw_bpw)["quantization_config"]["bits_per_weight"]) is float

    # Exact int + float matching returns None (no-op).
    cfg_file.write_text(json.dumps({"quantization_config": {"bits": 4, "bits_per_weight": 4.0}}))
    assert pub._coerced_config_bytes("org/M-exl3-4.0bpw", "4.0", "tok") is None

    # Explicit null vision_bits in config.json must fall back to blockquant.json.
    monkeypatch.setattr(
        pub,
        "_repo_metadata",
        lambda repo_id, tok: (
            {"vision_bits": None, "codebook": "mul1"},
            {"quant": {"vision_bits": 6, "codebook": "mul1"}},
        ),
    )
    monkeypatch.setattr(pub, "_real_size_gb", lambda api, repo_id: 5.0)
    rows = pub._quant_rows(
        api=MagicMock(),
        repos=[{"variant": "4.0", "repo_id": "org/M-exl3-4.0bpw"}],
        head_bits=6,
        codebook="mul1",
        cal_rows=250,
        token="tok",
    )
    assert rows[0]["vision_bits"] == 6


def test_preflight_token_can_write_validates_scoped_entity_and_org():
    preflight = _load_module("preflight_mod_scope", REPO / "scripts/preflight.py")

    def _fg(scoped, global_perms=None):
        return {
            "auth": {
                "accessToken": {
                    "role": "fineGrained",
                    "fineGrained": {"global": global_perms or [], "scoped": scoped},
                }
            }
        }

    # Single-repo scope cannot create new quant repos.
    ok, _ = preflight.token_can_write(
        _fg([{"entity": {"type": "model", "name": "other/one-repo"}, "permissions": ["repo.write"]}]),
        target_org="my-org",
    )
    assert ok is False

    # Different org scope must fail for target_org.
    ok, _ = preflight.token_can_write(
        _fg([{"entity": {"type": "org", "name": "unrelated-org"}, "permissions": ["repo.write"]}]),
        target_org="my-org",
    )
    assert ok is False

    # Matching org scope (case-insensitive) passes.
    ok, err = preflight.token_can_write(
        _fg([{"entity": {"type": "org", "name": "My-Org"}, "permissions": ["repo.write"]}]),
        target_org="my-org",
    )
    assert ok is True and err is None

    # Global repo.write still passes regardless of target_org.
    ok, err = preflight.token_can_write(_fg([], global_perms=["repo.write"]), target_org="my-org")
    assert ok is True and err is None


def test_pricing_lookup_normalizes_cloud_type_case():
    from blockquant.providers.runpod.pricing import lookup_live_price

    sdk = MagicMock()
    sdk.get_gpu.return_value = {"securePrice": None, "communityPrice": 1.11}
    assert lookup_live_price(sdk, "key", "NVIDIA H100 80GB HBM3", "secure") is None

    sdk.get_gpu.return_value = {"securePrice": 2.22, "communityPrice": None}
    assert lookup_live_price(sdk, "key", "NVIDIA H100 80GB HBM3", "community") is None
    assert lookup_live_price(sdk, "key", "NVIDIA H100 80GB HBM3", "all") == 2.22


def test_backfill_sibling_kl_null_config_falls_back_to_provenance(tmp_path, monkeypatch):
    from blockquant import cards as real_cards

    rendered_calls = []

    fake_cards = types.ModuleType("cards")
    fake_cards.exl3_repo_id = real_cards.exl3_repo_id
    fake_cards.parse_exl3_slug = real_cards.parse_exl3_slug
    fake_cards.fetch_license = lambda model_id, token=None: "apache-2.0"
    fake_cards.collection_url_for = lambda **kw: None
    fake_cards.build_kl_svg = lambda rows: None

    def _capture_card(**kw):
        rendered_calls.append(kw)
        return "# card"

    fake_cards.render_exl3_card = _capture_card
    monkeypatch.setitem(sys.modules, "cards", fake_cards)

    class _FakeEntryNotFound(Exception):
        pass

    class _FakeApi:
        def __init__(self, token=None):
            self.uploads = []

        def list_models(self, author=None, search=None):
            return [types.SimpleNamespace(id="Honkware/M-exl3-4.0bpw")]

        def model_info(self, repo_id, files_metadata=True):
            return types.SimpleNamespace(
                siblings=[types.SimpleNamespace(rfilename="model.safetensors", size=4_200_000_000)]
            )

        def upload_file(self, **kw):
            self.uploads.append(kw)

    qual_file = tmp_path / "bq_quality.json"
    qual_file.write_text(json.dumps({"kl_div": 0.0123, "kl_method": "qbench"}), encoding="utf-8")
    prov_file = tmp_path / "blockquant.json"
    prov_file.write_text(
        json.dumps({"quant": {"head_bits": 8, "vision_bits": 6, "codebook": "mul1"}}),
        encoding="utf-8",
    )
    cfg_file = tmp_path / "sibling_config.json"
    cfg_file.write_text(
        json.dumps({"quantization_config": {"head_bits": None, "vision_bits": None, "codebook": "mul1"}}),
        encoding="utf-8",
    )

    files_by_name = {
        "bq_quality.json": str(qual_file),
        "blockquant.json": str(prov_file),
        "config.json": str(cfg_file),
    }

    fake_hf_utils = types.ModuleType("huggingface_hub.utils")
    fake_hf_utils.EntryNotFoundError = _FakeEntryNotFound
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeApi
    fake_hf.hf_hub_download = lambda repo, filename, token=None: files_by_name[filename]
    fake_hf.snapshot_download = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", fake_hf_utils)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    ns = _lift(QUANT, ("_repo_quant_config", "_backfill_sibling_kl"), {
        "json": json,
        "Path": Path,
        "_kl_div_eval": lambda *a, **kw: (None, None),
    })

    ns["_backfill_sibling_kl"](
        outputs=[{"variant": "3.0", "hf_repo_id": "Honkware/M-exl3-3.0bpw", "kl_div": 0.02, "_size_gb": 3.1}],
        model_id="org/M",
        model_name="M",
        owner="Honkware",
        hf_token="tok",
        head_bits=6,
        cal_rows=250,
        codebook="mul1",
        kl_rows=40,
        model_dir=model_dir,
        scratch_dir=tmp_path,
    )

    sibling_calls = [c for c in rendered_calls if c["repo_id"] == "Honkware/M-exl3-4.0bpw"]
    assert len(sibling_calls) == 1
    assert sibling_calls[0]["head_bits"] == 8
    assert sibling_calls[0]["vision_bits"] == 6
