"""Unit tests for unified preflight and planner domain services."""
from __future__ import annotations

import json
import os
import types
from pathlib import Path

import pytest

from blockquant.planner import (
    donor_bitrate_for,
    expand_variants,
    kl_min_vram,
    kl_split_saving,
    plan_exl3_targets,
    plan_kl_split,
    plan_pods,
    quote_job,
    recommend_container_disk_gb,
    retry_min_vram,
    sc_min_vram,
)
from blockquant.preflight import (
    default_codebook_for_model,
    estimate_params_b,
    find_donor_quant,
    inspect_existing_repo,
    model_facts,
    parse_model_ref,
    preflight_model,
    token_can_write,
)

GPUS = [
    {"id": "NVIDIA GeForce RTX 3090", "displayName": "RTX 3090", "memoryInGb": 24, "communityPrice": 0.35, "securePrice": 0.46, "lowestPrice": {"stockStatus": "High"}},
    {"id": "NVIDIA GeForce RTX 4090", "displayName": "RTX 4090", "memoryInGb": 24, "communityPrice": 0.59, "securePrice": 0.69, "lowestPrice": {"stockStatus": "High"}},
    {"id": "NVIDIA A40", "displayName": "A40", "memoryInGb": 48, "communityPrice": 0.40, "securePrice": 0.47, "lowestPrice": {"stockStatus": "Medium"}},
    {"id": "NVIDIA A100-SXM4-80GB", "displayName": "A100 80GB", "memoryInGb": 80, "communityPrice": 1.49, "securePrice": 1.89, "lowestPrice": {"stockStatus": "Low"}},
    {"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "displayName": "RTX PRO 6000", "memoryInGb": 96, "communityPrice": 2.19, "securePrice": 2.49, "lowestPrice": {"stockStatus": "High"}},
    {"id": "NVIDIA B200", "displayName": "B200", "memoryInGb": 192, "communityPrice": 5.0, "securePrice": 6.0, "lowestPrice": {"stockStatus": "High"}},
]


def test_parse_model_ref_and_token_can_write():
    assert parse_model_ref("Qwen/Qwen2.5-7B-Instruct") == ("Qwen/Qwen2.5-7B-Instruct", "")
    assert parse_model_ref("Qwen/Qwen2.5-7B-Instruct@main") == ("Qwen/Qwen2.5-7B-Instruct", "main")
    assert parse_model_ref("https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/v1") == (
        "Qwen/Qwen2.5-7B-Instruct",
        "v1",
    )
    with pytest.raises(ValueError):
        parse_model_ref("../bad/path")

    ok, err = token_can_write({"auth": {"accessToken": {"role": "read"}}})
    assert ok is False and "read-only" in err

    fg = {
        "auth": {
            "accessToken": {
                "role": "fineGrained",
                "fineGrained": {
                    "global": [],
                    "scoped": [{"entity": {"type": "org", "name": "Honkware"}, "permissions": ["repo.write"]}],
                },
            }
        }
    }
    assert token_can_write(fg, target_org="honkware") == (True, None)
    assert token_can_write(fg, target_org="other-org")[0] is False


def test_preflight_model_dense_vl_subfolder_gated_and_donor(tmp_path):
    from huggingface_hub.utils import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError

    # 1. Subfolder auto-resolution + VL + MoE + donor lookup.
    bf16_cfg = tmp_path / "bf16_config.json"
    bf16_cfg.write_text(
        json.dumps(
            {
                "architectures": ["Qwen3VLMoeForConditionalGeneration"],
                "vision_config": {"depth": 24},
                "text_config": {
                    "num_hidden_layers": 48,
                    "num_experts": 128,
                    "torch_dtype": "bfloat16",
                    "vocab_size": 152064,
                },
            }
        ),
        encoding="utf-8",
    )

    class FakeApi:
        def whoami(self):
            return {"name": "Honkware", "auth": {"accessToken": {"role": "write"}}}

        def model_info(self, model_id, revision=None, files_metadata=False):
            return types.SimpleNamespace(
                sha="a" * 40,
                siblings=[types.SimpleNamespace(rfilename="BF16/config.json")],
            )

        def list_models(self, author=None, search=None, limit=1000):
            return [
                types.SimpleNamespace(id="Honkware/Qwen3-VL-30B-exl3-6.0bpw"),
                types.SimpleNamespace(id="Honkware/Qwen3-VL-30B-exl3-SC-4.0bpw-H6"),
            ]

    def fake_download(repo_id, filename, revision=None, token=None):
        if filename == "config.json":
            raise EntryNotFoundError("no root config")
        if filename == "BF16/config.json":
            return str(bf16_cfg)
        raise EntryNotFoundError(filename)

    def fake_weights(model_id, token, subfolder, revision):
        assert subfolder == "BF16"
        return types.SimpleNamespace(sha="a" * 40), ["BF16/model.safetensors"], 60_000_000_000

    res = preflight_model(
        "Qwen/Qwen3-VL-30B",
        hf_token="hf_tok",
        hf_org="Honkware",
        variants=["4.0"],
        sc=True,
        api=FakeApi(),
        download_fn=fake_download,
        weights_fn=fake_weights,
    )
    assert res["exists"] is True
    assert res["can_write"] is True
    assert res["subfolder"] == "BF16"
    assert res["arch"] == "Qwen3VLMoeForConditionalGeneration"
    assert res["arch_supported"] is True
    assert res["is_moe"] is True
    assert res["has_vision"] is True
    assert res["default_vision_bits"] == 6
    assert res["default_codebook"] == "mcg"
    assert res["size_gb"] == 60.0
    assert res["params_b"] == 30.0
    assert res["donor_repo"] == "Honkware/Qwen3-VL-30B-exl3-6.0bpw"

    # 2. Gated and 404 responses.
    import httpx

    def gated_dl(**kw):
        raise GatedRepoError("gated", response=httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co")))

    res_gated = preflight_model("meta-llama/Llama-3.3-70B-Instruct", api=FakeApi(), download_fn=gated_dl)
    assert res_gated["exists"] is True and res_gated["gated"] is True and res_gated["access_denied"] is True

    def missing_dl(**kw):
        raise RepositoryNotFoundError("not found", response=httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co")))

    res_404 = preflight_model("org/missing-model", api=FakeApi(), download_fn=missing_dl)
    assert res_404["exists"] is False

    # 3. Direct helpers.
    assert default_codebook_for_model(False) == "mul1"
    assert default_codebook_for_model(True) == "mcg"
    assert estimate_params_b({"dtype": "float16"}, 16.0) == 8.0
    assert model_facts({"hidden_size": 4096})["is_moe"] is False
    assert find_donor_quant("Qwen3-VL-30B", 6.0, hf_org="Honkware", api=FakeApi()) == "Honkware/Qwen3-VL-30B-exl3-6.0bpw"


def test_inspect_existing_repo_detects_match_and_conflicts(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"quantization_config": {"bits": 4, "bits_per_weight": 4.0, "head_bits": 6}}))
    readme = tmp_path / "README.md"
    readme.write_text("---\nbase_model: Qwen/Qwen2.5-7B-Instruct\n---\n")

    class FakeApi:
        def model_info(self, repo_id, revision=None):
            return types.SimpleNamespace(id=repo_id)

    def dl(repo_id, filename, token=None):
        return str(cfg if filename == "config.json" else readme)

    ok = inspect_existing_repo(
        "Honkware",
        "Qwen2.5-7B-Instruct-exl3-4.0bpw",
        source_model="Qwen/Qwen2.5-7B-Instruct",
        bpw="4.0",
        api=FakeApi(),
        download_fn=dl,
    )
    assert ok["exists"] is True and ok["settings_match"] is True

    vis_conflict = inspect_existing_repo(
        "Honkware",
        "Qwen2.5-7B-Instruct-exl3-4.0bpw",
        source_model="Qwen/Qwen2.5-7B-Instruct",
        bpw="4.0",
        has_vision=True,
        quant_options={"vision_bits": 6},
        api=FakeApi(),
        download_fn=dl,
    )
    assert vis_conflict["settings_match"] is False and vis_conflict["reason"] == "vision_tower_differs"


def test_planner_variants_kl_split_scaling_and_provider_routing():
    assert expand_variants("mid") == ["4.0", "4.5", "5.0"]
    assert expand_variants(["4.0", "4", "5.25"]) == ["4.0", "5.25"]
    with pytest.raises(ValueError, match="maximum allowed"):
        expand_variants([f"{1.0 + i * 0.25:.2f}" for i in range(13)])
    assert donor_bitrate_for(4.2) == "6.0"
    assert donor_bitrate_for(6.3) == "6.5"

    # KL eval streams by default (no split pod needed); legacy resident KL still computes split savings.
    floor = kl_min_vram(70.2, 24)
    assert floor == 81
    save_1 = kl_split_saving(GPUS, 70.2, floor, 24, is_moe=True, n_variants=1)
    save_4 = kl_split_saving(GPUS, 70.2, floor, 24, is_moe=True, n_variants=4)
    assert save_1 > 1.5
    assert save_4 > save_1 * 3.0
    assert plan_kl_split(GPUS, size_gb=70.2, is_moe=True, n_variants=2) is None
    assert plan_kl_split(GPUS, size_gb=70.2, is_moe=True, n_variants=2, streaming_kl=False)["floor"] == 81

    # B200 is excluded from plan_pods.
    pods = plan_pods(GPUS, size_gb=16.0, sc=False, kl=True)
    assert pods and all("B200" not in p["gpu_type"] for p in pods)
    assert sc_min_vram(60.0, 24) == 31
    assert sc_min_vram(140.0, 24) == 67
    assert recommend_container_disk_gb(70.0, ["4.0", "6.0"], sc=True) >= 150
    assert retry_min_vram(["CUDA out of memory"], prev=24) == 32
    assert retry_min_vram(["network blip"], prev=24) == 24

    # Provider routing: auto -> falls back to RunPod with explicit ack flag when no Colab pool.
    q_auto = quote_job(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        variants=["4.0"],
        size_gb=15.2,
        provider="auto",
        runpod_gpus=GPUS,
        runpod_balance=10.0,
    )
    assert q_auto["provider_requested"] == "auto"
    assert q_auto["provider_selected"] == "runpod"
    assert q_auto["fallback_to_runpod"] is True
    assert q_auto["requires_runpod_spend_ack"] is True
    assert q_auto["fallback_reason"] == "No Colab accounts configured"
    assert q_auto["live_pricing"] is True

    # Explicit provider=colab fails cleanly without switching to RunPod.
    q_colab = quote_job(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        variants=["4.0"],
        size_gb=15.2,
        provider="colab",
        runpod_gpus=GPUS,
    )
    assert q_colab["eligible"] is False
    assert q_colab["provider_selected"] is None
    assert q_colab["fallback_to_runpod"] is False

    # Explicit provider=runpod does not require fallback ack.
    q_rp = quote_job(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        variants=["4.0"],
        size_gb=15.2,
        provider="runpod",
        runpod_gpus=GPUS,
    )
    assert q_rp["provider_selected"] == "runpod"
    assert q_rp["fallback_to_runpod"] is False
    assert q_rp["requires_runpod_spend_ack"] is False

    # Target planning with already-uploaded detection.
    plan = plan_exl3_targets(
        "Qwen/Qwen2.5-7B-Instruct",
        ["4.0", "5.0"],
        owner="Honkware",
        inspect_fn=lambda owner, slug, **kw: {
            "exists": "4.0bpw" in slug,
            "settings_match": "4.0bpw" in slug,
            "reason": None,
        },
    )
    assert plan["already_uploaded"] == ["4.0"]
    assert plan["variants_to_run"] == ["5.0"]


def test_colab_quote_includes_donor_conversion_hours():
    def _colab_ok(**kwargs):
        return {"eligible": True, "gpu_type": "NVIDIA A100-SXM4-40GB", "vram_gb": 40, "speed": 1.1}

    base = quote_job(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        variants=["4.0"],
        size_gb=15.2,
        sc=True,
        needs_donor=False,
        provider="colab",
        colab_eligibility_fn=_colab_ok,
    )
    with_donor = quote_job(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        variants=["4.0"],
        size_gb=15.2,
        sc=True,
        needs_donor=True,
        provider="colab",
        colab_eligibility_fn=_colab_ok,
    )
    assert base["provider_selected"] == "colab"
    assert with_donor["low_hours"] > base["low_hours"]
    assert with_donor["high_hours"] > base["high_hours"]


def test_evaluate_colab_eligibility_and_auto_router_caps():
    from blockquant.db import Database
    from blockquant.planner import evaluate_colab_eligibility, recommend_min_ram_gb
    from blockquant.providers.colab.pool import ColabAccountPool

    db = Database(":memory:")
    try:
        pool = ColabAccountPool(db, secret_key="planner-colab-secret")
        # Empty pool -> ineligible with clear reason.
        empty_res = evaluate_colab_eligibility(size_gb=14.0, params_b=7.0, colab_pool=pool)
        assert empty_res["eligible"] is False
        assert empty_res["reason"] == "No Colab accounts configured"

        acc = pool.enroll_account(label="pro-plus-1", refresh_token="rt-1", tier="pro_plus", cu_balance=80.0)

        # 7B fits L4 (<=14B, <=24GB VRAM, <=170GB disk, <=53GB RAM).
        q_7b = quote_job(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            variants=["4.0"],
            size_gb=14.0,
            params_b=7.0,
            provider="auto",
            colab_pool=pool,
            runpod_gpus=GPUS,
        )
        assert q_7b["provider_selected"] == "colab"
        assert q_7b["colab_tier"] == "L4"
        assert q_7b["fallback_to_runpod"] is False
        assert q_7b["requires_runpod_spend_ack"] is False
        assert q_7b["container_disk_gb"] < 120
        assert q_7b["min_ram_gb"] == recommend_min_ram_gb(14.0, sc=False)

        # 20B (>14B) cannot pick L4 -> promotes to A100 (never T4).
        res_20b = evaluate_colab_eligibility(size_gb=40.0, params_b=20.0, min_vram=24, colab_pool=pool)
        assert res_20b["eligible"] is True
        assert res_20b["colab_tier"] == "A100"
        assert "T4" not in res_20b["gpu_type"]

        # Multi-GPU request -> ineligible on Colab; provider=auto falls back to RunPod with spend ack.
        q_multi = quote_job(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            variants=["4.0"],
            size_gb=14.0,
            gpu_count=2,
            provider="auto",
            colab_pool=pool,
            runpod_gpus=GPUS,
        )
        assert q_multi["provider_selected"] == "runpod"
        assert q_multi["fallback_to_runpod"] is True
        assert q_multi["requires_runpod_spend_ack"] is True
        assert "single-GPU" in (q_multi["fallback_reason"] or "")

        # 14B + streaming KL stays on L4 (24GB); 32B dense + KL fits A100 (<=40B dense).
        elig_14b_kl = evaluate_colab_eligibility(
            size_gb=28.0, params_b=14.0, kl=True, min_vram=24, colab_pool=pool
        )
        assert elig_14b_kl["eligible"] is True
        assert elig_14b_kl["colab_tier"] == "L4"
        assert elig_14b_kl["min_vram_gb"] == 24

        q_32b_kl = quote_job(
            model_id="Qwen/Qwen2.5-32B-Instruct",
            variants=["4.0"],
            size_gb=64.0,
            params_b=32.0,
            kl=True,
            provider="auto",
            colab_pool=pool,
            runpod_gpus=GPUS,
        )
        assert q_32b_kl["provider_selected"] == "colab"
        assert q_32b_kl["colab_tier"] == "A100"
        assert q_32b_kl["min_vram_gb"] == 24

        # 30B MoE (>20B MoE cap on A100) promotes to H100.
        q_30b_moe = quote_job(
            model_id="Qwen/Qwen3-30B-A3B",
            variants=["4.0"],
            size_gb=60.0,
            params_b=30.0,
            is_moe=True,
            provider="auto",
            colab_pool=pool,
            runpod_gpus=GPUS,
        )
        assert q_30b_moe["provider_selected"] == "colab"
        assert q_30b_moe["colab_tier"] == "H100"

        # 70B & 120B BF16 auto-enable shard streaming + compact compile and run on Colab H100.
        q_70b_auto = quote_job(
            model_id="meta-llama/Llama-3.3-70B-Instruct",
            variants=["4.0"],
            size_gb=140.0,
            params_b=70.0,
            provider="auto",
            colab_pool=pool,
            runpod_gpus=GPUS,
        )
        assert q_70b_auto["provider_selected"] == "colab"
        assert q_70b_auto["colab_tier"] == "H100"
        assert q_70b_auto["shard_streaming"] is True
        assert q_70b_auto["compact_compile"] is True
        assert q_70b_auto["container_disk_gb"] <= 200
        assert q_70b_auto["min_ram_gb"] <= 83

        q_120b_auto = quote_job(
            model_id="org/Dense-120B",
            variants=["4.0"],
            size_gb=240.0,
            params_b=120.0,
            provider="auto",
            colab_pool=pool,
            runpod_gpus=GPUS,
        )
        assert q_120b_auto["provider_selected"] == "colab"
        assert q_120b_auto["colab_tier"] == "H100"
        assert q_120b_auto["shard_streaming"] is True
        assert q_120b_auto["container_disk_gb"] <= 200

        # 405B (810GB) exceeds Colab 200GB disk cap even with shard streaming -> RunPod fallback / Colab fail.
        q_big_auto = quote_job(
            model_id="meta-llama/Llama-3.1-405B-Instruct",
            variants=["4.0"],
            size_gb=810.0,
            params_b=405.0,
            provider="auto",
            colab_pool=pool,
            runpod_gpus=GPUS,
        )
        assert q_big_auto["provider_selected"] == "runpod"
        assert q_big_auto["fallback_to_runpod"] is True
        assert q_big_auto["requires_runpod_spend_ack"] is True
        assert q_big_auto["min_vram_gb"] >= 24

        q_big_colab = quote_job(
            model_id="meta-llama/Llama-3.1-405B-Instruct",
            variants=["4.0"],
            size_gb=810.0,
            params_b=405.0,
            provider="colab",
            colab_pool=pool,
            runpod_gpus=GPUS,
        )
        assert q_big_colab["eligible"] is False
        assert q_big_colab["provider_selected"] is None
        assert q_big_colab["fallback_to_runpod"] is False

        # Pool cooling down -> falls back on auto with concrete pool reason.
        pool.set_cooldown(acc["id"], 600.0, error="preempted")
        res_cd = evaluate_colab_eligibility(size_gb=14.0, params_b=7.0, colab_pool=pool)
        assert res_cd["eligible"] is False
        assert "cooling down" in res_cd["reason"]
    finally:
        db.close()


def test_estimate_params_b_subfolder_hint_and_unquantized_fallback():
    assert estimate_params_b({"architectures": ["Qwen2ForCausalLM"]}, 15.2, subfolder="fp16") == 7.6
    assert estimate_params_b({"architectures": ["Qwen2ForCausalLM"]}, 30.4, subfolder="weights/fp32") == 7.6
    assert estimate_params_b({"architectures": ["Qwen2ForCausalLM"]}, 7.6, subfolder="fp8") == 7.6
    assert estimate_params_b({"architectures": ["Qwen2ForCausalLM"]}, 15.2) == 7.6
    assert estimate_params_b({"architectures": ["Qwen2ForCausalLM"], "quantization_config": {"bits": 4}}, 4.0) is None
    assert estimate_params_b({"architectures": ["Qwen2ForCausalLM"], "torch_dtype": "int3_custom"}, 15.2) is None


def test_preflight_model_discovers_donor_without_sc_or_variants(tmp_path):
    cfg = {"architectures": ["Qwen2ForCausalLM"], "num_hidden_layers": 28, "vocab_size": 152064}
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    class _FakeModel:
        def __init__(self, repo_id: str) -> None:
            self.id = repo_id

    class _FakeApi:
        def model_info(self, repo_id, revision=None, files_metadata=False):
            return types.SimpleNamespace(
                id=repo_id,
                gated=False,
                sha="rev123",
                siblings=[types.SimpleNamespace(rfilename="config.json")],
            )

        def list_models(self, author="", search="", limit=1000):
            return [_FakeModel("Honkware/Qwen2.5-7B-Instruct-exl3-6.0bpw")]

    def _weights(repo_id, token, sub, rev):
        return types.SimpleNamespace(sha="rev123"), ["model.safetensors"], 15_200_000_000

    res = preflight_model(
        "Qwen/Qwen2.5-7B-Instruct",
        hf_org="Honkware",
        api=_FakeApi(),
        download_fn=lambda repo_id, filename, **kwargs: str(cfg_path),
        weights_fn=_weights,
    )
    assert res["exists"] is True
    assert res["params_b"] == 7.6
    assert res["donor_repo"] == "Honkware/Qwen2.5-7B-Instruct-exl3-6.0bpw"

    res_bpw = preflight_model(
        "Qwen/Qwen2.5-7B-Instruct",
        hf_org="Honkware",
        variants=["4.0bpw"],
        api=_FakeApi(),
        download_fn=lambda repo_id, filename, **kwargs: str(cfg_path),
        weights_fn=_weights,
    )
    assert res_bpw["donor_repo"] == "Honkware/Qwen2.5-7B-Instruct-exl3-6.0bpw"


def test_expand_variants_and_schema_normalize_bpw_suffix():
    from api.schemas import CreateJobRequest

    assert expand_variants(["4.0bpw", "5.0 BPW", "4.0"]) == ["4.0", "5.0"]
    assert expand_variants("3.5bpw, 4.5 bpw") == ["3.5", "4.5"]
    for bad in ("bpw", "4.0bpwx", "abc", "9.0bpw"):
        with pytest.raises(ValueError):
            expand_variants([bad])

    req = CreateJobRequest(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        variants=["4.0bpw", "5.0bpw"],
        already_uploaded=["4.0bpw"],
    )
    assert req.variants == ["4.0", "5.0"]
    assert req.already_uploaded == ["4.0"]


def test_planner_donor_bpw_validation_and_explicit_max_price_per_hour():
    from api.schemas import CreateJobRequest, QuoteRequest
    from blockquant.planner import plan_pods

    # Whitespace-only donor_bpw normalizes to None and uses DEFAULT_DONOR_BPW cleanly.
    q_ws = QuoteRequest(model_id="Qwen/Qwen2.5-7B-Instruct", sc=True, donor_bpw="   ")
    assert q_ws.donor_bpw is None
    q_res = quote_job(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        variants=["4.0"],
        size_gb=14.0,
        sc=True,
        donor_bpw="   ",
        provider="runpod",
    )
    assert q_res["donor_bpw"] is None

    for bad in ("not-a-number", "0.5", "9.5", "nan", "inf"):
        with pytest.raises(ValueError):
            QuoteRequest(model_id="Qwen/Qwen2.5-7B-Instruct", sc=True, donor_bpw=bad)
        with pytest.raises(ValueError):
            CreateJobRequest(model_id="Qwen/Qwen2.5-7B-Instruct", sc=True, head_bits=6, donor_bpw=bad)
        with pytest.raises(ValueError):
            quote_job(
                model_id="Qwen/Qwen2.5-7B-Instruct",
                variants=["4.0"],
                size_gb=14.0,
                sc=True,
                donor_bpw=bad,
                provider="runpod",
            )

    gpus = [
        {
            "id": "NVIDIA GeForce RTX 4090",
            "displayName": "RTX 4090",
            "memoryInGb": 24,
            "communityPrice": 0.44,
            "securePrice": 0.69,
            "lowestPrice": {"stockStatus": "High"},
        },
        {
            "id": "NVIDIA RTX A6000",
            "displayName": "RTX A6000",
            "memoryInGb": 48,
            "communityPrice": 0.79,
            "securePrice": 0.99,
            "lowestPrice": {"stockStatus": "High"},
        },
    ]
    strict_pods = plan_pods(gpus, size_gb=14.0, max_price_per_hour=0.50)
    assert [p["gpu_type"] for p in strict_pods] == ["NVIDIA GeForce RTX 4090"]
    assert all(p["hourly_usd"] <= 0.50 for p in strict_pods)

    none_pods = plan_pods(gpus, size_gb=14.0, max_price_per_hour=0.20)
    assert none_pods == []

    q_capped = quote_job(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        variants=["4.0"],
        size_gb=14.0,
        provider="runpod",
        runpod_gpus=gpus,
        max_price_per_hour=0.50,
    )
    assert q_capped["hourly_usd"] == 0.44


def test_standalone_scripts_load_dotenv_without_overriding_caller_env(tmp_path, monkeypatch):
    import importlib.util

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for name in (
        "publish_quant.py",
        "run_catbench_job.py",
        "rescue_upload.py",
    ):
        src = (scripts_dir / name).read_text(encoding="utf-8")
        assert "override=True" not in src, f"{name} must not clobber caller env with override=True"

    # Empirically verify publish_quant.py preserves pre-set HF_TOKEN / HF_ENDPOINT.
    (tmp_path / ".env").write_text(
        "HF_TOKEN=dotenv_leaked_token\nHF_ENDPOINT=http://127.0.0.1:1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_TOKEN", "caller_explicit_token")
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:19999")

    spec = importlib.util.spec_from_file_location("publish_quant_probe", scripts_dir / "publish_quant.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["publish_quant.py", "--out-dir", str(tmp_path / "missing"), "--repo-id", "Org/M", "--base-repo", "Org/Base"],
    )
    with pytest.raises(SystemExit):
        mod.main()
    assert os.environ["HF_TOKEN"] == "caller_explicit_token"
    assert os.environ["HF_ENDPOINT"] == "http://127.0.0.1:19999"


def test_preflight_model_and_schema_handle_variant_presets_and_invalid_entries(tmp_path):
    from api.schemas import PreflightRequest, QuoteRequest

    req = PreflightRequest(model_id="org/m1", hf_org="Honkware", variants=["ladder"])
    assert req.variants == ["2.0", "2.5", "3.0", "3.5", "4.0", "5.0", "6.0"]

    with pytest.raises(ValueError):
        PreflightRequest(model_id="org/m1", variants=["not-a-number"])

    for bad_size in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            QuoteRequest(model_id="org/m1", size_gb=bad_size)

    cfg = {"architectures": ["Qwen2ForCausalLM"], "num_hidden_layers": 28, "vocab_size": 152064}
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    class _FakeModel:
        def __init__(self, repo_id: str) -> None:
            self.id = repo_id

    class _FakeApi:
        def model_info(self, repo_id, revision=None, files_metadata=False):
            return types.SimpleNamespace(
                id=repo_id,
                gated=False,
                sha="rev123",
                siblings=[types.SimpleNamespace(rfilename="config.json")],
            )

        def list_models(self, author="", search="", limit=1000):
            return [
                _FakeModel("Honkware/m1-exl3-6.0bpw"),
                _FakeModel("Honkware/m1-exl3-8.0bpw"),
            ]

    def _weights(repo_id, token, sub, rev):
        return types.SimpleNamespace(sha="rev123"), ["model.safetensors"], 15_200_000_000

    res = preflight_model(
        "org/m1",
        hf_org="Honkware",
        variants=["ladder", "not-a-number"],
        api=_FakeApi(),
        download_fn=lambda repo_id, filename, **kwargs: str(cfg_path),
        weights_fn=_weights,
    )
    assert res["exists"] is True
    assert res["donor_repo"] == "Honkware/m1-exl3-8.0bpw"


def test_uncoupled_layer_vram_ram_disk_and_preflight_metadata(tmp_path):
    from blockquant.planner import (
        convert_min_vram,
        estimate_layer_gb,
        recommend_container_disk_gb,
        recommend_min_ram_gb,
        vram_floor,
    )

    assert estimate_layer_gb(140.0, layers=80) == pytest.approx(1.75)
    assert estimate_layer_gb(140.0) == pytest.approx(1.75)
    assert convert_min_vram(140.0, floor=24, layers=80, hidden_size=8192) == 24
    assert convert_min_vram(240.0, floor=24, layers=96, hidden_size=8192) == 24
    # Massive single-layer MoE can exceed 24GB if layer_gb is large.
    assert convert_min_vram(320.0, floor=24, layers=32, hidden_size=8192, is_moe=True) > 24

    # KL eval streams, so kl=True does not inflate vram_floor to full model size.
    assert vram_floor(size_gb=140.0, sc=False, kl=True, layers=80, hidden_size=8192) == 24
    assert vram_floor(size_gb=70.0, sc=False, kl=True, streaming_kl=True) == 24
    assert vram_floor(size_gb=70.0, sc=False, kl=True, streaming_kl=False) == 80

    # Host RAM sized from calibration states + single swapped layer fits Colab 83GB up through 120B+.
    assert recommend_min_ram_gb(140.0, sc=False, layers=80, hidden_size=8192) < 40
    assert recommend_min_ram_gb(140.0, sc=True, layers=80, hidden_size=8192) < 45
    assert recommend_min_ram_gb(240.0, sc=True, layers=96, hidden_size=8192) < 60

    # Shard streaming + compact compile fits 70B & 120B BF16 inside Colab 200GB disk.
    assert recommend_container_disk_gb(140.0, ["4.0"], floor_gb=50, shard_streaming=True, compact_compile=True) <= 90
    assert recommend_container_disk_gb(240.0, ["4.0"], floor_gb=50, shard_streaming=True, compact_compile=True) <= 120
    assert recommend_container_disk_gb(810.0, ["4.0"], floor_gb=50, shard_streaming=True, compact_compile=True) > 200

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 80, "hidden_size": 8192, "vocab_size": 128256}),
        encoding="utf-8",
    )

    class _FakeApi:
        def model_info(self, repo_id, revision=None, files_metadata=False):
            return types.SimpleNamespace(
                id=repo_id,
                gated=False,
                sha="rev70b",
                siblings=[types.SimpleNamespace(rfilename="config.json")],
            )

    res = preflight_model(
        "meta-llama/Llama-3.3-70B-Instruct",
        api=_FakeApi(),
        download_fn=lambda repo_id, filename, **kwargs: str(cfg_path),
        weights_fn=lambda repo_id, token, sub, rev: (types.SimpleNamespace(sha="rev70b"), ["a.safetensors"], 140_000_000_000),
    )
    assert res["layers"] == 80
    assert res["hidden_size"] == 8192
