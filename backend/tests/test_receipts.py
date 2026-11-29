import json

from blockquant.models import QuantConfig
from blockquant.receipts import build_quant_recipe


def test_runpod_recipe_keeps_runtime_knobs_but_not_secrets(tmp_path):
    config = QuantConfig(
        model_id="tester/model",
        provider="runpod",
        variants=["4.5"],
        hf_token="hf-secret-token",
        runpod_api_key="runpod-secret-token",
        runpod_gpu_type="NVIDIA H100 NVL",
        runpod_cloud_type="SECURE",
        workspace_dir=tmp_path,
    )

    recipe = build_quant_recipe(config)

    assert recipe["runtime"] == {
        "provider": "runpod",
        "gpu_type": "NVIDIA H100 NVL",
        "cloud_type": "SECURE",
        "container_disk_gb": 150,
        "volume_gb": 100,
    }
    persisted = json.dumps(recipe)
    assert "hf-secret-token" not in persisted
    assert "runpod-secret-token" not in persisted
