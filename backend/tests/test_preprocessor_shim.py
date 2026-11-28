"""The preprocessor config a VL quant has to ship, and why it must be real."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner.sanitize import _vision_preprocessor_config as prep  # noqa: E402


def _model(tmp_path, config, processor=None):
    (tmp_path / "config.json").write_text(json.dumps(config))
    if processor is not None:
        (tmp_path / "processor_config.json").write_text(json.dumps(processor))
    return tmp_path


def _written(tmp_path):
    return json.loads((tmp_path / "preprocessor_config.json").read_text())


QWEN3_5 = {
    "model_type": "qwen3_5",
    "vision_config": {"model_type": "qwen3_5", "patch_size": 16,
                      "spatial_merge_size": 2, "temporal_patch_size": 2},
}


def test_a_text_only_model_gets_nothing(tmp_path):
    prep(_model(tmp_path, {"architectures": ["Qwen3ForCausalLM"]}))
    assert not (tmp_path / "preprocessor_config.json").exists()


def test_a_model_that_ships_its_own_keeps_it(tmp_path):
    d = _model(tmp_path, QWEN3_5)
    (d / "preprocessor_config.json").write_text('{"size": {"shortest_edge": 336}}')
    prep(d)
    assert _written(d)["size"]["shortest_edge"] == 336


def test_the_models_own_processor_config_wins_over_our_derivation(tmp_path):
    real = {"size": {"shortest_edge": 65536, "longest_edge": 16777216},
            "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "image_processor_type": "Qwen2VLImageProcessorFast"}
    prep(_model(tmp_path, QWEN3_5, {"image_processor": real}))
    assert _written(tmp_path) == real


def test_a_half_written_processor_config_is_not_trusted(tmp_path):
    prep(_model(tmp_path, QWEN3_5, {"image_processor": {"patch_size": 16}}))
    assert _written(tmp_path)["size"]["shortest_edge"] == 65536


def test_qwen3_derivation_matches_what_qwen_ships(tmp_path):
    prep(_model(tmp_path, QWEN3_5))
    assert _written(tmp_path) == {
        "size": {"shortest_edge": 65536, "longest_edge": 16777216},
        "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "image_processor_type": "Qwen2VLImageProcessorFast",
    }


def test_qwen2_5_derivation_matches_what_qwen_ships(tmp_path):
    prep(_model(tmp_path, {
        "model_type": "qwen2_5_vl",
        "vision_config": {"model_type": "qwen2_5_vl", "patch_size": 14,
                          "spatial_merge_size": 2, "temporal_patch_size": 2},
    }))
    cfg = _written(tmp_path)
    assert cfg["size"] == {"shortest_edge": 3136, "longest_edge": 12845056}
    assert cfg["image_mean"][0] == 0.48145466


def test_glm4v_gets_the_processor_type_exllamav3_asserts_on(tmp_path):
    prep(_model(tmp_path, {
        "model_type": "glm4v",
        "vision_config": {"model_type": "glm4v", "patch_size": 14,
                          "spatial_merge_size": 2, "temporal_patch_size": 2},
    }))
    cfg = _written(tmp_path)
    assert cfg["image_processor_type"] == "Glm4vImageProcessor"
    assert cfg["size"] == {"shortest_edge": 12544, "longest_edge": 9633792}


def test_an_unknown_family_still_gets_a_loadable_budget(tmp_path):
    prep(_model(tmp_path, {
        "model_type": "somethingnew",
        "vision_config": {"patch_size": 14, "spatial_merge_size": 2},
    }))
    assert _written(tmp_path)["size"]["longest_edge"] == 12845056


def test_what_we_write_survives_smart_resize(tmp_path):
    prep(_model(tmp_path, QWEN3_5))
    cfg = _written(tmp_path)
    factor = cfg["patch_size"] * cfg["merge_size"]
    h = w = 1024
    beta = math.sqrt(h * w / cfg["size"]["longest_edge"])
    h_bar = math.floor(h / max(beta, 1) / factor) * factor
    assert h_bar > 0 and h_bar % factor == 0
    assert cfg["size"]["shortest_edge"] >= factor ** 2
