"""Only the files that make up the model get sized, priced and downloaded."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("weights", ROOT / "src/blockquant/weights.py")
weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weights)

GB = 10**9


def _two_shard_sets(prefix=""):
    files = {f"{prefix}model-{i:05d}-of-00028.safetensors": 2 * GB for i in range(1, 29)}
    files.update({f"{prefix}model-{i:05d}-of-00018.safetensors": 3 * GB for i in range(1, 19)})
    files[f"{prefix}model-extra-00001-of-00001.safetensors"] = GB
    files.update({f"{prefix}model-{q}.gguf": 16 * GB for q in ("Q4_K_M", "Q8_0")})
    files.update({f"{prefix}{n}": 1000 for n in ("config.json", "tokenizer.json",
                                                   "chat_template.jinja", weights.INDEX)})
    shards = [f"model-{i:05d}-of-00028.safetensors" for i in range(1, 29)]
    shards.append("model-extra-00001-of-00001.safetensors")
    index = {"weight_map": {f"t{i}": s for i, s in enumerate(shards)}}
    return files, index


def test_the_index_decides_which_shards_are_the_model():
    files, index = _two_shard_sets()
    paths, nbytes = weights.pick(files, index)
    assert nbytes == 57 * GB
    assert not any("of-00018" in p or p.endswith(".gguf") for p in paths)
    assert {"config.json", "tokenizer.json", "chat_template.jinja", weights.INDEX} <= set(paths)
    assert sum(p.endswith(".safetensors") for p in paths) == 29


def test_no_index_takes_every_safetensors_but_no_other_format():
    files = {"model.safetensors": 8 * GB, "model-Q4.gguf": 4 * GB, "pytorch_model.bin": 8 * GB,
             "config.json": 1000}
    paths, nbytes = weights.pick(files)
    assert paths == ["model.safetensors", "config.json"]
    assert nbytes == 8 * GB


def test_folders_beside_the_model_are_not_part_of_it():
    files = {"model.safetensors": 8 * GB, "config.json": 1000,
             "fp8/model.safetensors": 4 * GB, "original/consolidated.00.pth": 8 * GB}
    paths, nbytes = weights.pick(files)
    assert paths == ["model.safetensors", "config.json"] and nbytes == 8 * GB


def test_a_subfolder_model_is_picked_the_same_way():
    files, index = _two_shard_sets("BF16/")
    files["README.md"] = 1000
    paths, nbytes = weights.pick(files, index, "BF16/")
    assert nbytes == 57 * GB
    assert all(p.startswith("BF16/") for p in paths)


def test_an_index_naming_missing_files_falls_back_to_what_is_there():
    files = {"model.safetensors": 8 * GB, "config.json": 1000}
    paths, nbytes = weights.pick(files, {"weight_map": {"a": "model-00001-of-00002.safetensors"}})
    assert nbytes == 8 * GB


def test_the_pod_downloads_only_the_picked_files():
    src = (ROOT / "src/blockquant/runner/hub.py").read_text()
    dl = src[src.index("def download_base_model"):]
    assert "allow_patterns=_files," in dl
    # Pinned before the listing, so the kl-only pod lists the base it scores.
    assert dl.index('base_revision = (_bq.get("base_model") or {}).get("revision")') \
        < dl.index("repo_weights(")


def test_weights_py_reaches_the_pod_and_the_image():
    import io
    import tarfile

    sys.path.insert(0, str(ROOT / "src"))
    from blockquant import orchestrator

    with tarfile.open(fileobj=io.BytesIO(orchestrator.build_runner_bundle()), mode="r:gz") as tf:
        assert "blockquant/weights.py" in tf.getnames()
    docker = (ROOT.parent / "docker/Dockerfile.runpod").read_text()
    assert "/opt/blockquant/weights.py" in docker


def test_the_launcher_and_the_quote_size_from_the_same_files(tmp_path):
    sys.path.insert(0, str(ROOT / "src"))
    from blockquant import preflight

    files, index = _two_shard_sets()
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text('{"architectures": ["Qwen2ForCausalLM"]}', encoding="utf-8")
    res = preflight.preflight_model(
        "o/m",
        download_fn=lambda **k: str(cfg_path),
        weights_fn=lambda *a, **k: (None, *weights.pick(files, index)),
    )
    assert res["size_gb"] == 57.0
