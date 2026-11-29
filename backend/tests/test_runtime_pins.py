"""Lockstep checks between blockquant.runtime_pins, Dockerfile.runpod, fetch_cal_data.py, and VENDOR_MANIFEST.json."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from blockquant import runtime_pins

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "docker" / "Dockerfile.runpod"
FETCH_CAL_DATA = REPO_ROOT / "docker" / "fetch_cal_data.py"
VENDOR_MANIFEST = REPO_ROOT / "backend" / "src" / "blockquant" / "selfcal" / "VENDOR_MANIFEST.json"


def _dockerfile_arg(name: str) -> str:
    text = DOCKERFILE.read_text(encoding="utf-8")
    matches = re.findall(rf"^ARG\s+{re.escape(name)}=(\S+)\s*$", text, flags=re.MULTILINE)
    assert len(matches) == 1, f"Expected single ARG {name}= in Dockerfile.runpod, got {matches}"
    return matches[0]


def test_runtime_pins_match_dockerfile_runpod():
    text = DOCKERFILE.read_text(encoding="utf-8")

    assert _dockerfile_arg("EXLLAMAV3_REF") == runtime_pins.EXLLAMAV3_REF
    assert _dockerfile_arg("EXLLAMAV3_WHEEL") == runtime_pins.EXLLAMAV3_WHEEL
    assert _dockerfile_arg("EXLLAMAV3_WHEEL_SHA256") == runtime_pins.EXLLAMAV3_WHEEL_SHA256

    assert f'"torch=={runtime_pins.TORCH_VERSION}"' in text
    assert f"--index-url {runtime_pins.TORCH_INDEX_URL}" in text
    assert runtime_pins.EXLLAMAV3_WHEEL_FILENAME in text
    assert f'blockquant.python_version="{runtime_pins.PYTHON_VERSION}"' in text

    for dep in runtime_pins.RUNTIME_PIP_DEPS:
        assert f'"{dep}"' in text, f"Dependency {dep!r} missing from Dockerfile.runpod"


def test_runtime_pins_match_vendor_manifest():
    manifest = json.loads(VENDOR_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["_ref"] == runtime_pins.EXLLAMAV3_REF


def test_runtime_pins_match_fetch_cal_data():
    tree = ast.parse(FETCH_CAL_DATA.read_text(encoding="utf-8"))
    values: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ("FILES", "DEFAULT_REF", "URL_TEMPLATE"):
                values[key] = ast.literal_eval(node.value)

    assert values["DEFAULT_REF"] == runtime_pins.EXLLAMAV3_REF
    assert tuple(values["FILES"]) == runtime_pins.STANDARD_CAL_DATA_FILES
    assert values["URL_TEMPLATE"] == runtime_pins.STANDARD_CAL_DATA_URL_TEMPLATE


def test_standard_cal_data_url_pinned_and_rejects_traversal():
    url = runtime_pins.standard_cal_data_url("c4.utf8")
    assert runtime_pins.EXLLAMAV3_REF in url
    assert url.endswith("/standard_cal_data/c4.utf8")
    assert "/main/" not in url
    assert "/master/" not in url

    with pytest.raises(ValueError):
        runtime_pins.standard_cal_data_url("../etc/passwd")
