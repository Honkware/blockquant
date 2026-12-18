"""Pinned runtime versions and wheel checksums shared across RunPod and Colab.

Kept in lockstep with docker/Dockerfile.runpod, docker/fetch_cal_data.py, and
backend/src/blockquant/selfcal/VENDOR_MANIFEST.json (enforced by pytest).
"""
from __future__ import annotations

EXLLAMAV3_REF = "406315512ca3af957388de0bc70635b896427806"
EXLLAMAV3_VERSION = "1.7.4"
MIN_EXLLAMAV3: tuple[int, int, int] = (1, 7, 4)

EXLLAMAV3_WHEEL = (
    "https://github.com/Honkware/blockquant/releases/download/exl3-dev-40631551/"
    "exllamav3-1.7.4%2Bcu128.torch2.8.0.g40631551-cp312-cp312-linux_x86_64.whl"
)
EXLLAMAV3_WHEEL_FILENAME = "exllamav3-1.7.4+cu128.torch2.8.0.g40631551-cp312-cp312-linux_x86_64.whl"
EXLLAMAV3_WHEEL_SHA256 = "1e6c7efa63522ff73ec9f0d8b87c6608c709fc9a28df8b8a6229b2f54451694b"

PYTHON_VERSION = "3.12"
PYTHON_ABI_TAG = "cp312"

TORCH_VERSION = "2.8.0"
TORCH_CUDA_VERSION = "12.8"
TORCH_CUDA_TAG = "cu128"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"

RUNTIME_PIP_DEPS: tuple[str, ...] = (
    "hf_transfer>=0.1.6",
    "huggingface-hub>=0.21",
    "transformers>=4.56.0,<5",
    "accelerate>=0.34",
    "tokenizers>=0.21.1",
    "safetensors>=0.4",
    "datasets>=2.0",
    "numpy>=2.1.0",
    "Pillow>=10.0",
    "marisa-trie>=1.2",
    "pydantic==2.11.0",
    "rich>=13.0",
    "tqdm",
    "psutil",
    "sentencepiece",
    "pyyaml",
    "typing_extensions",
    "einops",
    "requests",
    "flash-linear-attention>=0.5.0",
)

STANDARD_CAL_DATA_FILES: tuple[str, ...] = (
    "c4.utf8",
    "code.utf8",
    "multilingual.utf8",
    "technical.utf8",
    "tiny.utf8",
    "wiki.utf8",
)
STANDARD_CAL_DATA_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/turboderp-org/exllamav3/{ref}/"
    "exllamav3/conversion/standard_cal_data/"
)


def standard_cal_data_url(filename: str, ref: str = EXLLAMAV3_REF) -> str:
    """Return the raw GitHub URL for a pinned standard_cal_data file."""
    clean_ref = (ref or EXLLAMAV3_REF).strip()
    clean_name = filename.strip().lstrip("/")
    if not clean_name or "/" in clean_name or ".." in clean_name:
        raise ValueError(f"Invalid calibration data filename: {filename!r}")
    return STANDARD_CAL_DATA_URL_TEMPLATE.format(ref=clean_ref) + clean_name
