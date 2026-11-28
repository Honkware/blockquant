"""The pod's SSH sessions must carry the image's load-bearing ENV.

sshd on a RunPod pod runs outside the container's process tree, so an SSH
session inherits none of the Docker ENV. This failed silently: qbench could not
see the wikitext-2 warmed into the image because HF_DATASETS_CACHE was unset.
"""
from __future__ import annotations

import pathlib
import re

from blockquant.providers.runpod.backend import RunPodBackend
from blockquant.providers.runpod.provider import RunPodProvider

DOCKERFILE = pathlib.Path(__file__).resolve().parents[3] / "docker" / "Dockerfile.runpod"
PROVIDER = (pathlib.Path(__file__).resolve().parents[2]
            / "src" / "blockquant" / "providers" / "runpod" / "provider.py")
BACKEND = (pathlib.Path(__file__).resolve().parents[2]
           / "src" / "blockquant" / "providers" / "runpod" / "backend.py")


def _dockerfile_env(name: str) -> str:
    m = re.search(rf'^ENV {name}="?([^"\n]+)"?', DOCKERFILE.read_text(), re.M)
    assert m, f"{name} is not set in the Dockerfile"
    return m.group(1).strip()


def test_pod_env_matches_the_image():
    for cls in (RunPodProvider, RunPodBackend):
        for name, value in cls.POD_ENV.items():
            assert _dockerfile_env(name) == value, (
                f"{name} is {value!r} in {cls.__name__} but {_dockerfile_env(name)!r} in the Dockerfile"
            )


def test_every_remote_exec_carries_the_env():
    for src_path in (PROVIDER, BACKEND):
        text = src_path.read_text()
        sites = re.findall(r"client\.exec_command\(\s*([^,\n]+)", text)
        assert sites, f"no exec_command call sites found in {src_path.name}"
        for s in sites:
            # Allow passing a pre-wrapped `wrapped` variable produced by _with_pod_env.
            assert "_with_pod_env" in s or "wrapped" in s, (
                f"a remote exec in {src_path.name} skips the pod env: {s}"
            )
        if any("wrapped" in s for s in sites):
            assert "wrapped = self._with_pod_env(" in text


def test_the_export_is_shell_safe(monkeypatch):
    for cls in (RunPodProvider, RunPodBackend):
        monkeypatch.setattr(cls, "POD_ENV", {"X": "8.0;12.0+PTX"})
        out = cls._with_pod_env("echo hi")
        assert out.endswith("; echo hi")
        assert "'8.0;12.0+PTX'" in out
