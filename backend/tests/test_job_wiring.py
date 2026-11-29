"""The launcher, the provider, and the runner config have to agree."""
import ast
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner.config import RunnerConfig  # noqa: E402

RUNNER_CONFIG_SRC = ROOT / "src/blockquant/runner/config.py"
CALLERS = [ROOT / "scripts/run_runpod_job.py"]


def _call_kwargs(src: Path, func: str) -> set[str]:
    """Keywords passed at every call site of `func` in one file."""
    out: set[str] = set()
    found = False
    for node in ast.walk(ast.parse(src.read_text())):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == func):
            found = True
            out |= {k.arg for k in node.keywords if k.arg}
    if not found:
        pytest.fail(f"no call to {func}() in {src.name}")
    return out


def _cfg_keys() -> set[str]:
    """Keys the provider puts in the pod's config JSON."""
    src = (ROOT / "src/blockquant/providers/runpod/provider.py").read_text()
    for node in ast.walk(ast.parse(src)):
        tgt = node.target if isinstance(node, ast.AnnAssign) else \
            (node.targets[0] if isinstance(node, ast.Assign) and node.targets else None)
        if (getattr(tgt, "id", "") == "cfg" and isinstance(getattr(node, "value", None), ast.Dict)):
            return {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    pytest.fail("no cfg dict in provider.py")


@pytest.mark.parametrize("caller", CALLERS, ids=lambda p: p.name)
def test_callers_pass_only_what_run_pipeline_takes(caller):
    from blockquant.providers.runpod.provider import RunPodProvider
    takes = set(inspect.signature(RunPodProvider.run_pipeline).parameters)
    extra = _call_kwargs(caller, "run_pipeline") - takes
    assert not extra, f"{caller.name} passes {sorted(extra)}, run_pipeline does not take it"


@pytest.mark.parametrize("key", ["sc", "donor_repo", "head_bits", "vision_bits",
                                 "subfolder", "gpu_count", "codebook"])
def test_what_the_pod_reads_is_what_the_provider_sends(key):
    reads = {n.args[0].value
             for n in ast.walk(ast.parse(RUNNER_CONFIG_SRC.read_text()))
             if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "get" and getattr(n.func.value, "id", "") == "cfg"
                 and n.args and isinstance(n.args[0], ast.Constant))}
    assert key in RunnerConfig.__dataclass_fields__, f"RunnerConfig missing field {key!r}"
    assert key in reads, f"RunnerConfig.from_dict does not read {key!r}"
    assert key in _cfg_keys(), f"runner reads cfg[{key!r}], the provider never sends it"
