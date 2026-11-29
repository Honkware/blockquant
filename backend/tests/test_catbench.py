"""CatBench: what we pull out of a model reply, and what the sandbox lets run.

remote/catbench.py is stdlib-only at module scope, so it imports directly.
size_check lives in scripts/run_catbench_job.py, which pulls the provider stack
at import time, so it is AST-loaded the way test_drain_failure does it.
"""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from blockquant import preflight as pf  # noqa: E402
from blockquant.orchestrator import _diagnose_failure  # noqa: E402
from blockquant.planner import quote_catbench  # noqa: E402
from blockquant.runner import catbench as cb  # noqa: E402
from blockquant.runner.config import RunnerPaths  # noqa: E402

QUANT_JOB = "scripts/run_runpod_job.py"


def _load(src, want, ns):
    """Exec just the named top-level defs/assigns of a script into ns."""
    body = [n for n in ast.parse(open(src).read()).body
            if (isinstance(n, ast.FunctionDef) and n.name in want)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in want)]
    future = ast.ImportFrom(module="__future__",
                            names=[ast.alias(name="annotations", asname=None)], level=0)
    mod = ast.fix_missing_locations(ast.Module(body=[future] + body, type_ignores=[]))
    exec(compile(mod, src, "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def job():
    """Shared helpers for legacy image check tests."""
    import json
    import re
    from pathlib import Path
    ns = {"json": json, "Path": Path, "re": re}
    _load(QUANT_JOB, ("_FRAME", "_last_exception", "_GHCR_ACCEPT", "_image_missing"), ns)
    return ns


@pytest.fixture
def size_check():
    box = {"gb": None}

    def _check(model_id, token, max_gb, revision=""):
        return pf.catbench_size_check(
            model_id,
            token,
            max_gb,
            revision,
            weights_fn=lambda m, t, r: box["gb"],
        )

    return _check, box


# Prompts are the benchmark; they must not drift

def test_prompts_are_verbatim():
    assert cb.PROMPT_SVG == "Create a detailed SVG image of a cute kitten."
    assert cb.PROMPT_PY == "Write a Python script that draws a cute kitten using matplotlib."


# Pulling the answer out of a chatty reply

def test_extract_svg_ignores_the_prose_around_it():
    reply = "Sure! Here you go:\n```xml\n<svg viewBox='0 0 10 10'><circle r='3'/></svg>\n```\nCute, right?"
    assert cb.extract_svg(reply) == "<svg viewBox='0 0 10 10'><circle r='3'/></svg>"


def test_extract_svg_returns_none_when_there_is_none():
    assert cb.extract_svg("I cannot draw.") is None
    assert cb.extract_svg("") is None


def test_extract_python_prefers_the_biggest_fenced_block():
    reply = (
        "First install it:\n```bash\npip install matplotlib\n```\n"
        "Then:\n```python\nimport matplotlib.pyplot as plt\nplt.plot([1,2])\nplt.show()\n```\n"
    )
    got = cb.extract_python(reply)
    assert got.startswith("import matplotlib")
    assert "pip install" not in got


def test_extract_python_accepts_an_unfenced_script():
    assert cb.extract_python("import matplotlib.pyplot as plt\nplt.show()").startswith("import")


def test_extract_python_rejects_a_refusal():
    assert cb.extract_python("Sorry, I would rather not.") is None


# Which loader the pod reaches for

def _config(tmp_path, monkeypatch, body):
    (tmp_path / "config.json").write_text(body, encoding="utf-8")
    monkeypatch.setattr(cb, "MODEL_DIR", tmp_path)


def test_an_exl3_repo_is_detected_from_its_config(tmp_path, monkeypatch):
    # Verbatim from AnuAmba/Ornith-9B-6bpw-exl3, the run that crashed.
    _config(tmp_path, monkeypatch,
            '{"architectures": ["Qwen3_5ForConditionalGeneration"], '
            '"quantization_config": {"quant_method": "exl3", "bits": 6.0}}')
    assert cb.quant_method() == "exl3"


def test_plain_weights_report_no_quant_method(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '{"architectures": ["Qwen3ForCausalLM"]}')
    assert cb.quant_method() == ""


def test_a_missing_config_is_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "MODEL_DIR", tmp_path)
    assert cb.quant_method() == ""


def test_a_vl_repo_with_no_processor_config_gets_a_stand_in(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '{"architectures": ["Qwen3_5ForConditionalGeneration"], '
            '"vision_config": {"patch_size": 16, "spatial_merge_size": 2}}')
    cb._vision_preprocessor_shim()
    prep = json.loads((tmp_path / "preprocessor_config.json").read_text())
    assert prep["image_processor_type"] == "Qwen2VLImageProcessorFast"
    assert prep["patch_size"] == 16 and prep["merge_size"] == 2
    assert set(prep["size"]) == {"shortest_edge", "longest_edge"}


def test_the_models_own_processor_config_is_left_alone(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '{"vision_config": {"patch_size": 16}}')
    (tmp_path / "preprocessor_config.json").write_text('{"mine": true}')
    cb._vision_preprocessor_shim()
    assert json.loads((tmp_path / "preprocessor_config.json").read_text()) == {"mine": True}


def test_a_text_only_repo_gets_no_processor_config(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '{"architectures": ["Qwen3ForCausalLM"]}')
    cb._vision_preprocessor_shim()
    assert not (tmp_path / "preprocessor_config.json").exists()


def test_a_format_with_no_loader_says_so_before_transformers_does(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "MODEL_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="awq"):
        cb.load_model("awq")


def test_reply_is_cut_at_the_turn_boundary():
    assert cb._trim("<svg/></svg><|im_end|>\n<|im_start|>user") == "<svg/></svg>"
    assert cb._trim("  plain  ") == "plain"


def test_reasoning_the_template_opened_is_dropped():
    # The template puts <think> in the PROMPT, so the reply only ever carries
    # the closing tag and everything before it is thinking, not the answer.
    assert cb._trim("size the ears\n</think>\n\n<svg/></svg>") == "<svg/></svg>"
    assert cb._trim("<think>a</think>b") == "b"


def test_a_base_model_gets_the_raw_prompt():
    class _NoTemplate:
        chat_template = None

    assert cb._chat_wrap(_NoTemplate(), "hi") == ("hi", False, False)
    assert cb._chat_wrap(None, "hi") == ("hi", False, False)


def test_an_instruct_model_gets_its_template():
    class _Tok:
        chat_template = "x"

        @staticmethod
        def apply_chat_template(msgs, **kw):
            return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>"

    text, special, thinking = cb._chat_wrap(_Tok(), "hi")
    assert special is True
    assert thinking is False
    assert "hi" in text


def test_thinking_off_is_checked_in_the_render_not_the_call():
    # Qwen3.5's template, in the shape that matters: an unrecognised kwarg is
    # not an error, it just lands in the template unused and the prompt still
    # ends inside <think>. Only the top-level spelling turns reasoning off.
    class _Tok:
        chat_template = "x"

        @staticmethod
        def apply_chat_template(msgs, enable_thinking=None, **kw):
            tail = "<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n"
            return f"<|im_start|>assistant\n{tail}"

    text, _, thinking = cb._chat_wrap(_Tok(), "hi")
    assert thinking is False
    assert text.endswith("</think>\n\n")


def test_a_template_that_insists_on_thinking_is_reported():
    class _Tok:
        chat_template = "x"

        @staticmethod
        def apply_chat_template(msgs, **kw):
            return "<|im_start|>assistant\n<think>\n"

    _, _, thinking = cb._chat_wrap(_Tok(), "hi")
    assert thinking is True


def test_an_empty_run_says_whether_it_reasoned_or_answered():
    assert "reasoning" in cb._why_nothing("still sketching the tail", True, True, 2048)
    assert cb._why_nothing("</think>\n\nHere you go", True, False, 2048) == ""
    assert "2048" in cb._why_nothing("half an answer", False, True, 2048)
    assert cb._why_nothing("a cat is nice", False, False, 2048) == ""


# The sandbox. This is the part that runs model-written code.

# Everything below draws something, so it needs matplotlib. Pods install it;
# neither the VPS nor a dev box has to. Skipped rather than left failing --
# test_upstream_treats_a_crash_after_drawing_as_fatal expects exit 1, and a
# missing import exits 1 too, so without this it passes for the wrong reason.
needs_mpl = pytest.mark.skipif(
    importlib.util.find_spec("matplotlib") is None,
    reason="matplotlib is only needed where a kitten is actually drawn",
)

# HfRunner's loading block imports torch, which the controller venv has no
# reason to carry -- it is a pod-side dependency.
needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="torch is only present on the pod image",
)

KITTEN = """
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(3, 3))
ax.add_patch(plt.Circle((0.5, 0.5), 0.3, color="orange"))
ax.set_axis_off()
plt.show()
"""


@needs_mpl
def test_sandbox_renders_a_figure():
    png, err = cb.run_untrusted_python(KITTEN)
    assert png and png[:8] == b"\x89PNG\r\n\x1a\n"
    assert err is None


@needs_mpl
def test_sandbox_saves_a_figure_the_script_never_showed():
    png, _ = cb.run_untrusted_python(
        "import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\nax.plot([1, 2, 3])\n"
    )
    assert png and png[:8] == b"\x89PNG\r\n\x1a\n"


@needs_mpl
def test_sandbox_blocks_the_network():
    png, err = cb.run_untrusted_python(
        "import socket\nsocket.create_connection(('1.1.1.1', 80), 3)\n"
    )
    assert png is None
    assert "network disabled" in err


@needs_mpl
def test_sandbox_kills_a_script_that_never_ends(monkeypatch):
    monkeypatch.setattr(cb, "SBX_CPU_S", 3)
    monkeypatch.setattr(cb, "SBX_TIMEOUT_S", 15)
    png, err = cb.run_untrusted_python("while True:\n    pass\n")
    assert png is None
    assert err


@needs_mpl
def test_sandbox_hands_the_child_no_secrets(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_do_not_leak")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_do_not_leak")
    png, err = cb.run_untrusted_python(
        "import os\n"
        "leak = [k for k in os.environ if 'TOKEN' in k or 'RUNPOD' in k]\n"
        "assert not leak, leak\n"
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\nax.plot([1])\n"
    )
    assert png, err


@needs_mpl
def test_sandbox_survives_a_script_that_crashes_after_drawing():
    png, err = cb.run_untrusted_python(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\nax.plot([1, 2])\n"
        "raise ValueError('boom')\n"
    )
    assert png
    assert "ValueError" in err


# Would CatBench's own Action render this?
# The tails are what differ between us and upstream; the confinement above them
# is shared and is what the tests above cover. Running a tail on its own also
# means these pass off-pod, where dropping to `nobody` does not work.

_STUB_PREAMBLE = """
import builtins, os, sys, traceback
WORK, CODE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None
"""


def _run_tail(tmp_path, tail, code, out_name="figure.jpg"):
    """Exec one tail against `code`. Returns (bytes|None, exit status)."""
    import subprocess
    import sys

    (tmp_path / "kitten.py").write_text(code, encoding="utf-8")
    (tmp_path / "r.py").write_text(_STUB_PREAMBLE + tail, encoding="utf-8")
    out = tmp_path / out_name
    proc = subprocess.run(
        [sys.executable, str(tmp_path / "r.py"), str(tmp_path),
         str(tmp_path / "kitten.py"), str(out)],
        cwd=str(tmp_path), capture_output=True, timeout=120,
    )
    blob = out.read_bytes() if out.exists() and out.stat().st_size else None
    return blob, proc.returncode


@needs_mpl
def test_upstream_renders_an_ordinary_kitten(tmp_path):
    blob, rc = _run_tail(tmp_path, cb._TAIL_UPSTREAM, KITTEN)
    assert rc == 0 and blob


@needs_mpl
def test_upstream_gets_nothing_from_a_script_that_wrote_its_own_file(tmp_path):
    """Our tail falls back to an image the script wrote; theirs does not.

    A model that reaches for PIL, or savefig's and then closes the figure,
    passes here and lands in the gallery as a broken cell.
    """
    code = (
        "import matplotlib\nmatplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\nax.plot([1, 2])\n"
        "fig.savefig('kitten_out.png')\nplt.close('all')\n"
    )
    blob, rc = _run_tail(tmp_path, cb._TAIL_UPSTREAM, code)
    assert rc == 3 and blob is None
    # Ours keeps it, which is why the two answers have to be asked separately.
    ours, _ = _run_tail(tmp_path, cb._TAIL_OURS, code, out_name="figure.png")
    assert ours


@needs_mpl
def test_upstream_treats_a_crash_after_drawing_as_fatal(tmp_path):
    """We keep the picture and report the crash; upstream returns 1 and saves
    nothing, so a partial run is contributable here and broken there."""
    code = (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\nax.plot([1, 2])\n"
        "raise ValueError('boom')\n"
    )
    blob, rc = _run_tail(tmp_path, cb._TAIL_UPSTREAM, code)
    assert rc == 1 and blob is None


@needs_mpl
def test_upstream_survives_a_script_that_parses_args(tmp_path):
    """Their renderer blanks argv before exec. Ours passes the sandbox's own
    argv through, so a script calling parse_args() sees three stray paths."""
    code = (
        "import argparse\n"
        "p = argparse.ArgumentParser()\np.add_argument('--size', type=int, default=3)\n"
        "a = p.parse_args()\n"
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(a.size, a.size))\nax.plot([1, 2])\n"
    )
    blob, rc = _run_tail(tmp_path, cb._TAIL_UPSTREAM, code)
    assert rc == 0 and blob


@needs_mpl
def test_a_blank_trailing_figure_is_caught(tmp_path):
    """Upstream saves the CURRENT figure, not the one with the kitten in it.

    Their script would exit 0 here and publish an empty cell. File size cannot
    separate the two -- a blank JPEG runs ~3 KB against ~4.5 KB for a plain
    circle-and-ears kitten -- so the guard looks at the axes instead.
    """
    blob, rc = _run_tail(tmp_path, cb._TAIL_UPSTREAM, KITTEN + "\nplt.figure()\n")
    assert rc == 6 and blob is None
    # Ours picks the figure with the kitten in it, so this only fails upstream.
    ours, _ = _run_tail(tmp_path, cb._TAIL_OURS, KITTEN + "\nplt.figure()\n",
                        out_name="figure.png")
    assert ours


# Loading a plain bf16 model
# Every bench until now was an EXL3 quant, so the transformers branch had never
# actually run on the image. Its first outing died on a missing accelerate,
# 14 minutes and one pod in.

@needs_torch
def test_a_missing_accelerate_falls_back_instead_of_failing_the_pod(monkeypatch):
    """device_map routes through accelerate, which transformers does not
    require. Losing a paid pod to an optional dependency is not acceptable."""
    calls = []

    class _Model:
        def to(self, dev):
            calls.append(("to", dev))
            return self

        def eval(self):
            return self

    def from_pretrained(path, **kw):
        calls.append(("load", tuple(sorted(k for k in kw if k != "dtype"))))
        if "device_map" in kw:
            raise ValueError(
                "Using a `device_map` ... requires `accelerate`. You can install "
                "it with `pip install accelerate`")
        return _Model()

    model = _fake_hf_load(monkeypatch, from_pretrained)
    assert model is not None
    # Tried the fast path, fell back, and put the model on the GPU itself.
    assert calls[0][1] and "device_map" in calls[0][1]
    assert ("to", "cuda:0") in calls


@needs_torch
def test_an_unrelated_load_error_is_not_swallowed(monkeypatch):
    """Only the accelerate case falls back. A real failure must still surface."""
    def from_pretrained(path, **kw):
        raise ValueError("Unknown quantization type, got exl3")

    with pytest.raises(ValueError, match="Unknown quantization"):
        _fake_hf_load(monkeypatch, from_pretrained)


def _fake_hf_load(monkeypatch, from_pretrained):
    """Drive HfRunner.__init__'s loading block with a stubbed transformers."""
    import types
    tf = types.ModuleType("transformers")
    tf.__version__ = "4.57.0"
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=from_pretrained)
    tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: types.SimpleNamespace(chat_template=None))
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setattr(cb, "_hf_tokenizer", lambda: None)
    runner = cb.HFRunner.__new__(cb.HFRunner)
    cb.HFRunner.__init__(runner)
    return runner.model


# The size cap, before any pod exists

def test_size_check_passes_a_small_model(size_check):
    check, box = size_check
    box["gb"] = 16.0
    got = check("org/small", "", 64.0)
    assert got == {"ok": True, "gb": 16.0, "error": None}


def test_size_check_rejects_over_one_h100(size_check):
    check, box = size_check
    box["gb"] = 140.0
    got = check("org/huge", "", 64.0)
    assert got["ok"] is False
    assert "140 GB" in got["error"]
    assert "64 GB" in got["error"]


def test_size_check_rejects_an_unmeasurable_model(size_check):
    check, box = size_check
    box["gb"] = None
    got = check("org/gated", "", 64.0)
    assert got["ok"] is False
    assert "could not read the size" in got["error"]


# The format cap, also before any compute instance exists

def _fmt(monkeypatch, fmt, supported=True, arch="Qwen3ForCausalLM", weightless=False, branches=()):
    monkeypatch.setattr(pf, "catbench_repo_format", lambda m, t="", r="", **kw: fmt)
    monkeypatch.setattr(pf, "_catbench_resolve_arch", lambda m, t="", r="", **kw: (arch, supported, True))
    monkeypatch.setattr(pf, "catbench_weightless", lambda m, t="", r="", **kw: weightless)
    monkeypatch.setattr(pf, "catbench_branches", lambda m, t="", **kw: list(branches))
    return pf.catbench_format_check("org/m", "")


def test_plain_weights_pass(monkeypatch):
    assert _fmt(monkeypatch, "") == {"ok": True, "format": "", "error": None}


def test_exl3_passes_on_a_supported_arch(monkeypatch):
    assert _fmt(monkeypatch, "exl3")["ok"] is True


def test_exl3_passes_on_a_linear_attn_arch(monkeypatch):
    assert _fmt(monkeypatch, "exl3", arch="Qwen3_5ForConditionalGeneration")["ok"] is True


def test_exl3_of_an_arch_exllamav3_never_heard_of_is_rejected(monkeypatch):
    got = _fmt(monkeypatch, "exl3", supported=False, arch="MadeUpForCausalLM")
    assert got["ok"] is False
    assert "MadeUpForCausalLM" in got["error"]


@pytest.mark.parametrize("fmt", ["gguf", "awq", "gptq", "compressed-tensors"])
def test_a_format_with_no_loader_is_rejected_by_name(monkeypatch, fmt):
    got = _fmt(monkeypatch, fmt)
    assert got["ok"] is False
    assert fmt.upper() in got["error"]


def test_a_repo_whose_weights_live_on_branches_is_rejected_with_the_branch_list(monkeypatch):
    got = _fmt(monkeypatch, "", weightless=True, branches=["4.00bpw", "6.00bpw"])
    assert got["ok"] is False
    assert "no weight files" in got["error"]
    assert "4.00bpw" in got["error"] and "6.00bpw" in got["error"]


def test_a_weightless_repo_with_no_branches_still_says_so(monkeypatch):
    got = _fmt(monkeypatch, "", weightless=True)
    assert got["ok"] is False
    assert "branches" not in got["error"]


# Failure diagnosis on remote runner logs

EXL3_TAIL = (
    "[progress] loading weights (exl3)\n"
    "Traceback (most recent call last):\n"
    '  File "/content/bq/bq-pkg/blockquant/runner/catbench.py", line 403, in run_catbench\n'
    "    runner = load_model(fmt)\n"
    "ValueError: Unknown quantization type, got exl3 - supported types are: ['awq']\n"
    "[joberror] ValueError: Unknown quantization type, got exl3\n"
)


def test_a_crash_reports_the_exception_not_the_word_failed():
    got = _diagnose_failure(EXL3_TAIL.splitlines())
    assert "Unknown quantization type" in got
    assert got != "failed"


def test_a_crash_with_no_traceback_falls_back_to_the_pods_own_error():
    got = _diagnose_failure(["[progress] loading weights", "[joberror] the pod ran dry"])
    assert "the pod ran dry" in got


def test_an_empty_log_still_reports_a_reason():
    assert _diagnose_failure([])


# A pin that was never pushed, caught before the first card

def _ghcr(monkeypatch, manifest):
    """Fake GHCR: the token call always works, the manifest call is `manifest`."""
    import io
    import urllib.request
    seen = []

    def fake(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        seen.append(url)
        if "/token?" in url:
            return io.BytesIO(b'{"token": "t"}')
        if isinstance(manifest, Exception):
            raise manifest
        return io.BytesIO(b"")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return seen


def test_a_tag_that_was_never_pushed_is_missing(job, monkeypatch):
    import urllib.error
    _ghcr(monkeypatch, urllib.error.HTTPError("u", 404, "Not Found", {}, None))
    assert job["_image_missing"]("ghcr.io/honkware/blockquant:sha-deadbeef") is True


def test_a_tag_that_resolves_is_not_missing(job, monkeypatch):
    _ghcr(monkeypatch, None)
    assert job["_image_missing"]("ghcr.io/honkware/blockquant:latest") is False


def test_an_unreachable_registry_never_blocks_a_launch(job, monkeypatch):
    _ghcr(monkeypatch, OSError("dns"))
    assert job["_image_missing"]("ghcr.io/honkware/blockquant:latest") is False


def test_a_registry_we_cannot_check_is_left_alone(job, monkeypatch):
    seen = _ghcr(monkeypatch, None)
    assert job["_image_missing"]("runpod/pytorch:1.0.3-cu1290-torch280-ubuntu2204") is False
    assert job["_image_missing"]("ghcr.io/honkware/blockquant") is False
    assert seen == []


def test_prose_that_mentions_matplotlib_is_not_code():
    """The failure this replaced: a chatty model's commentary reached exec().

    Real reply from Qwopus3.6 ended with a markdown bullet about
    solid_capstyle, and the keyword check ("matplotlib" in s) said yes to the
    whole thing. exec() reported an unterminated string literal from the prose.
    """
    prose = ("I'd use matplotlib here. The tail might look a bit weird with "
             "just plt.plot, so let's use a FancyBboxPatch instead.")
    assert cb.extract_python(prose) is None


def test_code_is_taken_out_of_a_reply_that_surrounds_it_with_prose():
    reply = (
        "Here is a kitten!\n\n"
        "```python\nimport matplotlib.pyplot as plt\nplt.plot([0, 1])\n```\n\n"
        "- The tail might look weird with a thick line, let's make it organic."
    )
    assert cb.extract_python(reply) == "import matplotlib.pyplot as plt\nplt.plot([0, 1])"


def test_a_fence_the_model_never_closed_is_still_recovered():
    """A verbose model runs out of budget mid-block, so there is no closer."""
    truncated = "Sure!\n\n```python\nimport matplotlib.pyplot as plt\nfig, ax = plt.subplots()\n"
    got = cb.extract_python(truncated)
    assert got and got.startswith("import matplotlib.pyplot as plt")


def test_portable_catbench_runner_env_paths_events_ordering_and_token_scrub(tmp_path, monkeypatch):
    work_root = tmp_path / "colab-work"
    cfg_path = tmp_path / "bq-config.json"
    result_path = tmp_path / "bq-result.json"
    events_path = tmp_path / "bq-events.jsonl"
    cfg_path.write_text(
        json.dumps({
            "model_id": "Qwen/Qwen3-8B",
            "revision": "main",
            "hf_token": "hf_secret_should_be_scrubbed",
            "runpod_api_key": "rpa_should_never_survive",
        }),
        encoding="utf-8",
    )

    monkeypatch.setenv("BQ_WORK_ROOT", str(work_root))
    monkeypatch.setenv("BQ_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("BQ_RESULT_PATH", str(result_path))
    monkeypatch.setenv("BQ_EVENTS_PATH", str(events_path))
    monkeypatch.setenv("BQ_PROVIDER", "colab")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_should_be_scrubbed")
    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_env_secret")

    observed = {"env_at_load": None, "result_exists_at_done": None, "download_dir": None}

    def _fake_download(model_id, token, revision="", *, model_dir=None):
        assert token == "hf_secret_should_be_scrubbed"
        observed["download_dir"] = Path(model_dir)
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        (Path(model_dir) / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}', encoding="utf-8")
        return Path(model_dir)

    class _FakeModel:
        loader = "transformers"
        engine = "4.57.0"

        def generate(self, prompt, max_new_tokens):
            if "SVG" in prompt:
                return "<svg viewBox='0 0 10 10'><circle r='4'/></svg>", ""
            return "```python\nimport matplotlib.pyplot as plt\nplt.plot([0, 1])\n```", ""

        def unload(self):
            pass

    def _fake_load(fmt, *, model_dir=None):
        observed["env_at_load"] = {
            "HF_TOKEN": __import__("os").environ.get("HF_TOKEN"),
            "RUNPOD_API_KEY": __import__("os").environ.get("RUNPOD_API_KEY"),
        }
        return _FakeModel()

    orig_emit_event = cb.emit_event

    def _spy_emit_event(kind, stage, **kw):
        if kind == "complete" and stage == "done":
            observed["result_exists_at_done"] = result_path.is_file() and result_path.stat().st_size > 0
        return orig_emit_event(kind, stage, **kw)

    monkeypatch.setattr(cb, "_ensure_matplotlib", lambda: None)
    monkeypatch.setattr(cb, "download", _fake_download)
    monkeypatch.setattr(cb, "load_model", _fake_load)
    monkeypatch.setattr(cb, "run_untrusted_python", lambda code, mode="ours": (b"\x89PNG\r\n\x1a\nfake", None))
    monkeypatch.setattr(cb, "emit_event", _spy_emit_event)

    rc = cb.main([])
    assert rc == 0
    assert not cfg_path.exists()
    assert observed["download_dir"] == work_root / "cb-model"
    assert observed["env_at_load"] == {"HF_TOKEN": None, "RUNPOD_API_KEY": None}
    assert observed["result_exists_at_done"] is True

    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == "complete"
    assert result["model_id"] == "Qwen/Qwen3-8B"
    assert result["svg"].startswith("<svg")
    assert result["python_png_b64"]
    assert result["upstream_render_ok"] is True

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stages = [e["stage"] for e in events]
    assert stages == ["init", "download", "download", "load", "load", "generate", "generate", "render", "done"]
    assert events[-1]["kind"] == "complete"
    assert not (work_root / "cb-model").exists()


def test_ensure_matplotlib_prefers_uv_pip_and_falls_back_to_pip(monkeypatch):
    import builtins
    import types

    real_import = builtins.__import__

    def _block_mpl(name, *args, **kwargs):
        if name == "matplotlib":
            raise ImportError("no matplotlib")
        return real_import(name, *args, **kwargs)

    calls = []

    def _fake_run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=0 if cmd[0] == "/usr/bin/uv" else 0)

    monkeypatch.setattr(builtins, "__import__", _block_mpl)
    monkeypatch.setattr(cb, "_find_uv", lambda: "/usr/bin/uv")
    monkeypatch.setattr(cb.subprocess, "run", _fake_run)
    cb._ensure_matplotlib()
    assert calls == [["/usr/bin/uv", "pip", "install", "--python", sys.executable, "--no-cache-dir", "-q", "matplotlib"]]

    calls.clear()
    monkeypatch.setattr(cb, "_find_uv", lambda: None)
    cb._ensure_matplotlib()
    assert calls == [[sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q", "matplotlib"]]


def test_remote_catbench_compat_shim_reexports_runner():
    from blockquant.remote import catbench as remote_cb

    assert remote_cb.PROMPT_SVG == cb.PROMPT_SVG
    assert remote_cb.run_catbench is cb.run_catbench
    assert remote_cb.run_untrusted_python is cb.run_untrusted_python


def test_quote_catbench_colab_and_runpod_cheapest_first():
    gpus = [
        {"id": "NVIDIA H100 80GB HBM3", "displayName": "H100", "memoryInGb": 80, "securePrice": 2.49, "communityPrice": 2.19, "lowestPrice": {"stockStatus": "High"}},
        {"id": "NVIDIA GeForce RTX 4090", "displayName": "RTX 4090", "memoryInGb": 24, "securePrice": 0.69, "communityPrice": 0.59, "lowestPrice": {"stockStatus": "High"}},
        {"id": "NVIDIA RTX A6000", "displayName": "RTX A6000", "memoryInGb": 48, "securePrice": 0.89, "communityPrice": 0.79, "lowestPrice": {"stockStatus": "High"}},
    ]

    q_colab = quote_catbench(
        model_id="Qwen/Qwen3-8B",
        size_gb=16.0,
        provider="auto",
        runpod_gpus=gpus,
        colab_eligibility_fn=lambda **kw: {"eligible": True, "gpu_type": "NVIDIA L4", "gpu_name": "L4", "colab_tier": "L4", "vram_gb": 24, "min_vram_gb": 24, "min_disk_gb": 62, "min_ram_gb": 20},
    )
    assert q_colab["provider_selected"] == "colab"
    assert q_colab["fallback_to_runpod"] is False
    assert q_colab["requires_runpod_spend_ack"] is False
    assert q_colab["low_usd"] == 0.0

    q_fallback = quote_catbench(
        model_id="Qwen/Qwen3-8B",
        size_gb=16.0,
        provider="auto",
        runpod_gpus=gpus,
        colab_eligibility_fn=lambda **kw: {"eligible": False, "reason": "No Colab accounts configured"},
    )
    assert q_fallback["provider_selected"] == "runpod"
    assert q_fallback["fallback_to_runpod"] is True
    assert q_fallback["requires_runpod_spend_ack"] is True
    assert q_fallback["gpu_type"] == "NVIDIA GeForce RTX 4090"
    assert q_fallback["cloud_type"] == "COMMUNITY"

    q_big = quote_catbench(
        model_id="Qwen/Qwen3-32B",
        size_gb=36.0,
        provider="runpod",
        runpod_gpus=gpus,
    )
    assert q_big["min_vram_gb"] == 44
    assert q_big["gpu_type"] == "NVIDIA RTX A6000"
    assert q_big["requires_runpod_spend_ack"] is False

