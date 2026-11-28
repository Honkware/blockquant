"""bq_quality.json has to be on disk before the folder upload."""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src/blockquant/runner/cli.py"


def _variant_loop():
    """The `for variant in variants:` loop inside run_job()."""
    for node in ast.walk(ast.parse(SRC.read_text())):
        if (isinstance(node, ast.For) and getattr(node.target, "id", "") == "variant"
                and getattr(node.iter, "id", "") == "variants"):
            return node
    pytest.fail("no `for variant in variants` loop in runner/cli.py")


def _line_of(loop, pred):
    return min((n.lineno for n in ast.walk(loop) if pred(n)), default=None)


def test_the_quality_file_is_written_before_publish_uploads():
    loop = _variant_loop()
    write = _line_of(loop, lambda n: (
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == "write_text"))
    publish = max((n.lineno for n in ast.walk(loop)
                   if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "publish_variant"),
                  default=None)
    assert write and publish, (write, publish)
    assert write < publish, (
        "bq_quality.json is written after the folder upload, so the KL number "
        "never reaches the repo")


def test_no_upload_is_guarded_on_a_repo_id_publish_has_not_set_yet():
    loop = _variant_loop()
    for n in ast.walk(loop):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "upload_file"):
            pytest.fail("upload_file inside the variant loop: rec['hf_repo_id'] "
                        "is not set until publish_variant, so this cannot run")
