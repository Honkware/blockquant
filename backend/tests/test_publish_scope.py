"""Nested helpers across blockquant.runner must not read late-imported locals."""
import ast
from pathlib import Path

import pytest

RUNNER_DIR = Path(__file__).resolve().parent.parent / "src/blockquant/runner"


def _local_import_names(fn: ast.FunctionDef) -> set[str]:
    names: set[str] = set()
    for node in fn.body:
        for child in ast.walk(node):
            if isinstance(child, ast.FunctionDef):
                continue
            if isinstance(child, ast.Import):
                for a in child.names:
                    names.add(a.asname or a.name.split(".")[0])
            elif isinstance(child, ast.ImportFrom):
                for a in child.names:
                    names.add(a.asname or a.name)
    return names


def test_no_nested_helper_relies_on_a_late_imported_local_name():
    bad = []
    for py_file in sorted(RUNNER_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text())
        for outer in ast.walk(tree):
            if not isinstance(outer, ast.FunctionDef):
                continue
            outer_imports = _local_import_names(outer)
            if not outer_imports:
                continue
            for node in outer.body:
                for inner in ast.walk(node):
                    if not isinstance(inner, ast.FunctionDef) or inner is outer:
                        continue
                    own = _local_import_names(inner)
                    used = {
                        n.id
                        for n in ast.walk(inner)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                    }
                    # Only flag names imported strictly AFTER the inner def.
                    late = {
                        a.asname or (a.name.split(".")[0] if isinstance(n, ast.Import) else a.name)
                        for n in ast.walk(outer)
                        if isinstance(n, (ast.Import, ast.ImportFrom))
                        and n.lineno > inner.lineno
                        for a in n.names
                    }
                    for name in sorted(used & late - own):
                        bad.append(f"{py_file.name}:{outer.name}.{inner.name} reads late import {name}")
    assert not bad, f"nested helpers read late-imported locals: {bad}"


def test_cards_is_not_shadowed_inside_runner_cli():
    tree = ast.parse((RUNNER_DIR / "cli.py").read_text())
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in ("run_job", "main"):
            for node in ast.walk(fn):
                if isinstance(node, ast.Import):
                    assert all(a.name != "cards" for a in node.names), f"{fn.name} shadows cards"


def test_the_scoping_really_does_raise():
    src = (
        "def main():\n"
        "    def publish():\n"
        "        return cards.name()\n"
        "    out = publish()\n"
        "    import cards\n"
        "    return out\n"
    )
    ns = {}
    exec(compile(src, "<shape>", "exec"), ns)
    with pytest.raises(NameError, match="cards"):
        ns["main"]()
