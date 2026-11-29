#!/usr/bin/env python3
"""Compatibility entrypoint delegating to blockquant.runner.cli."""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent.parent):
    _s = str(_cand)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from blockquant.runner.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
