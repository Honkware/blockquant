#!/usr/bin/env python3
"""Compatibility shim re-exporting blockquant.runner.catbench."""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent.parent):
    _s = str(_cand)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from blockquant.runner.catbench import (  # noqa: E402,F401
    CACHE_TOKENS,
    END_MARKERS,
    FENCE_RE,
    MAX_NEW_PY,
    MAX_NEW_SVG,
    MODEL_DIR,
    OPEN_FENCE_RE,
    PROMPT_PY,
    PROMPT_SVG,
    SBX_CPU_S,
    SBX_FSIZE_BYTES,
    SBX_MEM_BYTES,
    SBX_NPROC,
    SBX_TIMEOUT_S,
    SVG_RE,
    Exl3Runner,
    HFRunner,
    _chat_wrap,
    _ensure_matplotlib,
    _hf_tokenizer,
    _parses,
    _pkg_version,
    _thinking_open,
    _trim,
    _unshare_works,
    _vision_preprocessor_shim,
    _why_nothing,
    download,
    emit_result,
    extract_python,
    extract_svg,
    load_model,
    main,
    quant_method,
    resolve_model_dir,
    run_catbench,
    run_untrusted_python,
)

if __name__ == "__main__":
    sys.exit(main())
