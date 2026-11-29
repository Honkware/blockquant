"""Render the polished EXL3 model card used for every published quant.

Single source of truth for the card. The local pipeline (``stages.report``)
imports it directly; the RunPod path ships this file to the pod next to
``remote/quant.py``. It depends only on the stdlib plus ``huggingface_hub``
(present in both environments) and deliberately avoids importing the rest of
``blockquant`` so it can run standalone on a pod.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# The card is intentionally facts-only: bit-width, the real measured size, the
# architecture, and the cross-linked Quants table. The weight size already
# tells the reader their VRAM need, so we deliberately do NOT print VRAM/context
# estimates (which would have to guess KV-cache geometry per architecture).


def exl3_variant(bpw) -> str:
    """The bpw as it appears in a repo name: one decimal, more only if they
    carry something.

    4 and 4.00 are both 4.0; an SC target of 4.07 keeps both digits because
    sc_optimize really can land there. Trailing zeros are noise -- every repo
    we have published is one decimal, and "4.00bpw" next to "4.0bpw" reads as
    two different quants.
    """
    s = f"{float(bpw):.6f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def quantized_vision_bits(vision_bits) -> int | None:
    """The tower bits a name should carry, or None when it carries nothing.

    A request says 16 to mean "copy the tower whole", and the converter records
    no vision_bits at all for that -- two spellings of the same fact. Callers
    got this wrong in both directions (a -V16 that claims a quantized tower it
    does not have, an auto run that drops the -V6 it does), so normalize once
    here instead of at each call site.
    """
    if vision_bits is None:
        return None
    n = int(vision_bits)
    return n if 1 <= n <= 8 else None


def _bits_str(b) -> str:
    """2.5 stays 2.5, 3.0 is 3. MTP bits take the half-integer mul1 rates."""
    f = float(b)
    return str(int(f)) if f.is_integer() else f"{f:g}"


def exl3_repo_slug(base_name: str, variant: str, *, sc: bool = False,
                   sc_lite: bool = False, head_bits: int | None = None,
                   vision_bits: int | None = None, mtp_bits: float | None = None,
                   ngram_bits: int | None = None, hq: int | None = None) -> str:
    """Canonical repo name: ``{model}-exl3-{bpw}bpw``.

    Self-calibrated builds take ``-SC-{bpw}bpw-H{n}``. Head bits is required
    there and has no default on purpose: under SC the recipe chooses it per
    budget (turboderp publishes H3 through H6 for one model), so the name is
    incomplete without it. A plain ``-exl3-{bpw}bpw`` already means bundled
    calibration, and one name must not describe two different artifacts.

    ``-SCT-`` is the trace-only kind: calibrated on the model's own sampled
    output, but no sensitivity measurement and no recipe, so the budgeted
    allocation chose every tensor's bits. It is a different artifact from an
    SC quant of the same bitrate and must not overwrite one.

    ``-V{n}`` is appended when the vision tower was quantized. Its absence
    means the tower was copied at fp16 -- that is how exllamav3 records it
    too, where quantization_config carries vision_bits only when the tower
    was quantized. ``-M{n}``, ``-NG{n}`` and ``-HQ{n}`` follow the same rule:
    present only when the request pinned them, since each changes the weights
    and an unpinned one is just whatever this exllamav3 defaults to.
    """
    if (sc or sc_lite) and head_bits is None:
        raise ValueError("A self-calibrated quant must name its head bits")
    v = exl3_variant(variant)
    if sc:
        core = f"SC-{v}bpw-H{int(head_bits)}"
    elif sc_lite:
        core = f"SCT-{v}bpw-H{int(head_bits)}"
    else:
        core = f"{v}bpw"
    vb = quantized_vision_bits(vision_bits)
    tail = f"-V{vb}" if vb else ""
    if mtp_bits is not None:
        tail += f"-M{_bits_str(mtp_bits)}"
    if ngram_bits:
        tail += f"-NG{int(ngram_bits)}"
    if hq:
        tail += f"-HQ{int(hq)}"
    return f"{base_name}-exl3-{core}{tail}"


def exl3_slug_rx(base_name: str) -> re.Pattern:
    """Matches every shape exl3_repo_slug emits, for one base model.

    Discovery sites used to hand-roll ``-exl3-([0-9.]+)bpw$`` each, which meant
    any name growing a component would quietly match nothing: publish_quant
    would find zero variants and wipe the cross-links out of every card in the
    family. Keep this next to the builder so the two move together.
    """
    return re.compile(
        rf"^{re.escape(base_name)}-exl3-(?:(?P<sc>SC-)|(?P<sct>SCT-))?(?P<variant>[0-9.]+)bpw"
        rf"(?:-H(?P<head_bits>\d+))?(?:-V(?P<vision_bits>\d+))?"
        rf"(?:-M(?P<mtp_bits>[0-9.]+))?(?:-NG(?P<ngram_bits>\d+))?(?:-HQ(?P<hq>\d+))?$"
    )


def parse_exl3_slug(slug: str, base_name: str) -> dict | None:
    """The facts a slug encodes, or None when it is not one of ours."""
    m = exl3_slug_rx(base_name).match(slug)
    if not m:
        return None
    num = lambda g, f=int: f(m.group(g)) if m.group(g) else None
    return {
        "slug": slug,
        "variant": m.group("variant"),
        "sc": bool(m.group("sc")),
        "sc_lite": bool(m.group("sct")),
        "head_bits": num("head_bits"),
        "vision_bits": num("vision_bits"),
        "mtp_bits": num("mtp_bits", float),
        "ngram_bits": num("ngram_bits"),
        "hq": num("hq"),
    }


def exl3_repo_id(owner: str, base_name: str, variant: str, **kw) -> str:
    slug = exl3_repo_slug(base_name, variant, **kw)
    return f"{owner}/{slug}" if owner else slug


def _find_template() -> str:
    """Locate card_template.md across the library layout and the pod layout."""
    here = Path(__file__).resolve().parent
    candidates = []
    env = os.environ.get("BLOCKQUANT_CARD_TEMPLATE")
    if env:
        candidates.append(Path(env))
    candidates.append(here / "card_template.md")  # co-located on the pod
    if len(here.parents) >= 2:
        # Library layout: backend/src/blockquant/cards.py -> backend/templates.
        # Guarded because a shallow path (e.g. /root on a pod) has no parents[1].
        candidates.append(here.parents[1] / "templates" / "card_template.md")
    for path in candidates:
        try:
            if path.is_file():
                return path.read_text(encoding="utf-8")
        except OSError:
            continue
    raise FileNotFoundError(
        "card_template.md not found (set BLOCKQUANT_CARD_TEMPLATE or ship it next to cards.py)"
    )


def pretty_title(model_name: str, override: str | None = None) -> str:
    """Human title for the card heading.

    ``override`` wins when supplied (use it for hand-curated titles). Otherwise
    the bare model name is split on separators into a middot-joined heading,
    e.g. ``Qwen3.6-35B-A3B`` -> ``Qwen3.6 · 35B · A3B``.
    """
    if override:
        return override.strip()
    parts = [p for p in re.split(r"[-_/]+", model_name) if p]
    return " · ".join(parts) if parts else model_name


def _size_tokens(model_name: str) -> str | None:
    """Pull a size descriptor like ``35B-A3B`` or ``7B`` out of the model name."""
    m = re.search(r"(\d+(?:\.\d+)?B(?:-A\d+(?:\.\d+)?B)?)", model_name)
    return m.group(1) if m else None


def _params_b_from_name(model_name: str, default: float = 35.0) -> float:
    """Total parameter count (in billions) from the model name, for size
    estimates. Uses the leading number of the size token (e.g. ``8B-A1B`` -> 8,
    ``35B-A3B`` -> 35, ``0.5B`` -> 0.5). EXL3 size scales with TOTAL params (all
    MoE experts are stored), so the leading figure is the right one. Falls back
    to ``default`` when the name carries no size token."""
    tok = _size_tokens(model_name)
    if not tok:
        return default
    m = re.match(r"(\d+(?:\.\d+)?)B", tok)
    return float(m.group(1)) if m else default


def _arch_family(archs: list) -> str:
    """Architecture family from a HF ``architectures`` entry, dropping the task
    suffix: MistralForCausalLM -> Mistral, Qwen3MoeForCausalLM -> Qwen3Moe,
    Gemma3ForConditionalGeneration -> Gemma3. Empty when the config lists none."""
    if not archs:
        return ""
    a = archs[0]
    return re.sub(r"(For[A-Z]\w*|LMHeadModel|Model)$", "", a) or a


def derive_model_facts(config: dict, model_name: str = "") -> dict:
    """Pull architecture facts out of a HuggingFace ``config.json`` dict."""
    archs = config.get("architectures") or []
    scopes = [config, config.get("text_config") or {}]
    layers = next(
        (s[k] for s in scopes
         for k in ("num_hidden_layers", "n_layer", "num_layers", "n_layers")
         if isinstance(s, dict) and s.get(k)),
        None,
    )
    experts = next(
        (s[k] for s in scopes
         for k in ("num_local_experts", "num_experts", "n_routed_experts")
         if isinstance(s, dict) and s.get(k)),
        None,
    )
    is_moe = bool(experts)

    if is_moe and layers:
        arch_line = (
            f"Mixture&#8209;of&#8209;Experts &nbsp;·&nbsp; {layers} layers "
            f"&times; {experts} experts"
        )
    elif is_moe:
        arch_line = "Mixture&#8209;of&#8209;Experts"
    elif layers:
        arch_line = f"Dense &nbsp;·&nbsp; {layers} layers"
    else:
        arch_line = "Dense"

    kind = "MoE" if is_moe else "Dense"
    # The badge names the architecture family (Mistral, Qwen3Moe, ...); the
    # dense/MoE split already lives in arch_line. Fall back to the split when the
    # config carries no architectures entry.
    size = _size_tokens(model_name)
    badge_label = _arch_family(archs) or kind
    badge_text = f"{badge_label}_{size}" if size else badge_label
    # shields.io: literal hyphens must be doubled.
    arch_badge = badge_text.replace("-", "--")

    extra_tags = ["  - mixture-of-experts"] if is_moe else []
    parallel_line = "`enabled` (MoE expert batching)" if is_moe else "`enabled`"

    return {
        "arch_line": arch_line,
        "arch_badge": arch_badge,
        "cal_source": "exllamav3 bundled mix (`c4`, `code`, `multilingual`, `technical`, `tiny`, `wiki`)",
        "extra_tags": "\n".join(extra_tags),
        "parallel_line": parallel_line,
        "architecture": archs[0] if archs else "",
        "is_moe": is_moe,
        "layers": layers,
        "experts": experts,
    }


def _est_size_gb(bpw: float, n_params_b: float = 35.0) -> float:
    """Coarse pre-publish size estimate when a real size isn't known yet."""
    return n_params_b * bpw / 8.0 + 1.5


def _mode_label(row: dict) -> str:
    """How one row differs from a plain quant at its bitrate."""
    hb = row.get("head_bits")
    kind = "SC" if row.get("sc") else "SCT" if row.get("sc_lite") else None
    mode = f"{kind}&nbsp;H{hb}" if kind and hb else kind or "plain"
    vb = quantized_vision_bits(row.get("vision_bits"))
    if vb:
        mode += f"&nbsp;V{vb}"
    if row.get("mtp_bits") is not None:
        mode += f"&nbsp;M{_bits_str(row['mtp_bits'])}"
    if row.get("ngram_bits"):
        mode += f"&nbsp;NG{int(row['ngram_bits'])}"
    if row.get("hq"):
        mode += f"&nbsp;HQ{int(row['hq'])}"
    return mode


def build_quants_table(rows: list[dict], current_variant: str, n_params_b: float = 35.0,
                       current_repo_id: str | None = None) -> str:
    """Render the Quants table.

    Each row: ``{"variant": str, "size_gb": float|None, "url": str|None}``. ``size_gb`` None means
    not-yet-published (shows an estimate + "queued").
    """
    # Median, not mean. qbench reports both and turboderp's own note is that the
    # mean is dominated by tokens the reference itself is undecided on, where any
    # perturbation is amplified -- the median is what separates quantization
    # damage from that floor.
    has_kl = any(r.get("kl_div") is not None for r in rows)
    # Name the corpus. It was left off while wiki2 was the only one, and the
    # method was recorded in bq_quality.json instead -- fine then, a hazard now:
    # the same quant measures 0.0000435 on its own sampled output and 0.1144 on
    # wikitext-2, and those two numbers must never sit in tables looking
    # comparable. Only shown when every scored row agrees, because a mixed
    # table is the thing to avoid, not to label.
    # On-distribution KL is two to three orders of magnitude below wiki2 -- the
    # noise floor on text the model actually produces is that much lower -- and
    # .4f turned the best result in the table into "0.0000". Pick the format
    # from the smallest value present so one column stays internally consistent.
    _kls = [r["kl_div"] for r in rows if r.get("kl_div") is not None]
    _sci = bool(_kls) and min(_kls) < 1e-3
    _fmt = (lambda v: f"{v:.2e}") if _sci else (lambda v: f"{v:.4f}")
    _methods = {(r.get("kl_method") or "") for r in rows if r.get("kl_div") is not None}
    kl_label = "median&nbsp;KL"
    if len(_methods) == 1:
        _m = next(iter(_methods))
        if "trace" in _m:
            kl_label = "median&nbsp;KL<br><sub>self-sampled</sub>"
        elif "wiki2" in _m:
            kl_label = "median&nbsp;KL<br><sub>wiki2</sub>"
    # Mode only earns a column once a family holds more than one kind. A plain
    # 4.0 and a self-calibrated 4.0 are different weights under the same number,
    # so without it the table would show two rows that look like duplicates.
    # A VL family where every row reads "plain V6" is not more than one kind --
    # that was a whole column restating one fact on every line.
    modes = [_mode_label(r) for r in rows]
    has_mode = any(r.get("sc") or r.get("sc_lite") for r in rows) or len(set(modes)) > 1
    # Head bits and calibration rows are the same down every row and the recipe
    # table below states them for this repo, so the columns only added width.
    header = (
        "| BPW &nbsp; |"
        + (" &nbsp; Mode &nbsp; |" if has_mode else "")
        + " &nbsp; Size &nbsp; |"
        + (f" &nbsp; {kl_label} &nbsp; |" if has_kl else "")
        + " &nbsp; Status |\n"
        "| :---: |"
        + (" :---: |" if has_mode else "")
        + " ---: |"
        + (" :---: |" if has_kl else "")
        + " :--- |"
    )
    body = []
    # Plain before SC at the same bitrate, then by name so the order is stable.
    for row in sorted(rows, key=lambda r: (float(r["variant"]), bool(r.get("sc")),
                                           bool(r.get("sc_lite")), r.get("repo_id") or "")):
        v = row["variant"]
        # Two rows can share a bpw once SC or a quantized tower is in play, so
        # the repo id decides which one is this card when callers supply it.
        is_current = (row.get("repo_id") == current_repo_id
                      if current_repo_id and row.get("repo_id")
                      else v == current_variant)
        if row.get("size_gb") is not None:
            size_str = f"{row['size_gb']:.1f}&nbsp;GB"
            status = (
                "<kbd>this repo</kbd>"
                if is_current
                else f"[link]({row['url']})"
            )
        else:
            size_str = f"<i>~{_est_size_gb(float(v), n_params_b):.0f}&nbsp;GB</i>"
            status = "<kbd>this repo</kbd>" if is_current else "<sub>queued</sub>"
        if is_current:
            size_str = f"**{size_str}**"
        bpw_cell = f"**{v}**" if is_current else v
        mode_cell = ""
        if has_mode:
            mode = _mode_label(row)
            mode_cell = f" **{mode}** |" if is_current else f" {mode} |"
        kl_cell = ""
        if has_kl:
            kl = row.get("kl_div")
            kl_str = _fmt(kl) if kl is not None else "&mdash;"
            if is_current and kl is not None:
                kl_str = f"**{kl_str}**"
            kl_cell = f" {kl_str} |"
        body.append(f"| {bpw_cell} |{mode_cell} {size_str} |{kl_cell} {status} |")
    # No footnote: the column speaks for itself. How the number was measured
    # lives in each quant's bq_quality.json (kl_method), which is where a reader
    # who cares about the corpus should be looking anyway.
    return header + "\n" + "\n".join(body)


def _cal_source(bundled: str, *, sc: bool, sc_lite: bool, donor_repo: str | None,
                hq: int | None) -> str:
    """What the quant was calibrated on, which is not the bundled mix for SC.

    Every SC card said "exllamav3 bundled mix" here, because this row came off
    the model config and never knew how the quant was built. An SC quant is
    calibrated on the model's own sampled output, and that is the whole claim.
    """
    if not (sc or sc_lite):
        return bundled
    src = (f"self-sampled: the model's own output, generated through "
           f"[`{donor_repo}`](https://huggingface.co/{donor_repo})" if donor_repo
           else "self-sampled: the model's own output")
    if sc:
        return src + "; per-tensor bitrates from a sensitivity measurement (`sc_measure` + `sc_optimize`)"
    return (src + "; no sensitivity measurement, bitrates from the budgeted allocation"
            + (f" with `-hq {int(hq)}`" if hq else ""))


_KIND_STYLE = {"plain": ("#6b8a76", "plain"), "sc": ("#c63010", "SC"),
               "sct": ("#c9a227", "SCT")}


def build_kl_svg(rows: list[dict], current_repo_id: str | None = None) -> str | None:
    """Median KL against bpw for the family, as a standalone SVG, or None.

    Asked for in #quant-bot ("there should also be a script to produce the KLD
    graphs") and done by ezexl3. Drawn here rather than with qbench's plot.py,
    which would put matplotlib, pandas and seaborn on the pod for one chart.
    Only drawn when two or more quants were scored on one corpus: the same quant
    measures three orders of magnitude apart on its own output and on wiki2, and
    a chart mixing them is the thing the table already refuses to do.
    """
    import math
    pts = [r for r in rows if (r.get("kl_div") or 0) > 0]
    methods = {r.get("kl_method") or "" for r in pts}
    if len(pts) < 2 or len(methods) != 1:
        return None
    corpus = ("self-sampled" if "trace" in next(iter(methods))
              else "wiki2" if "wiki2" in next(iter(methods)) else "")
    W, H, L, R, T, B = 640, 300, 64, 20, 34, 44
    xs = [float(r["variant"]) for r in pts]
    ys = [math.log10(r["kl_div"]) for r in pts]
    x0, x1 = math.floor(min(xs) * 2) / 2, math.ceil(max(xs) * 2) / 2
    if x1 - x0 < 1:
        x1 = x0 + 1
    y0, y1 = math.floor(min(ys)), math.ceil(max(ys))
    if y1 == y0:
        y1 = y0 + 1
    px = lambda x: L + (x - x0) / (x1 - x0) * (W - L - R)
    py = lambda y: T + (y1 - y) / (y1 - y0) * (H - T - B)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           'font-family="ui-monospace,Menlo,monospace" font-size="11">',
           f'<rect width="{W}" height="{H}" rx="6" fill="#14120e"/>',
           f'<text x="{L}" y="20" fill="#d8d2c4" font-size="12">median KL vs fp16'
           + (f" · {corpus}" if corpus else "") + " (log)</text>"]
    for e in range(y0, y1 + 1):
        y = py(e)
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="#2a2620"/>')
        out.append(f'<text x="{L - 8}" y="{y + 4:.1f}" fill="#8f8879" text-anchor="end">1e{e}</text>')
    step = 0.5 if x1 - x0 <= 3 else 1.0
    x = x0
    while x <= x1 + 1e-9:
        out.append(f'<text x="{px(x):.1f}" y="{H - B + 18}" fill="#8f8879" text-anchor="middle">{x:g}</text>')
        x += step
    out.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 8}" fill="#8f8879" text-anchor="middle">bpw</text>')
    kind = lambda r: "sc" if r.get("sc") else "sct" if r.get("sc_lite") else "plain"
    present = []
    for k, (colour, _) in _KIND_STYLE.items():
        series = sorted((r for r in pts if kind(r) == k), key=lambda r: float(r["variant"]))
        if not series:
            continue
        present.append(k)
        line = " ".join(f"{px(float(r['variant'])):.1f},{py(math.log10(r['kl_div'])):.1f}" for r in series)
        if len(series) > 1:
            out.append(f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for r in series:
            cx, cy = px(float(r["variant"])), py(math.log10(r["kl_div"]))
            if current_repo_id and r.get("repo_id") == current_repo_id:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="none" stroke="#d8d2c4" stroke-width="1.5"/>')
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{colour}"/>')
    if len(present) > 1:
        lx = W - R - 70 * len(present)
        for i, k in enumerate(present):
            colour, label = _KIND_STYLE[k]
            out.append(f'<circle cx="{lx + i * 70 + 6}" cy="16" r="4" fill="{colour}"/>')
            out.append(f'<text x="{lx + i * 70 + 14}" y="20" fill="#d8d2c4">{label}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _render(template: str, ctx: dict) -> str:
    out = template
    for key, value in ctx.items():
        out = out.replace("{{" + key + "}}", str(value))
    return out


def render_exl3_card(
    *,
    base_repo: str,
    repo_id: str,
    variant: str,
    head_bits: int | None,
    vision_bits: int | None = None,
    cal_rows: int,
    size_gb: float | None,
    model_config: dict,
    quant_rows: list[dict],
    collection_url: str,
    license_id: str = "other",
    quantized_by: str,
    codebook: str = "mul1",
    title_override: str | None = None,
    sc: bool = False,
    sc_lite: bool = False,
    donor_repo: str | None = None,
    mtp_bits: float | None = None,
    ngram_bits: int | None = None,
    hq: int | None = None,
    drafter_repo: str | None = None,
) -> str:
    """Render the full polished card for one EXL3 variant."""
    base_name = base_repo.split("/")[-1]
    facts = derive_model_facts(model_config, base_name)
    n_params_b = _params_b_from_name(base_name)
    weights_gb = size_gb if size_gb is not None else _est_size_gb(float(variant), n_params_b)
    size_str = f"{weights_gb:.1f}"

    ctx = {
        "LICENSE": license_id or "other",
        "BASE_REPO": base_repo,
        "BASE_BADGE": base_repo.replace("/", "%2F").replace("-", "--"),
        "QUANTIZED_BY": quantized_by,
        "EXTRA_TAGS": facts["extra_tags"],
        "TITLE": pretty_title(base_name, title_override),
        "ARCH_LINE": facts["arch_line"],
        "ARCH_BADGE": facts["arch_badge"],
        "CAL_SOURCE": _cal_source(facts["cal_source"], sc=sc, sc_lite=sc_lite,
                                  donor_repo=donor_repo, hq=hq),
        "PARALLEL_LINE": facts["parallel_line"],
        "BPW": variant,
        "SIZE_GB": size_str,
        "SIZE_GB_BADGE": size_str,
        # Callers read this off the quant's own config.json. None only happens
        # when that read failed, and a card saying "None" is worse than one
        # that omits a number it does not have.
        "HEAD_BITS": str(head_bits) if head_bits is not None else "unrecorded",
        # Absent means the tower was copied at fp16, which is the common case and
        # not worth a row. exllamav3 records vision_bits only when it quantized
        # the tower, so presence is the whole signal. The rest are rows only
        # when pinned, for the same reason the name carries them only then.
        "EXTRA_ROWS": "".join([
            f"\n| Vision tower | `{int(vision_bits)}` bits |" if vision_bits else "",
            f"\n| MTP head | `{_bits_str(mtp_bits)}` bits |" if mtp_bits is not None else "",
            f"\n| N-gram tables | `{int(ngram_bits)}` bits |" if ngram_bits else "",
            f"\n| Promoted layers | `-hq {int(hq)}` |" if hq else "",
            (f"\n| Drafter | [`{drafter_repo}`](https://huggingface.co/{drafter_repo}) |"
             if drafter_repo else ""),
        ]),
        "CAL_ROWS": str(cal_rows),
        "CODEBOOK": (codebook or "mcg").lower(),
        "REPO_ID": repo_id,
        "SHORT_NAME": repo_id.split("/")[-1],
        "QUANTS_TABLE": build_quants_table(quant_rows, variant, n_params_b,
                                           current_repo_id=repo_id),
        # The file itself goes up beside README.md; see build_kl_svg.
        "KL_CHART": ("\n\n![median KL against bpw](kl.svg)"
                     if build_kl_svg(quant_rows, repo_id) else ""),
        "COLLECTION_URL": collection_url,
    }
    return _render(_find_template(), ctx)


# --- HuggingFace helpers (network; imported lazily so the renderer stays pure) ---

def fetch_license(base_repo: str, token: str | None = None) -> str:
    """Best-effort license id from the base model's card metadata."""
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=token).model_info(base_repo)
        return (info.card_data or {}).get("license") or "other"
    except Exception:
        return "other"


def collection_url(slug: str) -> str:
    return f"https://huggingface.co/collections/{slug}" if slug else ""


def create_model_collection(*, owner: str, base_name: str, token: str) -> str:
    """Create-or-reuse the per-model EXL3 collection. Returns its slug, or "".

    Do this once, before fanning out parallel jobs. Creating is the part that
    races when many pods start at once; adding (below) is safe to do
    concurrently, so parallel jobs only ever add.
    """
    try:
        from huggingface_hub import create_collection

        coll = create_collection(
            title=f"{base_name} EXL3",
            namespace=owner,
            description=f"EXL3 quants of {base_name}, produced by BlockQuant.",
            exists_ok=True,
            token=token,
        )
        return coll.slug
    except Exception:
        return ""


def add_to_collection(slug: str, repo_id: str, token: str) -> None:
    """Add a repo to an existing collection. Idempotent and concurrency-safe."""
    if not slug:
        return
    try:
        from huggingface_hub import add_collection_item

        add_collection_item(
            collection_slug=slug, item_id=repo_id, item_type="model",
            token=token, exists_ok=True,
        )
    except Exception:
        pass


def collection_url_for(*, owner: str, base_name: str, token: str) -> str:
    """The model's collection URL, creating the collection if it is not there.

    Adds nothing to it. The card needs a URL at render time and the callers that
    only want one were calling ensure_collection with no item_repo_ids, which
    reads as though it files the repos and does not.
    """
    return ensure_collection(owner=owner, base_name=base_name, token=token)


def ensure_collection(
    *, owner: str, base_name: str, token: str, item_repo_ids: list[str] | None = None
) -> str:
    """Create-or-reuse the collection and add repos. Returns the URL, or the
    owner's page on failure.

    For a single run that owns every variant. Parallel runs should instead
    create the collection once with create_model_collection() and have each
    job add itself with add_to_collection(), to avoid the create race.
    """
    slug = create_model_collection(owner=owner, base_name=base_name, token=token)
    if not slug:
        return f"https://huggingface.co/{owner}"
    for repo_id in item_repo_ids or []:
        add_to_collection(slug, repo_id, token)
    return collection_url(slug)
