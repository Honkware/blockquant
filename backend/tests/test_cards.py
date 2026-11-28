"""Tests for the shared EXL3 card renderer."""
import re
import sys
import types

import pytest

from blockquant import cards


def _fake_hf(monkeypatch, **attrs):
    mod = types.ModuleType("huggingface_hub")
    for name, value in attrs.items():
        setattr(mod, name, value)
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    return mod


def test_create_model_collection_returns_slug(monkeypatch):
    class Coll:
        slug = "owner/qwen3-8b-exl3-abc123"

    _fake_hf(monkeypatch, create_collection=lambda **kw: Coll())
    slug = cards.create_model_collection(owner="owner", base_name="Qwen3-8B", token="t")
    assert slug == "owner/qwen3-8b-exl3-abc123"


def test_add_to_collection_is_called(monkeypatch):
    calls = []
    _fake_hf(monkeypatch, add_collection_item=lambda **kw: calls.append(kw))
    cards.add_to_collection("owner/qwen3-8b-abc", "owner/Qwen3-8B-exl3-4.5bpw", "t")
    assert calls and calls[0]["collection_slug"] == "owner/qwen3-8b-abc"
    assert calls[0]["item_id"] == "owner/Qwen3-8B-exl3-4.5bpw"


def test_add_to_collection_noop_without_slug(monkeypatch):
    calls = []
    _fake_hf(monkeypatch, add_collection_item=lambda **kw: calls.append(kw))
    cards.add_to_collection("", "owner/whatever", "t")
    assert calls == []


def test_collection_url():
    assert cards.collection_url("owner/x").endswith("/collections/owner/x")
    assert cards.collection_url("") == ""


def test_pretty_title_override_wins():
    assert cards.pretty_title("Qwen3-8B-Instruct", "Custom · Title") == "Custom · Title"


def test_pretty_title_splits_on_separators():
    assert cards.pretty_title("Qwen3.6-35B-A3B") == "Qwen3.6 · 35B · A3B"


def test_derive_facts_moe():
    facts = cards.derive_model_facts(
        {"architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 40,
         "num_experts": 256},
        "Huihui-Qwen3.6-35B-A3B-abliterated",
    )
    assert facts["is_moe"] is True
    assert "40 layers" in facts["arch_line"]
    assert "256 experts" in facts["arch_line"]
    # The badge names the architecture family; dense/MoE lives in arch_line.
    assert facts["arch_badge"] == "Qwen3Moe_35B--A3B"  # shields.io doubles hyphens
    assert "mixture-of-experts" in facts["extra_tags"]
    assert "MoE expert batching" in facts["parallel_line"]


def test_derive_facts_dense():
    facts = cards.derive_model_facts(
        {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 32},
        "Llama-3.1-8B-Instruct",
    )
    assert facts["is_moe"] is False
    assert facts["arch_line"] == "Dense &nbsp;·&nbsp; 32 layers"
    assert facts["arch_badge"] == "Llama_8B"
    assert facts["extra_tags"] == ""


def test_quants_table_marks_current_and_queued():
    rows = [
        {"variant": "4.5", "head_bits": 8, "cal_rows": 250, "size_gb": 21.6,
         "url": "https://huggingface.co/x/y-exl3-4.5bpw"},
        {"variant": "4.0", "head_bits": 8, "cal_rows": 128, "size_gb": None,
         "url": None},
    ]
    table = cards.build_quants_table(rows, current_variant="4.5")
    # rows are bpw-sorted
    assert table.index("| 4.0 ") < table.index("**4.5**")
    assert "<kbd>this repo</kbd>" in table
    assert "<sub>queued</sub>" in table


def test_render_leaves_no_placeholders():
    card = cards.render_exl3_card(
        base_repo="huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated",
        repo_id="blockblockblock/Huihui-Qwen3.6-35B-A3B-abliterated-exl3-4.5bpw",
        variant="4.5",
        head_bits=8,
        cal_rows=250,
        size_gb=21.6,
        model_config={"architectures": ["Qwen3MoeForCausalLM"],
                      "num_hidden_layers": 40, "num_experts": 256},
        quant_rows=[{"variant": "4.5", "head_bits": 8, "cal_rows": 250,
                     "size_gb": 21.6, "url": None}],
        collection_url="https://huggingface.co/collections/blockblockblock/abc",
        license_id="apache-2.0",
        quantized_by="blockblockblock",
    )
    assert not re.search(r"\{\{[A-Z_]+\}\}", card), "unfilled placeholder left in card"
    assert "# Huihui · Qwen3.6 · 35B · A3B · abliterated" in card
    assert "license: apache-2.0" in card
    assert "bits_per_weight: 4.5" in card
    assert "blockblockblock/abc" in card
    assert "21.6&nbsp;GB" in card


def test_card_states_the_codebook():
    card = cards.render_exl3_card(
        base_repo="org/Model-8B",
        repo_id="blockblockblock/Model-8B-exl3-4.0bpw",
        variant="4.0",
        head_bits=8,
        cal_rows=250,
        size_gb=5.5,
        model_config={"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 32},
        quant_rows=[{"variant": "4.0", "head_bits": 8, "cal_rows": 250,
                     "size_gb": 5.5, "url": None}],
        collection_url="https://huggingface.co/collections/blockblockblock/abc",
        quantized_by="blockblockblock",
        codebook="mul1",
    )
    assert not re.search(r"\{\{[A-Z_]+\}\}", card), "unfilled placeholder left in card"
    assert "| Codebook | `mul1` |" in card
    assert "badge/codebook-mul1-" in card

def test_slug_shapes():
    assert cards.exl3_repo_slug("Qwen3.8-27B", "4.0") == "Qwen3.8-27B-exl3-4.0bpw"
    assert cards.exl3_repo_slug("Qwen3.8-27B", "4.0", vision_bits=6) == \
        "Qwen3.8-27B-exl3-4.0bpw-V6"
    assert cards.exl3_repo_slug("Qwen3.8-27B", "4.00", sc=True, head_bits=5) == \
        "Qwen3.8-27B-exl3-SC-4.0bpw-H5"
    assert cards.exl3_repo_slug("Qwen3.8-27B", "4.07", sc=True, head_bits=5, vision_bits=6) == \
        "Qwen3.8-27B-exl3-SC-4.07bpw-H5-V6"


def test_sc_slug_demands_head_bits():
    """Under SC the recipe picks head bits per budget, so the name is
    incomplete without it and there is nothing sensible to default to."""
    with pytest.raises(ValueError):
        cards.exl3_repo_slug("M", "4.00", sc=True)


def test_slug_round_trips():
    for kw in ({}, {"vision_bits": 6}, {"sc": True, "head_bits": 5},
               {"sc": True, "head_bits": 3, "vision_bits": 3}):
        slug = cards.exl3_repo_slug("Qwen3.8-27B", "4.07", **kw)
        got = cards.parse_exl3_slug(slug, "Qwen3.8-27B")
        assert got["variant"] == "4.07"
        assert got["sc"] is kw.get("sc", False)
        assert got["head_bits"] == kw.get("head_bits")
        assert got["vision_bits"] == kw.get("vision_bits")


def test_slug_rx_scoped_to_its_base():
    """Discovery lists a whole org, so the pattern has to reject another
    model's quants and anything that merely looks like one."""
    for bad in ("OtherModel-exl3-4.0bpw", "Qwen3.8-27B-exl3-4.0bpw-extra",
                "Qwen3.8-27B-exl3-4.0", "Qwen3.8-27B-4.0bpw"):
        assert cards.parse_exl3_slug(bad, "Qwen3.8-27B") is None


def test_two_repos_at_one_bpw_stay_distinct():
    """A vision-quantized build sits beside the plain one at the same bpw.
    Rebuilding a repo name from the bpw alone would collapse them."""
    plain = cards.exl3_repo_slug("M", "4.0")
    vis = cards.exl3_repo_slug("M", "4.0", vision_bits=6)
    assert plain != vis
    assert cards.parse_exl3_slug(plain, "M")["vision_bits"] is None
    assert cards.parse_exl3_slug(vis, "M")["vision_bits"] == 6


def test_variant_keeps_one_decimal_unless_more_says_something():
    """4 and 4.00 are the same quant and must produce the same name; an SC
    target really can land on 4.07, so those digits stay."""
    for inp in (4, "4", "4.0", "4.00"):
        assert cards.exl3_variant(inp) == "4.0"
    assert cards.exl3_variant("4.50") == "4.5"
    assert cards.exl3_variant("4.05") == "4.05"
    assert cards.exl3_variant("3.14") == "3.14"
    assert cards.exl3_repo_slug("M", "4.00") == cards.exl3_repo_slug("M", 4)


def _row(variant, repo_id, **kw):
    return dict({"variant": variant, "repo_id": repo_id, "size_gb": 15.0,
                 "url": "https://x", "kl_div": 0.02, "head_bits": 6}, **kw)


def test_mode_column_stays_away_from_a_plain_family():
    """A family with nothing but plain quants must render exactly as before."""
    rows = [_row("3.0", "o/m-exl3-3.0bpw"), _row("4.0", "o/m-exl3-4.0bpw")]
    assert "Mode" not in cards.build_quants_table(rows, "4.0")


def test_two_rows_at_one_bpw_are_told_apart():
    """Once SC or a quantized tower is in play a bpw no longer identifies a row,
    so the repo id decides which one is bolded as this card."""
    rows = [
        _row("4.0", "o/m-exl3-4.0bpw"),
        _row("4.0", "o/m-exl3-SC-4.0bpw-H5-V6", sc=True, head_bits=5, vision_bits=6),
    ]
    t = cards.build_quants_table(rows, "4.0", current_repo_id="o/m-exl3-SC-4.0bpw-H5-V6")
    assert "Mode" in t
    assert "**SC&nbsp;H5&nbsp;V6**" in t
    # exactly one row claims to be this repo
    assert t.count("<kbd>this repo</kbd>") == 1
    assert "| plain |" in t


def test_vision_row_only_when_the_tower_was_quantized(monkeypatch):
    kw = dict(base_repo="Q/M", variant="4.0", cal_rows=250, size_gb=15.0,
              model_config={"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 64},
              collection_url="https://c", license_id="mit", quantized_by="o",
              codebook="mul1", head_bits=6)
    rows = [_row("4.0", "o/m-exl3-4.0bpw")]
    plain = cards.render_exl3_card(repo_id="o/m-exl3-4.0bpw", quant_rows=rows, **kw)
    assert "Vision tower" not in plain
    withv = cards.render_exl3_card(repo_id="o/m-exl3-4.0bpw-V6", vision_bits=6,
                                   quant_rows=rows, **kw)
    assert "| Vision tower | `6` bits |" in withv
    assert not re.search(r"\{\{[A-Z_]+\}\}", withv)

