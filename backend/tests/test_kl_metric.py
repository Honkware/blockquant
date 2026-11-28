"""What the KL number on a card is measured on."""
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blockquant import cards  # noqa: E402
from blockquant.runner.eval_kl import _kl_div_eval, _kl_kernel_usable  # noqa: E402

SELFCAL = ROOT / "src" / "blockquant" / "selfcal"


def test_the_eval_asks_qbench_for_wiki2_at_its_own_geometry():
    src = inspect.getsource(_kl_div_eval)
    sig = inspect.signature(_kl_div_eval)
    assert '"source": "wiki2"' in src
    assert sig.parameters["rows"].default == 10
    assert sig.parameters["seq_len"].default == 2048


def test_the_eval_split_is_not_the_calibration_set():
    spec = (SELFCAL / "eval" / "qbench" / "data.py").read_text()
    block = spec[spec.index('"wiki2"'):spec.index('"wikitext2"')]
    assert '"wikitext-2-raw-v1"' in block
    assert '"split": "test"' in block


def test_the_kl_kernel_is_probed_out_of_process():
    probe = inspect.getsource(_kl_kernel_usable)
    assert "subprocess.run" in probe
    assert "returncode" in probe


def test_the_card_quotes_the_median_not_the_mean():
    cli_src = (ROOT / "src/blockquant/runner/cli.py").read_text()
    assert 'kl = stats["kld_median"]' in cli_src
    assert 'rec["kl_stats"] = stats' in cli_src


def _rows(method):
    return [{"variant": "5.0", "head_bits": 8, "cal_rows": 250, "size_gb": 17.6,
             "url": "https://x", "kl_div": 0.014, "kl_method": method}]


def test_the_table_carries_the_kl_column_and_no_footnote():
    table = cards.build_quants_table(_rows("openwebtext \u00b7 8\u00d78192 \u00b7 formatted"), "5.0")
    assert "0.0140" in table
    assert "<sub>" not in table
    assert "openwebtext" not in table
    assert "wikitext" not in table.lower()


def test_an_old_row_with_no_method_still_renders():
    assert "0.0140" in cards.build_quants_table(_rows(None), "5.0")


def test_a_run_with_no_kl_at_all_drops_the_column():
    rows = _rows(None)
    rows[0].pop("kl_div")
    table = cards.build_quants_table(rows, "5.0")
    assert "KL" not in table
