"""max_price is a ceiling on the whole pod, not on one card."""
import pytest

from blockquant.planner import pod_price_cap, recommend_max_price_per_gpu


def test_auto_cap_unchanged_for_a_single_gpu():
    for base_gb in (None, 17.0, 40.0, 72.0, 200.0):
        assert pod_price_cap(None, base_gb, 1) == recommend_max_price_per_gpu(base_gb)


def test_auto_cap_scales_with_the_card_count():
    """A 4-GPU pod bills 4x, so an auto cap must scale with gpu_count."""
    expected = round(4 * recommend_max_price_per_gpu(72.0), 4)
    assert pod_price_cap(None, 72.0, 4) == pytest.approx(expected)


def test_a_pinned_cap_already_names_the_pod():
    """A positive explicit cap is per-pod, not multiplied by gpu_count."""
    assert pod_price_cap(2.50, 72.0, 8) == pytest.approx(2.50)
    assert pod_price_cap(0, 72.0, 8) == recommend_max_price_per_gpu(72.0) * 8
