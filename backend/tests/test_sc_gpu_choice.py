"""Which card an SC job lands on, and which it must never land on.

The price cap and the candidate ordering have to agree. _recommend_max_price
floors SC at $1.30 because a slow card costs more in hours than a fast one
costs per hour -- but the ordering did not know about SC, so a small model
still took the cheapest card and the raised cap bought nothing. The first real
SC job ran on a $0.50 3090 for that reason.

Blackwell was excluded twice for having no sm_120 kernels under torch 2.6. The
image has been torch 2.8/cu129 with 12.0 in TORCH_CUDA_ARCH_LIST since before
the second time, and an RTX PRO 6000 Blackwell converted a 27B two days before
it for less than half what an A100 cost. Only sm_100 (B200/B300) is missing.

The order was by price, descending for big work. It is by price over measured
conversion speed now, because the dearest allowed card was an A100, which
converts at about a 3090's rate.
"""
from pathlib import Path

import pytest

from blockquant import planner

ROOT = Path(__file__).resolve().parent.parent


# Real RunPod GPU ids. The Ada ones are the trap: an "RTX 5000"/"RTX 6000"
# substring rule would drop perfectly good cards we rely on.
@pytest.mark.parametrize("gid", ["NVIDIA B200", "NVIDIA B300 SXM6 AC"])
def test_datacenter_blackwell_is_refused(gid):
    assert planner.is_excluded_gpu(gid)


@pytest.mark.parametrize("gid", [
    "NVIDIA GeForce RTX 5090",
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "NVIDIA RTX PRO 4500 Blackwell",
])
def test_sm120_blackwell_is_a_candidate(gid):
    assert not planner.is_excluded_gpu(gid)


def test_the_image_still_ships_what_that_assumes():
    df = (ROOT.parent / "docker/Dockerfile.runpod").read_text()
    url = df.split("EXLLAMAV3_WHEEL=")[1].split("\n")[0]
    assert url.startswith((
        "https://github.com/turboderp-org/exllamav3/releases/download/",
        "https://github.com/Honkware/blockquant/releases/download/",
    ))
    assert "cu128" in url and "cp312" in url


@pytest.mark.parametrize("gid", [
    "NVIDIA RTX 5000 Ada Generation",
    "NVIDIA RTX 6000 Ada Generation",
    "NVIDIA A100-SXM4-40GB",
    "NVIDIA GeForce RTX 4090",
    "NVIDIA L40S",
])
def test_working_cards_are_kept(gid):
    assert not planner.is_excluded_gpu(gid), f"{gid} runs fine and must stay a candidate"


def test_sc_raises_the_cap_on_a_small_model():
    assert planner.recommend_max_price_per_gpu(3.6) == 1.00
    assert planner.recommend_max_price_per_gpu(3.6, sc=True) == 1.25


def _ranked(monkeypatch, cards, min_vram=24):
    prices = {g: p for g, _, p in cards}
    monkeypatch.setattr(planner.catalog, "static_price", lambda g: prices.get(g, 99.0))
    payload = [{"id": g, "memoryInGb": m} for g, m, _ in cards]
    return [g["id"] for g in planner.rank_cards(payload, min_vram)]


def test_the_cheapest_card_per_job_goes_first(monkeypatch):
    cards = [("NVIDIA GeForce RTX 3090", 24, 0.46),
             ("NVIDIA A100-SXM4-80GB", 80, 1.89),
             ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 96, 2.49)]
    order = _ranked(monkeypatch, cards)
    assert order[0] == "NVIDIA GeForce RTX 3090"
    assert order.index("NVIDIA RTX PRO 6000 Blackwell Server Edition") < order.index("NVIDIA A100-SXM4-80GB")


def test_a_card_nobody_has_timed_is_not_preferred_on_a_guess():
    assert planner.convert_speed("NVIDIA Some Future Card") == 1.0


def test_a_big_plain_job_keeps_its_kl_number():
    assert planner.kl_min_vram(55.6, 24) > 48
    assert planner.kl_min_vram(55.6, 24) <= 80
    assert planner.kl_min_vram(16.4, 24) == 24
    assert planner.kl_min_vram(55.6, 24, gpu_count=2) <= 48
    assert planner.kl_min_vram(400, 24) == 24


HIGH_VRAM = {
    "NVIDIA A100-SXM4-40GB": 1.29,
    "NVIDIA A100 80GB PCIe": 1.64,
    "NVIDIA A100-SXM4-80GB": 1.89,
    "NVIDIA H100 80GB HBM3": 1.99,
    "NVIDIA H200 NVL": 2.00,
}


def test_a_big_sc_job_can_reach_an_h100_or_h200():
    cap = planner.recommend_max_price_per_gpu(51.75, sc=True)
    reachable = {g for g, p in HIGH_VRAM.items() if p <= cap}
    assert "NVIDIA H100 80GB HBM3" in reachable
    assert "NVIDIA H200 NVL" in reachable


def test_a_big_model_reaches_the_secure_blackwell():
    for sc in (False, True):
        cap = planner.recommend_max_price_per_gpu(51.75, sc=sc)
        assert cap >= 2.49


def test_a_small_sc_job_stays_on_the_cheap_tier():
    for gb in (1.63, 15.3, 20):
        assert planner.recommend_max_price_per_gpu(gb, sc=True) == 1.25


def test_sc_never_gets_less_card_than_the_same_model_plain():
    for gb in (0, 1.63, 15.3, 30, 51.75, 72, 150):
        assert planner.recommend_max_price_per_gpu(gb, sc=True) >= planner.recommend_max_price_per_gpu(gb)


def test_an_unknown_size_does_not_reach_for_the_top():
    assert planner.recommend_max_price_per_gpu(None, sc=True) <= 1.50


def test_a_big_sc_job_will_not_settle_for_a_card_it_does_not_fit_in():
    assert planner.sc_min_vram(120.0, 24) > 40
    assert planner.sc_min_vram(120.0, 24) <= 80


def test_the_floor_leaves_small_jobs_alone():
    for gb in (1.63, 15.3):
        assert planner.sc_min_vram(gb, 24) == 24


def test_the_floor_only_ever_rises():
    for gb in (0, 1.63, 51.75, 140):
        assert planner.sc_min_vram(gb, 24) >= 24
    assert planner.sc_min_vram(51.75, 96) == 96


def test_an_unknown_size_does_not_invent_a_floor():
    assert planner.sc_min_vram(None, 24) == 24
    assert planner.sc_min_vram(0, 24) == 24


def test_it_leaves_headroom_above_the_donor_weights():
    donor_gb = 51.75 * (planner.DEFAULT_DONOR_BPW / 16.0)
    assert planner.sc_min_vram(51.75, 24) > donor_gb
