"""
Tests for v6.9: Dry-day discount cap (DRY_DAY_CUT_MAX = $6).

Background
----------
Prior to v6.9, `_calculate_revenue_max_price` applied an unbounded $1/day
discount for every day beyond DRY_DAYS_ALLOWED (7) without a sale.  In
Poisson-thin markets (expected arrival rate ≈ 0.3 buyers/day) a streak of
10+ consecutive dry days is statistically routine — NOT a signal of wrong
pricing.  The old code would trap the agent at the $18 floor even when the
true revenue-maximising price was $30-$40.

v6.9 caps the total reduction at DRY_DAY_CUT_MAX = $6, so the price at most
falls $6 below the fitted revenue-max, then holds.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import duopoly  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fresh_state(seats: int = 100):
    """Return a freshly initialised state with a fitted theta."""
    state = duopoly._initialize_or_get_state(None, 1)
    # theta for a mid-range market: base rate 0.30/day, own-price elasticity,
    # rival-price elasticity, intercept  → revenue-max around $33-$36
    theta = [float(np.log(0.30)), float(np.log(60.0)), float(np.log(0.15)), 0.5]
    state.update(
        logit_theta=theta,
        logit_fitted=True,
        last_season_seen=1,
        seats_left_now=seats,
        period_now=1,
    )
    return state


def _run_zero_demand_season(n_days: int = 100, seats: int = 100):
    """
    Simulate a season where ZERO seats sell on every day, returning the
    list of prices posted each day.
    """
    state = _fresh_state(seats)
    prices = []
    demand_hist = []

    for t in range(1, n_days + 1):
        # Build price history arrays (both rows identical — rival matches us)
        if t > 1:
            prev = np.array(prices, dtype=float)
            pr_hist = np.array([prev, prev])
            d_hist  = np.array(demand_hist, dtype=int)
        else:
            pr_hist = None
            d_hist  = None

        price, state = duopoly.p(1, t, pr_hist, d_hist, True, state)
        prices.append(float(price))
        demand_hist.append(0)   # zero demand — every day is a dry day

    return prices


# ---------------------------------------------------------------------------
# constants sanity checks
# ---------------------------------------------------------------------------

def test_dry_day_cut_max_constant_exists():
    assert hasattr(duopoly, "DRY_DAY_CUT_MAX"), "DRY_DAY_CUT_MAX constant missing from duopoly"


def test_dry_day_cut_max_value():
    assert duopoly.DRY_DAY_CUT_MAX == pytest.approx(6.0), (
        f"Expected DRY_DAY_CUT_MAX=6.0, got {duopoly.DRY_DAY_CUT_MAX}"
    )


def test_dry_day_cut_rate():
    assert duopoly.DRY_DAY_CUT == pytest.approx(1.0)


def test_dry_days_allowed():
    assert duopoly.DRY_DAYS_ALLOWED == 7


# ---------------------------------------------------------------------------
# price floor tests (zero-demand season)
# ---------------------------------------------------------------------------

def test_price_never_below_unconstrained_floor():
    """Price never below the market's floor: $18, or $5 once the fitted willingness to pay is below $25 (v7.0)."""
    prices = _run_zero_demand_season(n_days=100)
    assert all(p >= duopoly.LOW_FLOOR for p in prices), f"Price dipped below the low floor: min={min(prices):.2f}"
    assert all(p >= duopoly.UNCONSTRAINED_FLOOR for p in prices[:40]), "Below $18 before the demand model is fitted"


def test_price_capped_at_most_6_below_initial():
    """
    After the allowed grace period (DRY_DAYS_ALLOWED=7), the price may fall
    at most DRY_DAY_CUT_MAX=$6 below the revenue-max at that point.  It must
    NOT continue falling further on dry_day 14, 20, 50, etc.

    We test this directly on _calculate_revenue_max_price (the function that
    applies the dry_cut), isolating it from other learning mechanisms in p().
    """
    # revenue-max at dry_days=0 (baseline, no cut applied)
    state_base = _fresh_state()
    state_base["dry_days"] = 0
    rival = 35.0
    p_base = duopoly._calculate_revenue_max_price(50, rival, state_base)

    # At dry_days=13 the raw cut = $6, exactly hitting the cap
    state_cap = _fresh_state()
    state_cap["dry_days"] = 13
    p_cap = duopoly._calculate_revenue_max_price(50, rival, state_cap)

    # At dry_days=30 the raw cut would be $23 — must still be capped at $6
    state_deep = _fresh_state()
    state_deep["dry_days"] = 30
    p_deep = duopoly._calculate_revenue_max_price(50, rival, state_deep)

    # p_cap should be ~$6 below p_base
    assert p_base - p_cap == pytest.approx(duopoly.DRY_DAY_CUT_MAX, abs=0.5), (
        f"Expected cap of exactly $6: p_base={p_base:.2f}, p_cap={p_cap:.2f}"
    )
    # p_deep must NOT go below p_cap (cap held)
    assert abs(p_deep - p_cap) <= 0.5, (
        f"Cap not holding at high dry_days: p(13)={p_cap:.2f}, p(30)={p_deep:.2f}"
    )


def test_price_stabilises_after_cap():
    """
    Once the price has fallen to where it stops (the $6 cap, or since v7.0 the $5 floor of a market with no
    buyers at $18), it stays: it must NOT keep drifting.
    """
    prices = _run_zero_demand_season(n_days=100)
    post = prices[70:]
    spread = max(post) - min(post)
    assert spread <= 3.0, f"Price still drifting: spread={spread:.2f} over days 70-100"


# ---------------------------------------------------------------------------
# _calculate_revenue_max_price unit-level test
# ---------------------------------------------------------------------------

def test_calculate_revenue_max_price_caps_dry_cut():
    """
    Directly test _calculate_revenue_max_price: with 20 dry days logged in
    state, dry_cut must be capped at DRY_DAY_CUT_MAX, not 20-7=13 dollars.
    """
    state = _fresh_state()
    state["dry_days"] = 20   # 20 days without a sale → raw cut = (20-7)*1=$13
    rival = 35.0
    price = duopoly._calculate_revenue_max_price(50, rival, state)
    # The fitted revenue-max for this theta is roughly $33-$38.
    # With an uncapped cut of $13 it could reach $18 (floor).
    # With the cap it should be ≥ revenue_max - 6.
    assert price >= duopoly.UNCONSTRAINED_FLOOR, "Price below absolute floor"
    # Must not have applied 13 dollars of cut (would force $18 floor)
    # i.e. price must be strictly above floor in this mid-range market
    assert price > duopoly.UNCONSTRAINED_FLOOR + 0.1, (
        f"Cap not applied: price={price:.2f} collapsed to floor "
        f"(dry_days=20, expected cut≤{duopoly.DRY_DAY_CUT_MAX})"
    )


def test_calculate_revenue_max_price_zero_dry_days():
    """With zero dry days logged the cap changes nothing."""
    state = _fresh_state()
    state["dry_days"] = 0
    rival = 35.0
    p_no_dry = duopoly._calculate_revenue_max_price(50, rival, state)
    state2 = _fresh_state()
    state2["dry_days"] = 3   # still within grace period
    p_grace = duopoly._calculate_revenue_max_price(50, rival, state2)
    # Both should be near the same revenue-max (no cut applied)
    assert abs(p_no_dry - p_grace) <= 1.0, (
        f"Unexpected divergence within grace period: {p_no_dry:.2f} vs {p_grace:.2f}"
    )


def test_dry_cut_exact_boundary():
    """
    At exactly DRY_DAYS_ALLOWED+6 = 13 dry days, raw cut = $6 = max.
    At 14 dry days, raw cut would be $7 but must still be capped at $6.
    """
    state_13 = _fresh_state()
    state_13["dry_days"] = 13   # raw cut = (13-7)*1 = $6, exactly at cap
    state_14 = _fresh_state()
    state_14["dry_days"] = 14   # raw cut = (14-7)*1 = $7, should be capped at $6

    rival = 40.0
    p13 = duopoly._calculate_revenue_max_price(50, rival, state_13)
    p14 = duopoly._calculate_revenue_max_price(50, rival, state_14)

    # Day 14 should produce the SAME price as day 13 (cap holds)
    assert abs(p13 - p14) <= 0.5, (
        f"Cap not holding at boundary: p(dry=13)={p13:.2f}, p(dry=14)={p14:.2f}"
    )
