"""Tests for v7.0: the DP's price is not lifted to $25, the $58 dumper hold only before the model is fitted,
a $5 floor where buyers will not pay $18, and the DP's estimate of the rival's remaining seats."""
import os, sys
import numpy as np
import pytest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import duopoly  # noqa: E402

NORMAL = [float(np.log(1.0)), float(np.log(55.0)), float(np.log(0.20)), 0.6]
CHEAP = [float(np.log(1.6)), float(np.log(15.0)), float(np.log(0.30)), 0.6]     # nobody pays much above $15


def _state(theta, **kw):
    state = duopoly._initialize_or_get_state(None, 5)
    state.update(logit_theta=list(theta), logit_fitted=True, last_season_seen=5, seats_left_now=60, period_now=30,
                 rival_last_price=40.0)
    state.update(kw)
    return state


def test_v70_flags():
    assert duopoly.LOW_FLOOR == 1.0 and duopoly.LOW_FLOOR_M == 25.0     # v7.8: $1 (was $5)
    assert duopoly.RIVAL_INVENTORY_IN_DP is True and duopoly.RIVAL_INV_MIN_SEASONS == 2


def test_price_floor_depends_on_willingness_to_pay():
    assert duopoly._price_floor(_state(NORMAL)) == duopoly.UNCONSTRAINED_FLOOR
    assert duopoly._price_floor(_state(CHEAP)) == duopoly.LOW_FLOOR
    unfitted = duopoly._initialize_or_get_state(None, 1)
    assert duopoly._price_floor(unfitted) == duopoly.UNCONSTRAINED_FLOOR


def test_dp_prices_respect_the_market_floor():
    _, pol_n = duopoly._dp_values(np.array(NORMAL), 20.0, 1)
    _, pol_c = duopoly._dp_values(np.array(CHEAP), 10.0, 1)
    assert min(np.min(pol_n[t]) for t in range(1, 101)) >= duopoly.UNCONSTRAINED_FLOOR
    assert min(np.min(pol_c[t]) for t in range(1, 101)) < duopoly.UNCONSTRAINED_FLOOR
    assert min(np.min(pol_c[t]) for t in range(1, 101)) >= duopoly.LOW_FLOOR


def test_clamp_lets_the_dp_price_through():
    """v6.9 lifted any duopoly price to $25 unless the market was flagged low-demand; the DP's price now passes."""
    state = _state(NORMAL, dp_active=True)
    assert duopoly._clamp_price(19.0, state) == pytest.approx(19.0)
    state = _state(CHEAP, dp_active=True)
    assert duopoly._clamp_price(8.0, state) == pytest.approx(8.0)


def test_rival_rate_is_symmetric():
    th = np.array(NORMAL)
    assert duopoly._rival_rate(th, 40.0, 50.0, 0.3) == pytest.approx(duopoly._logit_rate(th, 40.0, 50.0, 0.3))


def test_inventory_calibration_and_still_selling():
    state = _state(NORMAL)
    own = np.full(100, 45.0); rival = np.full(100, 40.0)
    for out_day in (60, 65):                                          # rival sold out on day 60 and 65
        selling = np.arange(100) < out_day
        duopoly._calibrate_rival_inventory(own, rival, selling, state)
    assert len(state["rinv_ratios"]) == 2 and all(0.1 < r < 10 for r in state["rinv_ratios"])
    state["rinv_cum"] = 30.0
    path = np.full(102, 40.0)
    share = duopoly._rival_still_selling(30, path, state)
    assert share is not None and share[30] == 1.0
    assert np.all(np.diff(share[31:101]) <= 1e-9)                   # never rises
    state_hi = dict(state, my_last_price=70.0)                      # we are expensive: rival sells out sooner
    assert duopoly._rival_still_selling(30, path, state_hi)[70] <= share[70] + 1e-9


def test_inventory_needs_calibration():
    state = _state(NORMAL)
    assert duopoly._rival_still_selling(30, np.full(102, 40.0), state) is None


def test_no_low_floor_against_a_follower():
    """v7.0-v7.7: a rival that follows our price down kept the $18 floor. v7.8 switched this off (LOW_FLOOR_NO_FOLLOWER):
    the guard kept us at $18 against cheap rivals for whole matches. With the switch on, the old behaviour returns."""
    state = _state(CHEAP)
    assert duopoly._price_floor(state) == duopoly.LOW_FLOOR
    state["rival_model"] = {"reaction": (1.0, 0.5, 0.4)}          # steady-state slope 0.4 / 0.5 = 0.8 >= 0.3
    assert duopoly._rival_follows(state)
    assert duopoly._price_floor(state) == duopoly.LOW_FLOOR       # v7.8
    old = duopoly.LOW_FLOOR_NO_FOLLOWER
    try:
        duopoly.LOW_FLOOR_NO_FOLLOWER = True
        assert duopoly._price_floor(state) == duopoly.UNCONSTRAINED_FLOOR
        state["rival_model"] = {"reaction": (10.0, 0.5, 0.05)}    # slope 0.1: does not follow
        assert duopoly._price_floor(state) == duopoly.LOW_FLOOR
    finally:
        duopoly.LOW_FLOOR_NO_FOLLOWER = old
