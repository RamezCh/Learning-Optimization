"""Tests for v6.9: the DP knows the rival may sell out, no monopoly cap, copier dithering in the first 15 copier seasons."""
import os, sys
import numpy as np
import pytest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import duopoly  # noqa: E402

THETA = [float(np.log(1.2)), float(np.log(60.0)), float(np.log(0.15)), 0.8]   # rich market, demand rises late


def _state(**kw):
    state = duopoly._initialize_or_get_state(None, 5)
    state.update(logit_theta=list(THETA), logit_fitted=True, last_season_seen=5, seats_left_now=60, period_now=30,
                 rival_last_price=40.0)
    state.update(kw)
    return state


def test_v69_flags():
    assert duopoly.RIVAL_SELLOUT_IN_DP is True
    assert duopoly.MONOPOLY_DP_CAP is False
    assert duopoly.COPIER_DITHER == 8.0 and duopoly.COPIER_DITHER_SEASONS == 15 and duopoly.COPIER_DITHER_EXACT == 0.95


def test_rival_selling_out_raises_the_seat_value(monkeypatch):
    """A rival that sells out around day 65 in most seasons: late seats are worth more, so save them (higher mu)."""
    share = np.r_[np.ones(64), np.full(36, 0.2)]                         # share of seasons the rival still sells
    model = {"profile": np.full(100, 40.0), "phi": 0.8, "share": share, "range": [30.0, 50.0], "reaction": None}
    on = _state(rival_model=dict(model), rival_recent_prices=[40.0] * 5)
    mu_on = duopoly._dp_seat_value(30, 60, 40.0, on)
    monkeypatch.setattr(duopoly, "RIVAL_SELLOUT_IN_DP", False)
    off = _state(rival_model=dict(model), rival_recent_prices=[40.0] * 5)
    mu_off = duopoly._dp_seat_value(30, 60, 40.0, off)
    assert mu_on is not None and mu_off is not None
    assert mu_on > mu_off
    assert on["dp_price"] >= off["dp_price"]


def test_copier_dither_schedule_and_stop():
    state = _state(copy_checks=[1] * 20, copier_seasons=3)
    assert duopoly._rival_is_copier(state)
    held = duopoly._calculate_revenue_max_price(9, 40.0, state)            # 9 % 7 == 2: held
    dith = duopoly._calculate_revenue_max_price(10, 40.0, state)           # 10 % 7 == 3: probe day, $8 up
    assert dith - held == pytest.approx(duopoly.COPIER_DITHER, abs=1.5) or dith == duopoly.COPIER_PRICE_MAX
    state["copier_seasons"] = duopoly.COPIER_DITHER_SEASONS                # learned: no more probes
    assert abs(duopoly._calculate_revenue_max_price(10, 40.0, state) - duopoly._calculate_revenue_max_price(9, 40.0, state)) <= 1.5


def test_no_dither_against_an_inexact_copier():
    """Two copies of our own algorithm look like copiers (>= 80% copies) but not exact ones: no probes."""
    state = _state(copy_checks=[1] * 17 + [0] * 3, copier_seasons=3)       # 85% copies
    assert duopoly._rival_is_copier(state)
    assert abs(duopoly._calculate_revenue_max_price(10, 40.0, state) - duopoly._calculate_revenue_max_price(9, 40.0, state)) <= 1.5


def test_copier_seasons_counted_at_season_change():
    state = _state(copy_checks=[1] * 20, copier_seasons=0)
    duopoly._handle_season_transition(6, None, state)
    assert state["copier_seasons"] == 1
