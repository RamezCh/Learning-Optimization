"""v7.4: low floor against a cheap rival that keeps selling."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import duopoly as D


def _state(profile, share, m=40.0, reaction=None):
    return {"rival_model": {"profile": list(profile), "share": list(share), "reaction": reaction},
            "logit_fitted": True, "logit_theta": np.array([0.0, np.log(m), np.log(0.2), 0.5])}


def test_cheap_rival_selling_all_season_gives_low_floor():
    assert D._price_floor(_state(np.full(100, 12.0), np.ones(100))) == D.LOW_FLOOR


def test_cheap_rival_that_sells_out_early_keeps_18():
    share = np.r_[np.ones(40), np.zeros(60)]          # sells out by day 40 in most seasons
    assert D._price_floor(_state(np.full(100, 1.0), share)) == D.UNCONSTRAINED_FLOOR


def test_rival_above_floor_gets_low_floor_since_v75():
    assert D._price_floor(_state(np.full(100, 30.0), np.ones(100))) == D.LOW_FLOOR     # v7.5: no $17 test


def test_rival_just_below_margin_gets_low_floor_since_v75():
    assert D._price_floor(_state(np.full(100, 17.5), np.ones(100))) == D.LOW_FLOOR


def test_follower_keeps_18():
    """v7.8: the follower guard is off by default (LOW_FLOOR_NO_FOLLOWER = False); with it on, a follower keeps $18."""
    reaction = [0.0, 0.0, 0.9]                         # follows our price
    assert D._price_floor(_state(np.full(100, 12.0), np.ones(100), reaction=reaction)) == D.LOW_FLOOR
    old = D.LOW_FLOOR_NO_FOLLOWER
    try:
        D.LOW_FLOOR_NO_FOLLOWER = True
        assert D._price_floor(_state(np.full(100, 12.0), np.ones(100), reaction=reaction)) == D.UNCONSTRAINED_FLOOR
    finally:
        D.LOW_FLOOR_NO_FOLLOWER = old


def test_low_wtp_still_gives_low_floor():
    assert D._price_floor(_state(np.full(100, 30.0), np.ones(100), m=15.0)) == D.LOW_FLOOR


def test_no_rival_model_falls_back():
    s = _state(np.full(100, 12.0), np.ones(100)); s["rival_model"] = None
    assert D._price_floor(s) == D.UNCONSTRAINED_FLOOR
