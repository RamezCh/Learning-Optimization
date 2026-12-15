"""v7.5: early fit in season 1, learned prior, low floor whenever the rival keeps selling."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import duopoly as D


def _state(profile, share, m=40.0, reaction=None):
    return {"rival_model": {"profile": list(profile), "share": list(share), "reaction": reaction},
            "logit_fitted": True, "logit_theta": np.array([0.0, np.log(m), np.log(0.2), 0.5])}


def _play_season_one(days, price_rival=50.0, sold_per_day=1):
    info, own, riv, sold = None, [], [], []
    for t in range(1, days + 1):
        hist = np.array([own, riv]) if t > 1 else None
        price, info = D.p(1, t, hist, np.array(sold) if t > 1 else None, True, info)
        own.append(float(price)); riv.append(price_rival); sold.append(sold_per_day if t % 2 else 0)
    return info


def test_expensive_rival_that_keeps_selling_gives_low_floor():
    assert D._price_floor(_state(np.full(100, 30.0), np.ones(100))) == D.LOW_FLOOR


def test_rival_that_sells_out_early_keeps_18():
    share = np.r_[np.ones(40), np.zeros(60)]
    assert D._price_floor(_state(np.full(100, 30.0), share)) == D.UNCONSTRAINED_FLOOR


def test_follower_still_keeps_18():
    """v7.8: the follower guard is off by default (LOW_FLOOR_NO_FOLLOWER = False); with it on, a follower keeps $18."""
    reaction = [0.0, 0.0, 0.9]                         # follows our price
    assert D._price_floor(_state(np.full(100, 12.0), np.ones(100), reaction=reaction)) == D.LOW_FLOOR
    old = D.LOW_FLOOR_NO_FOLLOWER
    try:
        D.LOW_FLOOR_NO_FOLLOWER = True
        assert D._price_floor(_state(np.full(100, 12.0), np.ones(100), reaction=reaction)) == D.UNCONSTRAINED_FLOOR
    finally:
        D.LOW_FLOOR_NO_FOLLOWER = old


def test_no_model_before_day_10():
    assert not _play_season_one(9).get("logit_fitted", False)


def test_model_fitted_on_day_10_of_season_one():
    info = _play_season_one(10)
    assert info.get("logit_fitted", False)
    n, m = np.exp(info["logit_theta"][0]), np.exp(info["logit_theta"][1])
    assert 0.05 < n < 10 and 5 < m <= D.LOGIT_M_MAX


def test_season_one_prior_is_a_typical_market():
    n = np.exp(D.LOGIT_PRIOR_S1[0])
    assert 0.5 < n < 2 and 0.55 < D.LOGIT_PRIOR_S1[3] < 0.75
