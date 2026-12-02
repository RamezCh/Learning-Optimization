"""Tests for v7.1: a copy of ourselves (same price on the same day) is detected and priced at the matched-price
DP price; a rival that posts $1-$3 below our new price the next day is detected as a follower."""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import duopoly  # noqa: E402

NORMAL = [float(np.log(1.0)), float(np.log(47.0)), float(np.log(0.37)), 0.6]


def _state(**kw):
    state = duopoly._initialize_or_get_state(None, 5)
    state.update(logit_theta=list(NORMAL), logit_fitted=True, last_season_seen=5, seats_left_now=60, period_now=30,
                 rival_last_price=18.0, rival_cap_days=[True] * 100)
    state.update(kw)
    return state


def _feed(state, own, riv):
    for t in range(2, len(own) + 1):
        duopoly._update_mirror_and_follower_checks(t + 1, np.array([own[:t], riv[:t]], dtype=float), state)


def test_flags():
    assert duopoly.MIRROR_PRICING and duopoly.FOLLOW_PRICING


def test_prices_are_signed_and_barely_move():
    for p in (18.0, 23.47, 41.96, 64.0, 99.2):
        q = duopoly._sign_price(p)
        assert duopoly._is_signed(q) and 0.0 <= p - q < 1.0001 and round(q, 1) == q
    assert duopoly._sign_price(duopoly.TERMINAL_SOLDOUT_PRICE) == duopoly.TERMINAL_SOLDOUT_PRICE
    assert duopoly._sign_price(100.0) == 100.0


def test_signed_rival_latches_mirror():
    own = [duopoly._sign_price(p) for p in np.linspace(46, 24, 30)]
    riv = [duopoly._sign_price(p + 2.0) for p in np.linspace(46, 24, 30)]
    s = _state(); _feed(s, own, riv)
    assert s["mirror_latched"]
    assert duopoly._explicit_follower(s) is None


def test_matching_but_unsigned_rival_is_not_a_mirror():
    own = [duopoly._sign_price(p) for p in np.linspace(46, 24, 60)]
    riv = [p + 0.1 for p in own]                           # same price level, other tenths
    s = _state(); _feed(s, own, riv)
    assert not s.get("mirror_latched", False)


def test_rival_sitting_below_a_steady_price_is_not_a_follower():
    own = [18.0] * 30 + [20.0, 18.0] * 25
    riv = [16.0] * len(own)
    s = _state(); _feed(s, own, riv)
    assert duopoly._explicit_follower(s) is None


def test_independent_rival_is_neither():
    rng = np.random.default_rng(0)
    own = list(40 + np.cumsum(rng.choice([-2, 2], 80)))
    riv = list(45 + rng.normal(0, 3, 80))
    s = _state(); _feed(s, own, riv)
    assert not s.get("mirror_latched", False) and duopoly._explicit_follower(s) is None


def test_undercutter_is_a_follower_with_its_gap():
    own = [50, 47, 49, 46, 48, 45, 47, 44, 46, 43, 45, 42, 44, 41, 43, 40] * 4
    riv = [50] + [o - 2 for o in own[:-1]]
    s = _state(); _feed(s, own, riv)
    f = duopoly._explicit_follower(s)
    assert f is not None and abs(f[0] + 2.0) < 1e-9 and f[1] == 1.0
    assert duopoly._rival_follows(s)
    assert duopoly._price_floor(s) == duopoly.UNCONSTRAINED_FLOOR


def test_mirror_price_leaves_the_floor_and_matches_a_slightly_lower_copy():
    s = _state(mirror_latched=True)
    p1 = duopoly._mirror_price(30, s)
    assert p1 is not None and p1 > 25.0                      # not the $18 floor
    s["rival_last_price"] = p1 - 2.0
    assert duopoly._mirror_price(31, s) == p1 - 2.0           # meet the other copy at the lower price


def test_mirror_stops_after_three_undercut_days():
    s = _state(mirror_latched=True)
    duopoly._mirror_price(30, s)
    for d in (31, 32, 33):
        s["rival_last_price"] = 18.0
        out = duopoly._mirror_price(d, s)
    assert out is None and s["mirror_broken"]
    duopoly._close_mirror_season(s); s["mirror_tried"] = True; s["mirror_broken"] = True
    duopoly._close_mirror_season(s)
    assert not s["mirror_latched"]


def test_signature_survives_one_decimal():
    for p in (18.0, 23.47, 45.93, 64.0):
        q = duopoly._sign_price(p)
        assert duopoly._is_signed(float(f"{q:.1f}"))      # the server keeps one decimal


def test_signature_never_below_the_floor():
    assert duopoly._sign_price(18.0, 18.0) == 18.7
    assert duopoly._sign_price(5.0, 5.0) == 5.7
    assert duopoly._sign_price(45.93, 18.0) == 45.7


def test_copier_dp_price_not_lifted_to_25():
    s = _state(dp_active=False, detected_low_demand=False, consecutive_low_sales=0, dp_price_today=True)
    assert duopoly._clamp_price(18.0, s) == 18.0
    s["dp_price_today"] = False
    assert duopoly._clamp_price(18.0, s) == duopoly.MIN_PRICE
