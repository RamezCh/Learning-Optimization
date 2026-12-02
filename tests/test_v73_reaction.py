"""Tests for v7.3: the rival's reaction to our price is tested by least squares on deviations from day profiles
(y_t = c y_{t-1} + b x_{t-1}); only a significant reaction changes the price. Also the v7.2 copier clamp fix."""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import duopoly  # noqa: E402

rng = np.random.default_rng(1)
PROF = np.linspace(50, 30, 100)


def _paths(rule, seasons=3):
    own, riv = np.zeros((seasons, 100)), np.zeros((seasons, 100))
    for s in range(seasons):
        x = y = 0.0
        for t in range(100):
            if rule == "follower":          # rival moves toward our price of yesterday
                y, x = 0.3 * y + 0.8 * x + rng.normal(0, 1), rng.normal(0, 4)
            elif rule == "independent":
                y, x = 0.7 * y + rng.normal(0, 3), rng.normal(0, 4)
            elif rule == "we_follow":       # we move toward the rival's price of yesterday; it ignores us
                x, y = 0.9 * y + rng.normal(0, 1), 0.7 * y + rng.normal(0, 3)
            own[s, t], riv[s, t] = PROF[t] + x, PROF[t] + 5 + y
    return own, riv


def test_flag():
    assert duopoly.REACT_TEST


def test_follower_is_detected_with_its_slope():
    r = duopoly._reaction_test(*_paths("follower"))
    assert r is not None and r["t"] > duopoly.REACT_MIN_T and 0.8 < r["s"] <= 1.0


def test_independent_rival_has_no_reaction():
    r = duopoly._reaction_test(*_paths("independent"))
    assert r is None or r["t"] < duopoly.REACT_MIN_T or r["s"] < duopoly.REACT_MIN_S


def test_us_following_the_rival_is_not_its_reaction():
    r = duopoly._reaction_test(*_paths("we_follow"))
    assert r is None or r["t"] < duopoly.REACT_MIN_T


def test_too_few_days():
    own, riv = _paths("follower")
    riv[:, 30:] = np.nan
    assert duopoly._reaction_test(own, riv) is None


def test_response_for_the_dp():
    s = duopoly._initialize_or_get_state(None, 5)
    s["rival_model"] = {"profile": list(PROF + 5), "own_profile": list(PROF), "range": [18.0, 80.0],
                        "response": {"s": 0.6, "b": 0.6, "c": 0.0, "t": 8.0, "n": 297},
                        "response_prev": {"s": 0.6, "b": 0.6, "c": 0.0, "t": 6.0, "n": 297}}
    a, beta, lo, hi = duopoly._rival_response(s)
    assert beta == 0.6 and len(a) == duopoly.TOTAL_SELLING_PERIODS + 2
    assert abs(a[10] + 0.6 * PROF[9] - (PROF[9] + 5)) < 1e-9     # at our typical price: the rival's forecast
    assert not duopoly._rival_follows(s)                         # the test does not change the floor
    s["rival_model"]["response_prev"]["t"] = 1.0                 # significant only once: ignored
    assert duopoly._rival_response(s) is None


def test_copier_dp_price_not_lifted_to_25():
    s = duopoly._initialize_or_get_state(None, 5)
    s.update(dp_active=False, detected_low_demand=False, consecutive_low_sales=0, dp_price_today=True)
    assert duopoly._clamp_price(18.0, s) == 18.0
    s["dp_price_today"] = False
    assert duopoly._clamp_price(18.0, s) == duopoly.MIN_PRICE


def test_exact_undercutter_is_detected():
    own = PROF[None, :] + rng.normal(0, 4, (3, 100))
    riv = np.full_like(own, np.nan)
    riv[:, 1:] = own[:, :-1] - 2.0                # rival = our price of yesterday - $2
    r = duopoly._reaction_test(own, riv)
    assert r is not None and r["t"] > duopoly.REACT_MIN_T and r["s"] > 0.9
