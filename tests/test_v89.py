"""v8.9 (as v8.8): test seasons find the highest price that buyers would pay (experiments/duopoly_v89.py)."""
import importlib.util, os
import numpy as np
S = importlib.util.spec_from_file_location("duopoly_v89", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "duopoly_v89.py")); D = importlib.util.module_from_spec(S); S.loader.exec_module(D)
TRUE = np.array([0.0, np.log(75.0), np.log(0.25), 0.7])                  # buyers pay up to about $75, the rival sells at about $25


def _play(seasons, seed=0, **flags):
    for k, v in flags.items(): setattr(D, k, v)
    rng = np.random.default_rng(seed); info, revs = None, []
    for s in range(1, seasons + 1):
        own, riv, sold, l1, l2 = [], [], [], 80, 80
        for t in range(1, 101):
            pr, info = D.p(s, t, np.array([own, riv]) if t > 1 else None, np.array(sold) if t > 1 else None, l2 > 0, info)
            r = 25.0 + rng.normal(0, 1); tau = (t - 1) / 99.0; seen = r if l2 > 0 else 1000.0
            q = min(l1, rng.poisson(D._logit_rate(TRUE, pr, seen, tau))) if l1 else 0
            z = min(l2, rng.poisson(D._rival_rate(TRUE, r, pr if l1 else 1000.0, tau))) if l2 else 0
            own.append(pr); riv.append(r); sold.append(int(q)); l1 -= q; l2 -= z
        D.p(s, 101, np.array([own, riv]), np.array(sold), l2 > 0, info); revs.append(float(np.dot(own, sold)))
    return info, revs


def test_the_price_limit_is_found_and_pays_off():
    info, new = _play(9, EXPLORE_M=True); found = np.exp(info["logit_ml"][1])
    _, old = _play(9, EXPLORE_M=False); D.EXPLORE_M = True
    assert 62 < found < 90 and info["explored"] >= 1
    assert np.mean(new[4:]) > 1.2 * np.mean(old[4:])


def test_a_test_season_ends_and_the_number_is_limited():
    info, _ = _play(9, EXPLORE_M=True)
    assert info["explore_season"] is None and info["logit_theta"] == info["logit_ml"] and info["explored"] <= D.EXPLORE_MAX


def test_a_rival_that_keeps_only_part_of_our_move_is_a_follower():
    rng = np.random.default_rng(0); own, riv = [], []
    for _ in range(10):
        p = 30 + np.cumsum(rng.normal(0, 0.8, 100)); r = [30.0, 30.0]
        for t in range(2, 100): r.append(30 + 0.5 * (p[t - 1] - 30) - 0.2 * (p[t - 2] - 30) + rng.normal(0, 0.5))      # +50% the next day, 30% stays
        own.append(p); riv.append(r)
    own, riv = np.array(own), np.array(riv)
    assert D._fit_lag_model(own, riv, None)["sig"]
    assert not D._fit_lag_model(own, 30 + rng.normal(0, 1, riv.shape), None)["sig"]
