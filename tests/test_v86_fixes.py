"""v8.6: the bugs found in the review of v8.5 stay fixed (experiments/duopoly_v86.py)."""
import importlib.util, os
import numpy as np
S = importlib.util.spec_from_file_location("duopoly_v86", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "duopoly_v86.py")); D = importlib.util.module_from_spec(S); S.loader.exec_module(D)
TH = [float(v) for v in (np.log(0.8), np.log(45.0), np.log(0.2), 0.6)]


def test_flat_price_does_not_forget_a_follower():
    own = [[30.0] * 100 for _ in range(12)]; riv = [[29.0 + 0.5 * (d % 3) for d in range(100)] for _ in range(12)]
    old = {"use": True, "sig": True, "b": 0.4, "c": 0.5, "t": 9.0, "sd": 3.0}
    st = {"own_paths": own, "rival_paths": riv, "lag_own": own[:-1], "lag_riv": riv[:-1], "lag_model": old, "last_season_seen": 13}
    assert D._fit_lag_model(np.array(own), np.array(riv), old) is None        # nothing to fit ...
    D._fit_rival_model(st)
    assert st["lag_model"] == old                                             # ... so we keep what we know


def test_grid_keeps_the_best_price_when_almost_nobody_buys():
    grid = np.arange(1.0, 100.01, 2.5); th = np.array([np.log(0.01), np.log(5.0), np.log(0.05), 0.6]); r = np.full(102, 2.0)
    V = D._seat_dp_values(th, r, 0.93, 1, grid, 1.0)[1][80, 80]
    assert V >= sum((grid * D._logit_rate(th, grid, 2.0, t / 99.0)).max() for t in range(100)) * 0.99


def _state(theta):
    return {"logit_theta": list(theta), "logit_fitted": True, "last_season_seen": 10, "rinv_cum": 0.0, "period_now": 1, "rival_last_price": 25.0,
            "rival_model": {"profile": [25.0] * 100, "phi": 0.5, "share": [1.0] * 100, "reaction": None, "range": [20.0, 30.0], "response": None, "own_profile": None}}


def test_new_demand_model_gives_a_new_seat_plan():
    st = _state([np.log(1.8), np.log(45.0), np.log(0.2), 0.6]); D._seat_dp_price(1, 80, st); first = st["seat_cache"]
    D._seat_dp_price(2, 80, st); assert st["seat_cache"] is first
    st["logit_theta"][1] = float(np.log(55.0)); D._seat_dp_price(3, 80, st); assert st["seat_cache"] is not first


def test_no_seat_plan_when_the_rival_cannot_sell_out():
    st = _state([np.log(0.2), np.log(45.0), np.log(0.2), 0.6])
    assert D._seat_dp_price(1, 80, st) is None and st["seat_cache"]["worth"] is False and "V" not in st["seat_cache"]
