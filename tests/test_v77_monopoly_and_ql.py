"""v7.7 learned monopoly demand, and the Q-learning experiment (analytics/experiments/duopoly_ql.py)."""
import os, sys, importlib.util
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import duopoly as D


def test_monopoly_scale_starts_at_one_and_is_shrunk():
    assert D._mono_scale({}) == 1.0
    assert D._mono_scale({"mono_sold": 10.0, "mono_pred": 40.0}) == 0.55      # (10 + 30) / (40 + 30)
    assert D._mono_scale({"mono_sold": 0.0, "mono_pred": 1000.0}) == 0.5      # clipped


def test_monopoly_days_are_counted():
    th = [0.0, np.log(40.0), np.log(0.25), 0.6]
    state = {"logit_fitted": True, "logit_theta": th, "rival_cap_days": [True, False]}
    D._learn_monopoly_demand(3, 40.0, 1, [0, 1], state)                        # day 2: rival sold out, we sold 1
    assert state["mono_sold"] == 1.0 and state["mono_pred"] > 0


def test_lower_monopoly_demand_lowers_the_monopoly_price():
    th = np.array([0.0, np.log(40.0), np.log(0.25), 0.6])
    _, full = D._dp_values(th, 1000.0, 50, floor=18.0)
    _, low = D._dp_values(th, 1000.0, 50, floor=18.0, mono=0.7)
    assert low[50][20] <= full[50][20]


def test_q_learning_plays_a_season():
    path = os.path.join(ROOT, "analytics", "experiments", "duopoly_ql.py")
    spec = importlib.util.spec_from_file_location("ql", path); Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
    info, own, riv, dem = None, [], [], []
    for t in range(1, 102):
        hist = np.array([own, riv]) if t > 1 else None
        price, info = Q.p(1, t, hist, np.array(dem) if t > 1 else None, True, info)
        if t <= 100:
            assert 5.0 <= price <= 100.0
            own.append(price); riv.append(40.0); dem.append(1 if price < 40 else 0)
    assert np.abs(info["q"] - Q._init_q()).sum() > 0                           # it learned something
