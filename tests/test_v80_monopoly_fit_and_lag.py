"""v8.0: monopoly days are in the demand fit. v8.2: DP against a rival that follows our price."""
import importlib.util, os
import numpy as np
EXP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments")
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(EXP, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def _rate(p, r, tau, n=1.95, m=18.2, b=0.86, k=0.62):
    o, e = np.exp(np.clip(b * (m - p), -50, 50)), np.exp(np.clip(b * (m - r), -50, 50)); return n * np.exp(k * tau) * o / (1 + o + e)
def _play(m, seasons, rival, out_day=None, th={}, seed=0):
    rng, info, rev = np.random.default_rng(seed), None, []
    for s in range(1, seasons + 1):
        own, riv, sold = [], [], []
        for t in range(1, 101):
            cap = out_day is None or t < out_day; r = rival(own)
            p, info = m.p(s, t, np.array([own, riv]) if t > 1 else None, np.array(sold) if t > 1 else None, cap, info)
            q = min(80 - sum(sold), rng.poisson(_rate(float(p), r if cap else 1000.0, (t - 1) / 99, **th))); own.append(float(p)); riv.append(r); sold.append(int(q))
        m.p(s, 101, np.array([own, riv]), np.array(sold), out_day is None, info); rev.append(float(np.dot(own, sold)))
    return rev, info
def test_monopoly_days_enter_the_fit():
    rev, info = _play(_load("../duopoly"), 4, lambda own: 16.6, out_day=54); h = np.array(info["training_history"])
    mono = h[:, 0] + h[:, 1] > 999
    assert mono.sum() > 50 and (~mono).sum() > 150 and rev[-1] > 1000
def test_lag_model_finds_a_delayed_follower_only():
    m = _load("duopoly_v82"); rng = np.random.default_rng(1); own = 30 + rng.normal(0, 5, (8, 100)); noise = rng.normal(0, 1, (8, 100))
    follow = 30 + noise; follow[:, 1:] = 0.8 * own[:, :-1] + 5 + noise[:, 1:]
    a = m._fit_lag_model(own, follow, None); assert a["sig"] and not a["use"] and abs(a["b"] - 0.8) < 0.1
    assert m._fit_lag_model(own, follow, a)["use"]
    assert not m._fit_lag_model(own, 30 + rng.normal(0, 5, (8, 100)), a)["use"]
def test_v82_plays_against_a_follower_within_limits():
    m = _load("duopoly_v82"); rev, info = _play(m, 8, lambda own: (own[-1] - 2 if own and own[-1] < 120 else 30.0), th=dict(n=.6, m=45., b=.3))
    assert info["lag_model"]["use"] and info["lag_model"]["b"] > 0.9 and min(rev) > 0   # exact follower: collinear columns
def test_v82_audit_pauses_when_planning_with_the_answer_earns_less():
    m = _load("duopoly_v82"); st = {"last_season_seen": 20, "lag_off": [1000.0, 1010.0, 990.0, 1005.0]}; P, Q = np.full((2, 100), 10.0), np.ones(100) * 0.5
    for _ in range(6):
        st["lag_days"] = 100; m._audit_lag_season(P, Q, st)
    assert st["lag_pause"] == 20 + m.LAG_PAUSE
