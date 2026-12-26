"""v8.5: slow followers are recognised, others are not, and a known follower is not forgotten (experiments/duopoly_v85.py)."""
import importlib.util, os
import numpy as np
S = importlib.util.spec_from_file_location("duopoly_v85", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "duopoly_v85.py")); D = importlib.util.module_from_spec(S); S.loader.exec_module(D)


def _play(b, c, seasons=12, seed=0, noise=1.5):
    rng = np.random.default_rng(seed); own, riv = [], []
    for _ in range(seasons):
        p = np.clip(30 + np.cumsum(rng.normal(0, 1.2, 100)), 10, 70); r = [30.0]
        for t in range(1, 100):
            r.append(30 + c * (r[-1] - 30) + b * (p[t - 1] - 30) + rng.normal(0, noise))
        own.append(p); riv.append(r)
    return np.array(own), np.array(riv)


def _fit(own, riv):
    return D._fit_lag_model(own, riv, D._fit_lag_model(own[:-1], riv[:-1], None))


def test_slow_follower_is_recognised():
    lm = _fit(*_play(0.10, 0.88)); assert lm["use"] and lm["b"] / (1 - lm["c"]) > 0.6


def test_independent_rival_is_not():
    assert sum(_fit(*_play(0.0, 0.88, seed=s))["use"] for s in range(20)) <= 1
