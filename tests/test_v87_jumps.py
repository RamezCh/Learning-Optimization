"""v8.7: a follower that jumps to $150 or $5 on some days is recognised, an independent rival that jumps is not (experiments/duopoly_v87.py)."""
import importlib.util, os
import numpy as np
S = importlib.util.spec_from_file_location("duopoly_v87", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "duopoly_v87.py")); D = importlib.util.module_from_spec(S); S.loader.exec_module(D)


def _play(b, seed, jumps=0.2, seasons=12):
    rng = np.random.default_rng(seed); own, riv = [], []
    for _ in range(seasons):
        p = np.clip(30 + np.cumsum(rng.normal(0, 0.8, 100)), 15, 50); r = np.r_[30.0, 28 + b * (p[:-1] - 30)] + rng.normal(0, 1.5, 100)
        own.append(p); riv.append(np.where(rng.random(100) < jumps, rng.choice([5.0, 150.0], 100), r))
    return np.array(own), np.array(riv)


def _use(own, riv):
    return bool(D._fit_lag_model(own, riv, D._fit_lag_model(own[:-1], riv[:-1], None))["use"])


def test_follower_with_jumps_is_recognised():
    assert all(_use(*_play(0.9, s)) for s in range(5))
    assert not any((D._fit_lag_once(*_play(0.9, s), None, False) or {}).get("sig") for s in range(5))      # the old measure alone misses it


def test_independent_rival_with_jumps_is_not():
    assert sum(_use(*_play(0.0, s)) for s in range(20)) <= 1


def test_without_jumps_nothing_changes():
    own, riv = _play(0.9, 1, jumps=0.0); assert D._fit_lag_model(own, riv, None) == D._fit_lag_once(own, riv, None, False)
