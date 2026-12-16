"""v7.9 (not deployed): price probe after seasons in which we sold every seat and the fitted m is near its bound."""
import importlib.util
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load():
    path = os.path.join(ROOT, "analytics", "experiments", "duopoly_v79.py")
    spec = importlib.util.spec_from_file_location("duopoly_v79_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


D = _load()


def _season(state, price, sold_total, season):
    state["last_season_seen"] = season
    d = np.zeros(100)
    d[:sold_total] = 1
    D._update_probe(np.array([np.full(100, price), np.full(100, 30.0)]), d, sold_total, state)


def test_probe_starts_after_four_of_five_sellouts_and_climbs():
    st = {"total_capacity": 80, "logit_theta": [0.0, float(np.log(130.0)), -1.3, 0.6]}
    for s in range(1, 6):
        _season(st, 50.0, 80 if s != 3 else 75, s)
    assert st["probe"] == 0.0                       # season 5 < PROBE_FROM_SEASON
    _season(st, 50.0, 80, 6)
    assert st["probe"] == D.PROBE_STEP and abs(st["probe_base"] - 3950.0) < 1e-9   # seasons 2-6, one at 75 seats
    for s in range(7, 40):
        _season(st, 50.0 + st["probe"], 80, s)
    assert st["probe"] == D.PROBE_MAX


def test_probe_steps_back_and_pauses_when_revenue_drops():
    st = {"total_capacity": 80, "logit_theta": [0.0, float(np.log(130.0)), -1.3, 0.6]}
    for s in range(1, 7):
        _season(st, 50.0, 80, s)
    for s in range(7, 10):
        _season(st, 50.0 + st["probe"], 80, s)
    before = st["probe"]
    _season(st, 50.0 + before, 60, 10)             # 60 seats at ~$58 < 97% of $4000
    assert st["probe"] == max(0.0, before - 2 * D.PROBE_STEP) and st["probe_cool"] == D.PROBE_COOLDOWN
    level = st["probe"]
    _season(st, 50.0 + level, 80, 11)
    assert st["probe"] == level                     # no raise during the pause


def test_no_probe_when_the_fit_is_not_at_its_bound():
    st = {"total_capacity": 80, "logit_theta": [0.0, float(np.log(85.0)), -1.3, 0.6]}
    for s in range(1, 20):
        _season(st, 50.0, 80, s)
    assert st.get("probe", 0.0) == 0.0


def test_no_probe_without_sellouts():
    st = {"total_capacity": 80, "logit_theta": [0.0, float(np.log(130.0)), -1.3, 0.6]}
    for s in range(1, 30):
        _season(st, 50.0, 70, s)
    assert st.get("probe", 0.0) == 0.0
