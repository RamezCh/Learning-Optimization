"""v7.8: $1 low floor without the follower guard; v8.0x: XGBoost forecast of the rival's sell-out."""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import duopoly as D  # noqa: E402

ML = os.path.join(ROOT, "analytics", "ml")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_v78_floor_constants():
    assert D.LOW_FLOOR == 1.0 and not D.LOW_FLOOR_NO_FOLLOWER and D.UNCONSTRAINED_FLOOR == 18.0
    assert D.DP_PRICE_GRID[0] == 1.0


def test_ml_forecast_is_a_survival_curve():
    sys.path.insert(0, ML)
    import rival_sellout_ml as RS
    if not RS.available():                               # xgboost missing in this environment
        return
    rng = np.random.default_rng(0)
    rival = np.array([np.where(np.arange(100) < 70 + rng.integers(-5, 5), 30.0, np.nan) for _ in range(6)])
    sales = rng.poisson(0.6, (6, 100)).astype(float)
    days, p = RS.still_selling(rival, sales, np.full(39, 30.0), np.full(39, 28.0), rng.poisson(0.6, 39), 40, 7)
    assert days[0] == 41 and days[-1] == 100 and len(p) == 60
    assert np.all((p >= 0) & (p <= 1)) and np.all(np.diff(p) <= 1e-9)
    assert p[0] > 0.9 and p[-1] < 0.3                    # this rival sells out around day 70
    assert RS.still_selling(rival[:3], sales[:3], [], [], [], 10, 4) is None      # too few seasons


def test_v80x_plays_a_season_and_falls_back():
    m = _load(os.path.join(ROOT, "experiments", "duopoly_v80x.py"), "v80x_test")
    info, sold = None, []
    own, riv = [], []
    for s in (1, 2):
        own, riv, sold = [], [], []
        for t in range(1, 101):
            hist = np.array([own, riv]) if t > 1 else None
            price, info = m.p(s, t, hist, np.array(sold) if t > 1 else None, t < 80, info)
            own.append(float(price)); riv.append(30.0); sold.append(int(t % 3 == 0))
        m.p(s, 101, np.array([own, riv]), np.array(sold), False, info)
    assert len(info["own_sales_paths"]) == len(info["rival_paths"]) == 2
    assert m._ml_rival_still_selling(50, info) is None    # fewer than 5 seasons: v7.8 forecast
    m._RSML = None
    assert m._ml_rival_still_selling(50, info) is None
