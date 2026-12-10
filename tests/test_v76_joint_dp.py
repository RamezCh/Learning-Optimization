"""v7.6 (live test on DeftDalmatian only, analytics/experiments/duopoly_v76.py): DP over our seats and the rival's seats."""
import os, sys
import numpy as np
import importlib.util
_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "analytics", "experiments", "duopoly_v76.py"))
_spec = importlib.util.spec_from_file_location("duopoly_v76", _path); D = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(D)

TH = np.array([0.0, np.log(50.0), np.log(0.25), 0.6])


def _pol(start=60):
    rival = np.full(D.TOTAL_SELLING_PERIODS + 2, 45.0)
    return D._joint_dp_values(TH, rival, 1.0, start, np.arange(18.0, 100.01, 2.5))


def test_rival_sold_out_column_is_the_monopoly_price():
    pol = _pol()
    V, mono = D._dp_values(TH, 1000.0, 60, floor=18.0)
    assert abs(pol[60][40, 0] - mono[60][40]) <= 2.5          # same problem, coarser grid


def test_fewer_rival_seats_means_a_higher_price():
    pol = _pol()
    assert pol[60][40, 5] >= pol[60][40, 60]                   # rival close to selling out: keep our seats


def test_not_used_before_the_rival_seats_are_calibrated():
    state = {"logit_fitted": True, "logit_theta": list(TH), "rival_model": None, "rinv_ratios": [1.0]}
    assert D._joint_dp_price(60, 40, state) is None


def test_used_once_calibrated():
    state = {"logit_fitted": True, "logit_theta": list(TH), "rival_model": None, "rinv_ratios": [1.0, 1.1],
             "rinv_cum": 20.0, "last_season_seen": 5, "rival_last_price": 45.0, "rival_recent_prices": [45.0] * 5}
    p = D._joint_dp_price(60, 40, state)
    assert p is not None and 18.0 <= p <= 100.0
