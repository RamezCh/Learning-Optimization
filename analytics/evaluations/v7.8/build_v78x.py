"""Build analytics/experiments/duopoly_v78x.py = duopoly.py (v7.8) + the XGBoost rival sell-out forecast."""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
s = open(os.path.join(ROOT, "duopoly.py")).read()
rep = [
("Autonomous Dynamic Pricing Engine for Airline Duopoly Competition (v7.8).",
 "Autonomous Dynamic Pricing Engine for Airline Duopoly Competition (v7.8x: v7.8 + XGBoost rival sell-out forecast).\n"
 "Upload together with rival_sellout_ml.py and rival_sellout_model.json (same folder). Without them it runs as v7.8."),
("""def _store_rival_path(prices_history, state):
    \"\"\"End of season: keep the rival's and our price per day (nan where the rival was not selling).\"\"\"""",
"""def _store_rival_path(prices_history, state, demand_history=None):
    \"\"\"End of season: keep the rival's and our price per day (nan where the rival was not selling).\"\"\""""),
("""    state.setdefault("own_paths", []).append(own.tolist())
    del state["rival_paths"][:-RIVAL_PATH_SEASONS]""",
"""    state.setdefault("own_paths", []).append(own.tolist())
    sales = np.full(TOTAL_SELLING_PERIODS, np.nan)                       # v7.8x: our sales per day, for the rival forecast
    if demand_history is not None:
        dh = np.asarray(demand_history, dtype=float).ravel()[:TOTAL_SELLING_PERIODS]
        sales[:len(dh)] = dh
    state.setdefault("own_sales_paths", []).append(sales.tolist())
    del state["own_sales_paths"][:-RIVAL_PATH_SEASONS]
    del state["rival_paths"][:-RIVAL_PATH_SEASONS]"""),
("""    _store_rival_path(prices_history, state)
    _fit_rival_model(state)""", """    _store_rival_path(prices_history, state, demand_history)
    _fit_rival_model(state)"""),
("""    est = _rival_still_selling(period, path, state)
    if est is not None:
        share = RIVAL_INV_BLEND * est + (1.0 - RIVAL_INV_BLEND) * share
    return path, share""", """    est = _rival_still_selling(period, path, state)
    if est is not None:
        share = RIVAL_INV_BLEND * est + (1.0 - RIVAL_INV_BLEND) * share
    ml = _ml_rival_still_selling(period, state)
    if ml is not None:                                  # v7.8x: the trained model replaces both forecasts
        days_ml, p_ml = ml
        share = share.copy()
        share[days_ml] = p_ml
        share[T + 1] = p_ml[-1]
    return path, share


# -----------------------------------------------------------------------------
# v7.8x: XGBoost forecast of the rival's sell-out (rival_sellout_ml.py + rival_sellout_model.json)
# Trained on the rival's sell-out days in 9 tournaments (analytics/evaluations/v7.8/rival_soldout_xgb.py).
# -----------------------------------------------------------------------------
ML_RIVAL_SELLOUT = True
try:
    import os as _os, sys as _sys
    _here = _os.path.dirname(_os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.append(_here)                     # the platform puts all uploaded files in one directory
    import rival_sellout_ml as _RSML
except Exception:                                   # module not uploaded: keep the v7.8 forecast
    _RSML = None


def _ml_rival_still_selling(period, state):
    \"\"\"P(rival still selling on day d | selling today) for d > today from the trained model, or None.\"\"\"
    if not (ML_RIVAL_SELLOUT and _RSML is not None) or period >= TOTAL_SELLING_PERIODS:
        return None
    try:
        rp = state.get("rival_paths", [])
        sp = state.get("own_sales_paths", [])
        if len(rp) < _RSML.MIN_SEASONS or len(sp) != len(rp):
            return None
        now = state.get("ml_now") or {}
        if now.get("period") != period:
            return None
        return _RSML.still_selling(np.array(rp, dtype=float), np.array(sp, dtype=float), np.array(now["r"], dtype=float),
                                   np.array(now["p"], dtype=float), np.array(now["y"], dtype=float), period,
                                   int(state.get("last_season_seen", 1)))
    except Exception:
        return None


def _record_ml_now(period, prices_history, demand_history, state):
    \"\"\"v7.8x: this season's prices and our sales up to yesterday, for the rival forecast.\"\"\"
    r, pr, y = [], [], []
    if period > 1 and isinstance(prices_history, np.ndarray) and prices_history.ndim == 2 and prices_history.shape[0] >= 2:
        pr = np.asarray(prices_history[0, :period - 1], dtype=float)
        r = np.asarray(prices_history[1, :period - 1], dtype=float)
        cd = list(state.get("rival_cap_days", []))[:period - 1]
        caps = np.array(cd + [True] * max(0, period - 1 - len(cd)), dtype=bool)
        r = np.where(caps[:len(r)] & (r > 0) & (r < SERVER_SOLDOUT_PRICE_THRESHOLD), r, np.nan)
        if demand_history is not None:
            y = np.asarray(demand_history, dtype=float).ravel()[:period - 1]
    state["ml_now"] = {"period": period, "r": list(map(float, r)), "p": list(map(float, pr)), "y": list(map(float, y))}"""),
("""    _record_rival_capacity(period, competitor_has_capacity_current_period_in_current_season, state)
""", """    _record_rival_capacity(period, competitor_has_capacity_current_period_in_current_season, state)
    _record_ml_now(period, prices_historical_in_current_season, demand_historical_in_current_season, state)
"""),
]
for a, b in rep:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(os.path.join(ROOT, "analytics", "experiments", "duopoly_v78x.py"), "w").write(s)
print("written")
