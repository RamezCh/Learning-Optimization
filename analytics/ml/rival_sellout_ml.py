"""
rival_sellout_ml.py  (the platform takes one file: embed_model.py puts this code and the model into experiments/duopoly_v80x.py)
--------------------------------------------------------
XGBoost forecast of the rival's sell-out: P(rival still has seats on day d | it has seats on day t).

The same feature code is used to train the model (rival_sellout_train.py) and in
duopoly.py, so training and live use cannot drift apart. Everything is known on the morning of day t:
the rival's and our prices up to day t-1, our sales up to day t-1, and the last seasons of this match.

The model is stored in rival_sellout_model.json next to this file, or as text in the one-file upload. If xgboost or the model is missing, available() is False and duopoly.py keeps its own forecast.
"""
import os
import warnings
import numpy as np

FEAT = ["t", "d", "ahead", "season", "base", "hist_d", "hist_t", "so_last", "so_mean5", "so_sd5", "so_rate5",
        "r_today", "r_mean5", "r_vs_profile", "r_trend", "r_profile_t", "r_profile_d", "our_sold", "our_sold_vs_hist",
        "our_price_mean", "cheaper_share", "sales_rate_hist"]
MIN_SEASONS = 5          # past seasons of this match needed
T = 100

_BOOSTER = None
_TRIED = False


def available():
    global _BOOSTER, _TRIED
    if not _TRIED:
        _TRIED = True
        try:
            import xgboost as xgb
            b = xgb.Booster()
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rival_sellout_model.json")
            if os.path.exists(path):
                b.load_model(path)
            else:                                   # the platform may only take .py files: model text in a module
                import rival_sellout_model
                b.load_model(bytearray(rival_sellout_model.MODEL_JSON.encode("utf-8")))
            b.set_param({"nthread": 1})
            _BOOSTER = b
        except Exception:
            _BOOSTER = None
    return _BOOSTER is not None


def _nanmean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan


def features(rival_past, sales_past, r_now, p_now, y_now, t, season, days):
    """
    rival_past : (k, 100) rival price per day of the last k seasons, nan when the rival had no seats
    sales_past : (k, 100) our sales per day of the same seasons (nan rows allowed if unknown)
    r_now, p_now, y_now : this season's rival price, our price, our sales on days 1..t-1
    t, season  : today and the season number; days: target days d (> t)
    Returns an array (len(days), len(FEAT)).
    """
    rival_past = np.asarray(rival_past, dtype=float)
    sales_past = np.asarray(sales_past, dtype=float)
    sell = np.isfinite(rival_past)
    so = np.where((~sell).any(1), (~sell).argmax(1) + 1, 101).astype(float)
    hist = sell.mean(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prof = np.nanmedian(rival_past, axis=0)
    ok = np.isfinite(prof)
    idx = np.arange(T)
    prof = np.interp(idx, idx[ok], prof[ok]) if ok.any() else np.full(T, np.nan)
    sop = so[-5:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        our_hist = np.nanmean(np.cumsum(np.nan_to_num(sales_past), 1), 0) if sales_past.size else np.zeros(T)
    r_now = np.asarray(r_now, dtype=float); p_now = np.asarray(p_now, dtype=float); y_now = np.asarray(y_now, dtype=float)
    ti = t - 1
    r_last = float(r_now[-1]) if r_now.size else np.nan
    r5 = _nanmean(r_now[-5:])
    r_tr = (_nanmean(r_now[-5:]) - _nanmean(r_now[max(0, ti - 15):max(1, ti - 10)])) if ti >= 10 else 0.0
    sold = float(y_now.sum())
    n = min(len(p_now), len(r_now))
    with np.errstate(all="ignore"):
        cheaper = _nanmean(np.where(np.isfinite(r_now[:n]), (p_now[:n] < r_now[:n]).astype(float), np.nan)) if n else np.nan
    row = [t, 0, 0, season, 0, 0, hist[ti], so[-1], sop.mean(), sop.std(), float((sop <= 100).mean()),
           r_last, r5, r_last - (prof[ti - 1] if ti > 0 else prof[0]), r_tr, prof[ti], 0, sold,
           sold - (our_hist[ti - 1] if ti > 0 else 0.0), _nanmean(p_now) if p_now.size else np.nan, cheaper,
           float(np.nansum(sales_past) / max(1, sales_past.shape[0]) / T) if sales_past.size else np.nan]
    days = np.asarray(days, dtype=int)
    X = np.tile(np.array(row, dtype=float), (len(days), 1))
    di = days - 1
    X[:, 1] = days
    X[:, 2] = days - t
    X[:, 4] = np.clip(hist[di] / max(hist[ti], 1e-6), 0.0, 1.0)
    X[:, 5] = hist[di]
    X[:, 16] = prof[di]
    return X


def still_selling(rival_past, sales_past, r_now, p_now, y_now, t, season):
    """P(rival still selling on day d | selling on day t) for d = t+1..100, or None."""
    if not available() or np.asarray(rival_past).shape[0] < MIN_SEASONS or t >= T:
        return None
    days = np.arange(t + 1, T + 1)
    X = features(rival_past, sales_past, r_now, p_now, y_now, t, season, days)
    p = _BOOSTER.inplace_predict(X.astype(np.float32))
    return days, np.clip(np.minimum.accumulate(p), 0.0, 1.0)      # cannot get more likely further ahead
