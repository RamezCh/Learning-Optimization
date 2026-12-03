"""
Airline Duopoly Competition (v8.0): demand model -> rival model -> dynamic programming -> price.

One pricing path for every day of every season:

1. Demand model (choice model with Poisson arrivals), fitted by maximum likelihood on our own sales:
       lambda_t(p, r) = n * exp(k * tau) * exp(b (m - p)) / (1 + exp(b (m - p)) + exp(b (m - r)))
   From day 1 it starts at the typical market of earlier tournaments (median of 841 fitted matches) and a prior
   keeps the estimates there while data are few. Refit every 5 days until day 50 of season 1, then every 25 days
   and after each season. m <= $150 (course rule).
2. Rival model, from the rival's past seasons in this match:
   - forecast path: median price per day + today's gap decaying with the fitted AR(1) factor,
   - P(rival still has seats on day d): share of past seasons, or (after 2 rival sell-outs) its estimated
     remaining seats,
   - response to our price, two tests (both by least squares):
     so that the day-of-season trend both prices share does not count as a reaction:
     a. link, on day-to-day changes: (rival_t - rival_{t-1}) = b (ours_{t-1} - ours_{t-2}). If this alone explains
        the rival (R^2 >= 0.8, b in [0.3, 1.5]) it follows a fixed rule of our price: a copier, an undercutter
        ($2 below us), ... -> slope s = b.
     b. otherwise reaction, on deviations from each side's median price per day (y rival, x us):
        y_t = c1 y_{t-1} + c2 y_{t-2} + b x_{t-1}; if b is significant (t >= 4) in the fits after two seasons in a
        row, s = b / (1 - c1 - c2) in [0, 1] (mean of the two fits).
     With a slope s: rival(p, day) = forecast(day) + s (p - our typical price(day)).
3. Dynamic programming over days x seats left (Bellman equation), rival price from 2, demand from 1:
       V_t(s) = max_p sum_d P(D_t = d | p) [p min(d, s) + V_{t+1}(s - min(d, s))],  V_101 = 0.
   Rebuilt every 10 days. Today's price: the same equation solved for today only, averaged over the rival's
   recent forecast errors (a $1 grid, then a scalar solver). When the rival is sold out the DP has no rival.
4. Price floor: $18, or $5 where the fitted willingness to pay m is below $25 (and the rival does not follow us).
5. Exploration: if our price hardly moved last season (sd < $1.50), one day a week it is $8 higher, so the demand
   model keeps seeing price variation.

v8.0 replaces the hand-made layer of v7.3 (booking curve, regression with regime presets, low-demand test, guards,
late-season clearance, low-sales breaker, $58 hold, $25 clamp), the separate "seats not scarce" price, the
copier branch and the cooperative offers. History: ALGORITHM_CHANGES.md.
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
SEATS: int = 80
DAYS: int = 100
MAX_PRICE: float = 100.0
FLOOR: float = 18.0                      # usual lowest price
LOW_FLOOR: float = 5.0                   # lowest price in markets whose buyers will not pay $18 ...
LOW_FLOOR_M: float = 25.0                # ... i.e. fitted willingness to pay m below $25
SOLDOUT_THRESHOLD: float = 200.0         # the server posts prices >= this for a sold-out rival
TERMINAL_SOLDOUT_PRICE: float = 130.0    # our price once we are sold out
DEFAULT_RIVAL_PRICE: float = 50.0

# Demand model: theta = [ln n, ln m, ln b, k]
LOGIT_PRIOR: Tuple[float, float, float, float] = (0.063, 3.837, -1.331, 0.643)   # n 1.07, m $46.4, b 0.264, k 0.64
LOGIT_PRIOR_WEIGHT: Tuple[float, float, float, float] = (0.73, 2.26, 0.96, 5.0)   # 1 / (2 sd^2), robust sd of the 841 fits (k: 5)
LOGIT_WINDOW: int = 3000                 # days of own data used
LOGIT_M_MAX: float = 150.0
FIT_EARLY_EVERY: int = 5                 # refit interval while data are few (season 1, days <= 50)
FIT_EARLY_UNTIL: int = 50
FIT_EVERY: int = 25                      # refit interval afterwards
FIT_MIN_DAYS: int = 5                    # days of data before the first refit

# Dynamic programming
DP_PRICE_GRID = np.arange(LOW_FLOOR, MAX_PRICE + 0.01, 1.0)
DP_KMAX: int = 7                         # P(D >= 7) lumped into 7
DP_REFRESH_DAYS: int = 10
FACT = np.array([1, 1, 2, 6, 24, 120, 720, 5040], dtype=float)[:DP_KMAX + 1]

# Rival model
RIVAL_SEASONS: int = 10                  # seasons of prices kept
RIVAL_MIN_SEASONS: int = 2               # seasons before the per-day forecast is used
RIVAL_ERR_WINDOW: int = 60               # forecast errors kept (days)
RIVAL_ERR_MIN: int = 20
RIVAL_INV_MIN_SEASONS: int = 2           # rival sell-outs needed to calibrate its remaining-seat estimate
LINK_MIN_R2: float = 0.8                 # rival_t = a + b ours_{t-1} explains the rival: fixed rule
LINK_MIN_DAYS: int = 30
REACT_MIN_DAYS: int = 100
REACT_MIN_T: float = 4.0
REACT_MIN_S: float = 0.2
REACT_MIN_X_SD: float = 1.0
FOLLOWER_SLOPE: float = 0.5              # response slope from which the rival counts as a follower (no $5 floor)
EXPLORE_STEP: float = 8.0                # if our price hardly moved last season (sd < $1.50), one day a week $8 higher,
EXPLORE_SD: float = 1.5                  # so the demand model sees price variation (else a wrong price sensitivity
                                         # is never corrected: two copies at $18 in a thin market)


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
def p(
    current_selling_season: int,
    selling_period_in_current_season: int,
    prices_historical_in_current_season: Union[np.ndarray, List[float], None],
    demand_historical_in_current_season: Union[np.ndarray, List[int], None],
    competitor_has_capacity_current_period_in_current_season: bool,
    information_dump: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Price for today. prices: 2 x (t-1) array [ours; rival], demand: our sales per day so far."""
    state = _state(information_dump, current_selling_season)
    season, day = current_selling_season, selling_period_in_current_season
    prices = _as_prices(prices_historical_in_current_season)
    sold = np.asarray(demand_historical_in_current_season if demand_historical_in_current_season is not None else [],
                      dtype=float)

    if state["season"] != season:
        _start_season(season, state)
    if day > DAYS:
        _end_season(prices, sold, state)
        return DEFAULT_RIVAL_PRICE, state

    _record_rival_capacity(day, bool(competitor_has_capacity_current_period_in_current_season), state)
    _observe_yesterday(day, prices, sold, state)
    if _refit_due(season, day):
        _fit_demand(state)

    seats = SEATS - int(sold.sum())
    if seats <= 0:
        price = TERMINAL_SOLDOUT_PRICE
    elif not competitor_has_capacity_current_period_in_current_season:
        price = _monopoly_price(day, seats, state)
    else:
        price = _duopoly_price(day, seats, prices, state)
        if _explore_today(day, state):
            price = min(MAX_PRICE, price + EXPLORE_STEP)
    state["my_last_price"] = price
    return float(price), state


def _state(dump, season):
    if isinstance(dump, dict) and dump.get("version") == "v8":
        return dump
    return {
        "version": "v8", "season": season, "closed": None,
        "history": [],                          # [our price, rival price - ours, tau, seats sold] per day
        "theta": list(LOGIT_PRIOR), "fits": 0,
        "my_last_price": DEFAULT_RIVAL_PRICE, "rival_last_price": DEFAULT_RIVAL_PRICE, "rival_recent": [],
        "rival_cap_days": [], "rival_paths": [], "own_paths": [], "rival_model": None,
        "rival_fc": None, "rival_fc_errors": [], "rinv_cum": 0.0,
    }


def _as_prices(prices):
    if isinstance(prices, np.ndarray) and prices.ndim == 2 and prices.shape[0] >= 2:
        return prices.astype(float)
    return np.zeros((2, 0))


def _start_season(season, state):
    state["season"] = season
    state["rival_recent"], state["rival_cap_days"], state["rinv_cum"] = [], [], 0.0
    state["rival_fc"] = None
    state.pop("dp_cache", None)
    state.pop("mono_cache", None)


def _end_season(prices, sold, state):
    """Day 101: refit the demand model, store this season's prices, refit the rival model (once per season)."""
    if state["closed"] == state["season"]:
        return
    state["closed"] = state["season"]
    _fit_demand(state)
    _store_paths(prices, state)
    _fit_rival_model(state)


def _explore_today(day, state):
    if not state["own_paths"] or day % 7 != 3 or day > DAYS - 5:
        return False
    last = np.asarray(state["own_paths"][-1], dtype=float)
    last = last[np.isfinite(last)]
    return len(last) > 20 and float(np.std(last)) < EXPLORE_SD


def _refit_due(season, day):
    if season == 1 and day <= FIT_EARLY_UNTIL:
        return day > FIT_MIN_DAYS and day % FIT_EARLY_EVERY == 1
    return day % FIT_EVERY == 0


# -----------------------------------------------------------------------------
# Data of yesterday
# -----------------------------------------------------------------------------
def _record_rival_capacity(day, has_capacity, state):
    days = state["rival_cap_days"]
    while len(days) < day - 1:
        days.append(True)
    if len(days) == day - 1:
        days.append(has_capacity)


def _rival_was_selling(day, state):
    days = state["rival_cap_days"]
    return bool(days[day - 1]) if 1 <= day <= len(days) else True


def _observe_yesterday(day, prices, sold, state):
    """Log yesterday's sale for the demand model (not on days the rival was sold out), track rival prices,
    forecast errors and the rival's estimated sales."""
    if day <= 1 or prices.shape[1] == 0:
        return
    ours, rival = float(prices[0, -1]), float(prices[1, -1])
    if not (0.0 < rival < SOLDOUT_THRESHOLD):
        return
    state["rival_last_price"] = rival
    state["rival_recent"] = (state["rival_recent"] + [rival])[-15:]
    selling = _rival_was_selling(day - 1, state)
    tau = (day - 2) / float(DAYS - 1)
    fc = state.get("rival_fc")
    if fc and fc[0] == day - 1 and selling:
        state["rival_fc_errors"] = (state["rival_fc_errors"] + [rival - fc[1]])[-RIVAL_ERR_WINDOW:]
    if selling and ours < SOLDOUT_THRESHOLD and len(sold):
        state["history"].append([ours, rival - ours, tau, float(sold[-1])])
        del state["history"][:-LOGIT_WINDOW]
        if state["fits"] > 0:
            state["rinv_cum"] += float(_rival_rate(state["theta"], rival, ours, tau))


# -----------------------------------------------------------------------------
# 1. Demand model
# -----------------------------------------------------------------------------
def _rate(theta, price, rival, tau):
    """Expected seats per day for us (vectorised over price, rival, tau)."""
    ln_n, ln_m, ln_b, k = theta
    b, m = np.exp(ln_b), np.exp(ln_m)
    ours = np.exp(np.clip(b * (m - price), -50.0, 50.0))
    theirs = np.exp(np.clip(b * (m - rival), -50.0, 50.0))
    return np.exp(ln_n + k * tau) * ours / (1.0 + ours + theirs)


def _rival_rate(theta, rival, ours, tau):
    """The rival's expected seats per day in the same model (roles swapped)."""
    return _rate(theta, rival, ours, tau)


def _fit_demand(state):
    """Poisson maximum likelihood with a prior around the typical market, m <= $150."""
    data = np.array(state["history"][-LOGIT_WINDOW:], dtype=float)
    if len(data) < FIT_MIN_DAYS:
        return
    price, rival, tau, sold = data[:, 0], data[:, 0] + data[:, 1], data[:, 2], data[:, 3]
    prior, weight = np.array(LOGIT_PRIOR), np.array(LOGIT_PRIOR_WEIGHT)

    def neg_log_lik(theta):
        lam = _rate(theta, price, rival, tau) + 1e-12
        over = max(0.0, theta[1] - np.log(LOGIT_M_MAX))
        return float(-(sold * np.log(lam) - lam).sum() + (weight * (theta - prior) ** 2).sum() + 1e4 * over ** 2)

    try:
        res = minimize(neg_log_lik, np.array(state["theta"]), method="Nelder-Mead",
                       options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-3})
        if np.all(np.isfinite(res.x)):
            state["theta"] = [float(v) for v in res.x]
            state["fits"] += 1
    except Exception:
        pass


def _floor(state, theta=None):
    """$5 where the fitted willingness to pay is below $25 (unless the rival follows us down), else $18."""
    theta = state["theta"] if theta is None else theta
    if state.get("fits", 0) == 0 or np.exp(theta[1]) >= LOW_FLOOR_M:
        return FLOOR
    resp = _rival_response(state)
    if resp is not None and resp[1] >= FOLLOWER_SLOPE:
        return FLOOR
    return LOW_FLOOR


# -----------------------------------------------------------------------------
# 2. Rival model
# -----------------------------------------------------------------------------
def _store_paths(prices, state):
    if prices.shape[1] < DAYS:
        return
    own, rival = prices[0, :DAYS], prices[1, :DAYS]
    days = (list(state["rival_cap_days"]) + [True] * DAYS)[:DAYS]
    selling = np.array(days, dtype=bool) & (rival > 0.0) & (rival < SOLDOUT_THRESHOLD)
    _calibrate_rival_inventory(own, rival, selling, state)
    state["rival_paths"] = (state["rival_paths"] + [np.where(selling, rival, np.nan).tolist()])[-RIVAL_SEASONS:]
    state["own_paths"] = (state["own_paths"] + [np.where(own < TERMINAL_SOLDOUT_PRICE - 1.0, own, np.nan).tolist()])[-RIVAL_SEASONS:]


def _fit_rival_model(state):
    """Per-day profile, AR(1) factor, selling share, and the two response tests."""
    paths = np.array(state["rival_paths"], dtype=float)
    if paths.ndim != 2 or paths.shape[0] < RIVAL_MIN_SEASONS:
        return
    seen = np.isfinite(paths)
    has = seen.any(axis=0)
    if has.sum() < 10:
        return
    days = np.arange(DAYS)
    with np.errstate(all="ignore"):
        med = np.array([np.median(paths[seen[:, d], d]) if has[d] else np.nan for d in days])
    profile = np.interp(days, days[has], med[has])
    gap = paths - profile[None, :]
    x, y = gap[:, :-1].ravel(), gap[:, 1:].ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    phi = float(np.clip((x[ok] * y[ok]).sum() / max(1e-9, (x[ok] ** 2).sum()), 0.0, 1.0)) if ok.sum() > 20 else 0.0
    own = np.array(state["own_paths"], dtype=float)
    own_seen = np.isfinite(own)
    own_med = np.array([np.median(own[own_seen[:, d], d]) if own_seen[:, d].any() else np.nan for d in days])
    good = np.isfinite(own_med)
    own_profile = np.interp(days, days[good], own_med[good]) if good.any() else profile.copy()
    prev = (state.get("rival_model") or {}).get("reaction")
    state["rival_model"] = {
        "profile": profile.tolist(), "phi": phi, "share": seen.mean(axis=0).tolist(),
        "range": [float(np.nanmin(paths)), float(np.nanmax(paths))], "own_profile": own_profile.tolist(),
        "link": _link_test(own, paths), "reaction": _reaction_test(own, paths), "reaction_prev": prev,
    }


def _deviations(own, riv):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return own - np.nanmedian(own, axis=0)[None, :], riv - np.nanmedian(riv, axis=0)[None, :]


def _link_test(own, riv):
    """
    Least squares on day-to-day changes:  (rival_t - rival_{t-1}) = b (ours_{t-1} - ours_{t-2}). Changes remove the
    day-of-season trend both prices share. Returns {"b", "r2"} if this explains the rival (R^2 >= 0.8).
    """
    if own.shape != riv.shape:
        return None
    dy, dx = np.diff(riv, axis=1)[:, 1:].ravel(), np.diff(own, axis=1)[:, :-1].ravel()
    ok = np.isfinite(dy) & np.isfinite(dx)
    if ok.sum() < LINK_MIN_DAYS or (np.abs(dx[ok]) > 0.3).sum() < LINK_MIN_DAYS // 3:
        return None
    b = float((dx[ok] * dy[ok]).sum() / max(1e-9, (dx[ok] ** 2).sum()))
    sst = float((dy[ok] ** 2).sum())
    r2 = 1.0 - float(((dy[ok] - b * dx[ok]) ** 2).sum()) / sst if sst > 1e-9 else 0.0
    if r2 < LINK_MIN_R2 or not (0.3 <= b <= 1.5):
        return None
    return {"b": b, "r2": r2}


def _reaction_test(own, riv):
    """
    Deviations from both day profiles, least squares y_t = c1 y_{t-1} + c2 y_{t-2} + b x_{t-1} (y rival, x us).
    The rival's own lags absorb our reaction to it. Returns dict(s, t) or None.
    """
    if own.shape != riv.shape:
        return None
    x, y = _deviations(own, riv)
    yt, yl, yl2, xl = y[:, 2:].ravel(), y[:, 1:-1].ravel(), y[:, :-2].ravel(), x[:, 1:-1].ravel()
    ok = np.isfinite(yt) & np.isfinite(yl) & np.isfinite(yl2) & np.isfinite(xl)
    n = int(ok.sum())
    if n < REACT_MIN_DAYS or float(np.std(xl[ok])) < REACT_MIN_X_SD:
        return None
    X = np.c_[yl[ok], yl2[ok], xl[ok]]
    XtX = X.T @ X
    if np.linalg.cond(XtX) > 1e8:
        return None
    coef = np.linalg.solve(XtX, X.T @ yt[ok])
    resid = yt[ok] - X @ coef
    se_b = float(np.sqrt(max(float(resid @ resid) / max(1, n - 3), 1e-12) * np.linalg.inv(XtX)[2, 2]))
    c, b = float(coef[0] + coef[1]), float(coef[2])
    return {"s": float(np.clip(b / max(0.05, 1.0 - min(c, 0.95)), 0.0, 1.0)), "t": float(np.clip(b / se_b, -1e6, 1e6))}


def _rival_response(state):
    """
    (intercept by day, slope s, lo, hi): rival(p, day) = forecast(day) + s (p - our typical price(day)), or None.
    Link (a fixed rule) first; else a reaction significant in two fits in a row.
    """
    model = state.get("rival_model") or {}
    if not model:
        return None
    lo, hi = model["range"]
    r, prev = model.get("reaction"), model.get("reaction_prev")
    sig = lambda z: bool(z) and z["t"] >= REACT_MIN_T and z["s"] >= REACT_MIN_S
    if model.get("link"):
        s = model["link"]["b"]
    elif sig(r) and sig(prev):
        s = 0.5 * (r["s"] + prev["s"])
    else:
        return None
    a = np.empty(DAYS + 2)
    a[1:DAYS + 1] = np.asarray(model["profile"]) - s * np.asarray(model["own_profile"])
    a[0], a[-1] = a[1], a[DAYS]
    return (a, s, lo, hi)


def _forecast_rival_path(day, state):
    """Rival price for every day (index = day) and P(still selling on that day | selling today)."""
    recent, last = state["rival_recent"], float(state["rival_last_price"])
    model = state.get("rival_model")
    path = np.full(DAYS + 2, float(np.mean(recent[-5:])) if recent else last)
    share = np.ones(DAYS + 2)
    if not model:
        return path, share
    profile = np.r_[np.nan, model["profile"], model["profile"][-1]]
    here = min(max(day - 1, 1), DAYS) if (recent and day > 1) else min(max(day, 1), DAYS)
    today = last if (recent and day > 1) else float(profile[here])
    idx = np.arange(DAYS + 2)
    path = profile + model["phi"] ** np.maximum(1, idx - here) * (today - profile[here])
    path[0] = path[1]
    path = np.clip(path, 0.1, SOLDOUT_THRESHOLD - 1.0)
    sell = np.r_[1.0, model["share"], model["share"][-1]]
    share = np.where(idx > day, np.clip(sell / max(sell[min(max(day, 1), DAYS)], 1e-6), 0.0, 1.0), 1.0)
    est = _rival_still_selling(day, path, state)
    return path, (est if est is not None else share)


def _calibrate_rival_inventory(own, rival, selling, state):
    """End of season: scale of our estimate of the rival's sales (80 seats on the day it sold out)."""
    if state["fits"] == 0:
        return
    tau = np.arange(DAYS) / float(DAYS - 1)
    ours = np.where(own < SOLDOUT_THRESHOLD, own, 1000.0)
    rate = np.where(selling, _rival_rate(state["theta"], np.where(selling, rival, 1000.0), ours, tau), 0.0)
    out = np.where(~selling)[0]
    gone = out[out > 0]
    if len(gone) and selling[:gone[0]].all() and not selling[gone[0]:].any():
        if rate[:gone[0]].sum() > 5.0:
            state["rinv_ratios"] = (state.get("rinv_ratios", []) + [SEATS / rate[:gone[0]].sum()])[-10:]
    elif selling.all() and rate.sum() > 5.0:
        state["rinv_bounds"] = (state.get("rinv_bounds", []) + [SEATS / rate.sum()])[-10:]


def _rival_still_selling(day, path, state):
    """P(rival still has seats on day d) from its estimated sales so far and later (after 2 rival sell-outs)."""
    ratios = state.get("rinv_ratios", [])
    if state["fits"] == 0 or len(ratios) < RIVAL_INV_MIN_SEASONS:
        return None
    rho = float(np.clip(np.median(ratios), 0.3, 3.0))
    bounds = state.get("rinv_bounds", [])
    if len(bounds) >= 2:
        rho = min(rho, float(np.clip(np.median(bounds), 0.3, 3.0)))
    idx = np.arange(DAYS + 2)
    tau = np.clip((idx - 1) / float(DAYS - 1), 0.0, 1.0)
    ours = float(state["my_last_price"])
    rate = _rival_rate(state["theta"], path, ours if ours < SOLDOUT_THRESHOLD else 1000.0, tau)
    rate[:max(day, 0)] = 0.0
    later = np.concatenate([[0.0], np.cumsum(rate)[:-1]])
    past = rho * state["rinv_cum"]
    now = max(poisson.cdf(SEATS - 1, past), 1e-6)
    share = np.clip(poisson.cdf(SEATS - 1, past + rho * later) / now, 0.0, 1.0)
    share[:day + 1] = 1.0
    return share


def _rival_today(day, state):
    """Rival price scenarios for today: yesterday's price plus its recent forecast errors."""
    today = float(state["rival_last_price"])
    state["rival_fc"] = [day, today]
    errors = state["rival_fc_errors"]
    if len(errors) < RIVAL_ERR_MIN:
        return np.array([today])
    return np.clip(today + np.asarray(errors[-RIVAL_ERR_WINDOW:]), 0.1, SOLDOUT_THRESHOLD - 1.0)


# -----------------------------------------------------------------------------
# 3. Dynamic programming
# -----------------------------------------------------------------------------
def _pmf(lam):
    """P(D = k), k = 0..KMAX (tail lumped into KMAX), one row per rate."""
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    k = np.arange(DP_KMAX + 1)
    pmf = np.exp(-lam)[:, None] * lam[:, None] ** k[None, :] / FACT[None, :]
    pmf[:, -1] = np.maximum(0.0, 1.0 - pmf[:, :-1].sum(axis=1))
    return pmf


def _dp_values(theta, rival, start_day, share=None, response=None, floor=FLOOR):
    """
    Bellman equation backwards from day 100. rival: price per day (array indexed by day) or one price;
    share: P(rival still selling) per day (else we are alone); response: rival price as a function of ours.
    Returns V[t][s] and the policy POL[t][s].
    """
    seats = np.arange(SEATS + 1)
    k = np.arange(DP_KMAX + 1)
    sold = np.minimum(k[None, :], seats[:, None])
    left = seats[:, None] - sold
    rival_by_day = np.broadcast_to(np.asarray(rival, dtype=float), (DAYS + 2,)) if np.ndim(rival) == 0 else rival
    V, POL = np.zeros((DAYS + 2, SEATS + 1)), np.zeros((DAYS + 2, SEATS + 1))
    allowed = DP_PRICE_GRID >= floor
    for t in range(DAYS, start_day - 1, -1):
        tau = (t - 1) / float(DAYS - 1)
        r = rival_by_day[t]
        if response is not None:
            a = response[0][t] if np.ndim(response[0]) else response[0]
            r = np.clip(a + response[1] * DP_PRICE_GRID, response[2], response[3])
        pmf = _pmf(_rate(theta, DP_PRICE_GRID, r, tau))
        if share is not None and share[t] < 0.999:
            pmf = share[t] * pmf + (1.0 - share[t]) * _pmf(_rate(theta, DP_PRICE_GRID, 1000.0, tau))
        total = DP_PRICE_GRID[:, None] * (pmf @ sold.T) + pmf @ V[t + 1][left].T
        total[~allowed] = -np.inf
        V[t], POL[t] = total.max(axis=0), DP_PRICE_GRID[total.argmax(axis=0)]
    return V, POL


def _duopoly_price(day, seats, prices, state):
    """DP with the rival's forecast (and response, if any); today's price from the one-day problem."""
    theta = np.array(state["theta"])
    floor = _floor(state)
    response = _rival_response(state)
    key = (state["season"], tuple(state["theta"]), floor, None if response is None else
           (tuple(np.round(np.atleast_1d(response[0]), 3)),) + tuple(response[1:]))
    cache = state.get("dp_cache")
    if cache is None or cache["key"] != key or day - cache["day"] >= DP_REFRESH_DAYS:
        path, share = _forecast_rival_path(day, state)
        V, POL = _dp_values(theta, path, day, share, response, floor)
        cache = {"key": key, "day": day, "V": V, "POL": POL}
        state["dp_cache"] = cache
    if response is not None:
        return float(cache["POL"][day][seats])
    return _price_today(day, seats, _rival_today(day, state), cache["V"][day + 1], theta, floor)


def _monopoly_price(day, seats, state):
    """Rival sold out: DP with no rival for the rest of the season."""
    cache = state.get("mono_cache")
    if cache is None or cache["theta"] != state["theta"]:
        _, POL = _dp_values(np.array(state["theta"]), 1000.0, day, floor=_floor(state))
        cache = {"theta": list(state["theta"]), "POL": POL}
        state["mono_cache"] = cache
    return float(cache["POL"][day][seats]) or float(_floor(state))


def _price_today(day, seats, rivals, value_tomorrow, theta, floor):
    """max_p E[p min(D, s) + V_{t+1}(s - min(D, s))], averaged over the rival scenarios: $1 grid, then a solver."""
    tau = (day - 1) / float(DAYS - 1)
    k = np.arange(DP_KMAX + 1)
    sold = np.minimum(k, seats)
    future = value_tomorrow[seats - sold]

    def pmf_of(prices):
        prices = np.atleast_1d(prices)
        lam = _rate(theta, prices[:, None], rivals[None, :], tau).ravel()
        return _pmf(lam).reshape(len(prices), len(rivals), -1).mean(axis=1)

    on_grid = np.einsum("pk,pk->p", pmf_of(DP_PRICE_GRID), DP_PRICE_GRID[:, None] * sold[None, :] + future[None, :])
    on_grid[DP_PRICE_GRID < floor] = -np.inf
    start = float(DP_PRICE_GRID[int(np.argmax(on_grid))])
    try:
        res = minimize_scalar(lambda q: -float(pmf_of(q)[0] @ (q * sold + future)), method="bounded",
                              bounds=(max(floor, start - 1.0), min(MAX_PRICE, start + 1.0)), options={"xatol": 0.02})
        if np.isfinite(res.x) and -res.fun >= on_grid.max() - 1e-9:
            return round(float(res.x), 1)
    except Exception:
        pass
    return start
