# -----------------------------------------------------------------------------
# Rivals that answer our price ONE DAY LATER: r_t = profile_t + c (r_{t-1} - profile) + b (p_{t-1} - our profile).
# v7.3 plans as if such a rival moved on the same day, so undercutting never pays. With the delay in the DP (state: day,
# seats, the rival price we expect today) today's price sells against a rival that has not answered yet, and its effect on
# tomorrow's rival price is priced in.
# -----------------------------------------------------------------------------
LAG_DP = True
LAG_MIN_B, LAG_MIN_T, LAG_MIN_R2 = 0.25, 6.0, 0.05     # share of our price move the rival copies; its t value; variance that OUR price
                                                          # explains on top of the rival's own yesterday price
LAG_LEVELS = 15


def _fit_lag_model(own, riv, prev):
    try:
        own, riv = np.asarray(own, dtype=float), np.asarray(riv, dtype=float)
        if own.shape != riv.shape or own.shape[0] < 3:
            return None
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); py, px = np.nanmedian(riv, axis=0), np.nanmedian(own, axis=0)
        days = np.arange(len(py)); f = lambda v: np.interp(days, days[np.isfinite(v)], v[np.isfinite(v)])
        py, px = f(py), f(px)
        y, x = riv - py, own - px
        Y, y1, x1 = y[:, 1:].ravel(), y[:, :-1].ravel(), x[:, :-1].ravel()
        ok = np.isfinite(Y) & np.isfinite(y1) & np.isfinite(x1)
        if ok.sum() < 150 or np.std(x1[ok]) < 1.0:
            return None
        X = np.c_[y1[ok], x1[ok]]; inv = np.linalg.inv(X.T @ X); coef = inv @ X.T @ Y[ok]; e = Y[ok] - X @ coef
        e0 = Y[ok] - y1[ok] * ((y1[ok] @ Y[ok]) / max(1e-9, y1[ok] @ y1[ok]))          # without our price
        tval = coef[1] / np.sqrt(max(1e-9, e.var()) * inv[1, 1])
        sig = bool(coef[1] >= LAG_MIN_B and tval >= LAG_MIN_T and (e0.var() - e.var()) / max(1e-9, Y[ok].var()) >= LAG_MIN_R2)
        return {"py": py.tolist(), "px": px.tolist(), "c": float(np.clip(coef[0], 0.0, 0.95)), "b": float(np.clip(coef[1], 0.0, 1.0)),
                "e": np.quantile(e, [0.1, 0.3, 0.5, 0.7, 0.9]).tolist(), "lo": float(np.nanmin(riv)), "hi": float(np.nanquantile(riv, 0.95)),
                "top": float(np.nanquantile(own, 0.98)),          # never plan with own prices above those we have charged
                "sig": sig, "use": bool(sig and prev and prev.get("sig"))}
    except Exception:
        return None


def _lag_dp_price(period, seats_left, state):
    lm = state.get("lag_model")
    if not (LAG_DP and lm and lm["use"] and state.get("logit_fitted", False)):
        return None
    try:
        T, S = TOTAL_SELLING_PERIODS, DEFAULT_TOTAL_CAPACITY
        py, px = np.r_[lm["py"][0], lm["py"], lm["py"][-1]], np.r_[lm["px"][0], lm["px"], lm["px"][-1]]
        b, c, e = lm["b"], lm["c"], np.array(lm["e"]); lo, hi = lm["lo"], max(lm["hi"], lm["lo"] + 1.0)
        theta, floor = np.array(state["logit_theta"]), _price_floor(state)
        fact = np.array([1, 1, 2, 6, 24, 120, 720, 5040], dtype=float); K = np.arange(8); seats = np.arange(S + 1)
        levels = np.linspace(lo, hi, LAG_LEVELS)
        def table(grid, R, t, Vn):                            # value of every (price, expected rival price, seats)
            tau = (t - 1) / float(T - 1)
            lam = _logit_rate(theta, grid[:, None, None], np.maximum(0.1, R[None, :, None] + e[None, None, :]), tau).mean(axis=2)
            pmf = np.exp(-lam)[..., None] * lam[..., None] ** K / fact; pmf[..., -1] = np.maximum(0.0, 1.0 - pmf[..., :-1].sum(-1))
            nxt = np.clip(py[t + 1] + c * (R[None, :] - py[t]) + b * (grid[:, None] - px[t]), lo, hi)
            pos = (nxt - lo) / (hi - lo) * (LAG_LEVELS - 1); i = np.minimum(pos.astype(int), LAG_LEVELS - 2); w = (pos - i)[..., None]
            V = (1 - w) * Vn[i] + w * Vn[i + 1]
            tot = np.zeros(V.shape)
            for k in K:
                sold = np.minimum(k, seats); tot += pmf[..., k, None] * (grid[:, None, None] * sold + V[..., seats - sold])
            return tot
        cache = state.get("lag_cache"); key = (state.get("last_season_seen"), period >= 50, floor)
        if cache is None or cache["key"] != key:
            grid = np.arange(floor, max(lm["top"], floor + 10.0) + 0.01, 2.0)
            share = np.ones(T + 2) if state.get("last_season_seen", 1) < 3 else np.asarray(_forecast_rival_path(period, state)[1], dtype=float)
            V = np.zeros((T + 2, LAG_LEVELS, S + 1)); Vm = np.zeros((T + 2, S + 1))
            if share[T] < 0.999:
                Vm = _dp_values(theta, 1000.0, period, floor=floor, mono=_mono_scale(state))[0]
            for t in range(T, period, -1):
                v = table(grid, levels, t, V[t + 1]).max(axis=0)
                gone = 1.0 - min(1.0, share[t] / max(share[t - 1], 1e-9))
                V[t] = (1 - gone) * v + gone * Vm[t][None, :]
            cache = {"key": key, "V": V, "from": period}; state["lag_cache"] = cache
        if period < cache["from"]:
            return None
        if period == 1 or not state.get("rival_recent_prices"):
            R = py[1]
        else:
            mine = state.get("my_last_price", px[period - 1]); mine = mine if mine < TERMINAL_SOLDOUT_PRICE - 1 else px[period - 1]
            R = py[period] + c * (state.get("rival_last_price", py[period - 1]) - py[period - 1]) + b * (mine - px[period - 1])
        fine = np.arange(floor, max(lm["top"], floor + 10.0) + 0.01, 0.5)
        val = table(fine, np.array([np.clip(R, lo, hi)]), period, cache["V"][period + 1])[:, 0, seats_left]
        return float(fine[int(np.argmax(val))])
    except Exception:
        return None
