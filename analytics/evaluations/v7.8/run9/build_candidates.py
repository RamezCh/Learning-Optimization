"""Builds candidate algorithms from v7.8 (duopoly.py) and v7.8x (one-file XGBoost version).
 two-state DP : the DP plans with two states, "rival still selling" and "rival sold out" (it stays sold out). v7.8 mixes
                both demands independently every day, so a day-60 plan does not know whether the rival is gone.
 scenarios    : on future days the DP averages demand over the rival prices of the last seasons (not only the median)."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
OLD_CALL = "        V, POL = _dp_values(np.array(state[\"logit_theta\"]), rival, period, share, react=follower, floor=floor, mono=mono)\n"
NEW_CALL = """        if TWO_STATE_DP or RIVAL_SCENARIOS:
            V, POL = _dp_two_state(np.array(state["logit_theta"]), rival, period, share, follower, floor, mono,
                                   _rival_deviations(period, state) if (RIVAL_SCENARIOS and follower is None) else None)
        else:
            V, POL = _dp_values(np.array(state["logit_theta"]), rival, period, share, react=follower, floor=floor, mono=mono)
"""
FUNCS = '''TWO_STATE_DP = %s
RIVAL_SCENARIOS = %s


def _rival_deviations(period, state):
    """(days 0..101, seasons): how far the rival was from its day profile in each stored season, scaled by how much of
    today's gap is forgotten by that day (AR(1)); nan where it was sold out."""
    model, paths = state.get("rival_model"), np.array(state.get("rival_paths", []), dtype=float)
    if not model or paths.ndim != 2 or paths.shape[0] < 3:
        return None
    dev = (paths - np.asarray(model["profile"], dtype=float)[None, :]).T            # (100, seasons)
    dev = np.vstack([dev[:1], dev, dev[-1:]])                                       # index = day
    ahead = np.maximum(1, np.arange(dev.shape[0]) - period + 1)
    return dev * np.sqrt(np.clip(1.0 - model["phi"] ** (2.0 * ahead), 0.0, 1.0))[:, None]


def _dp_two_state(theta, rival, start_day, share, react, floor, mono, dev):
    """Like _dp_values, with the state "rival sold out" kept apart. Returns W, POL: W[t][s] = value on the morning of day
    t before we see whether the rival is still selling (given it sold on day t - 1), POL = price while it sells."""
    T, S = TOTAL_SELLING_PERIODS, DEFAULT_TOTAL_CAPACITY
    fact = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880], dtype=float)[:DP_KMAX + 1]
    seats = np.arange(S + 1); k = np.arange(DP_KMAX + 1)
    sold = np.minimum(k[None, :], seats[:, None]); idx = seats[:, None] - sold
    path = np.broadcast_to(np.asarray(rival, dtype=float), (T + 2,)) if np.ndim(rival) == 0 else np.asarray(rival, dtype=float)
    share = np.ones(T + 2) if share is None else np.asarray(share, dtype=float)
    W = np.zeros((T + 2, S + 1)); POL = np.zeros((T + 2, S + 1)); Vm = np.zeros(S + 1)
    grid = DP_PRICE_GRID
    for t in range(T, start_day - 1, -1):
        tau = (t - 1) / float(T - 1)
        if react is not None:
            a0 = react[0][t] if np.ndim(react[0]) else react[0]
            rate = _logit_rate(theta, grid, np.clip(a0 + react[1] * grid, react[2], react[3]), tau)
        elif dev is not None and t > start_day and np.isfinite(dev[t]).any():
            r = np.clip(path[t] + dev[t][np.isfinite(dev[t])], 0.1, SERVER_SOLDOUT_PRICE_THRESHOLD - 1.0)
            rate = _logit_rate(theta, grid[:, None], r[None, :], tau).mean(axis=1)
        else:
            rate = _logit_rate(theta, grid, path[t], tau)
        pmf = _poisson_pmf(rate, k, fact)
        gone = 1.0 - min(1.0, share[t] / max(share[t - 1], 1e-9)) if t > start_day else 0.0
        alone = _poisson_pmf(mono * _logit_rate(theta, grid, 1000.0, tau), k, fact)
        if not TWO_STATE_DP:                                     # v7.8: both demands mixed, one state
            pmf, gone = share[t] * pmf + (1.0 - share[t]) * alone, 0.0
        tot = grid[:, None] * (pmf @ sold.T) + pmf @ W[t + 1][idx].T
        tot[grid < floor] = -np.inf
        V = tot.max(axis=0); POL[t] = grid[tot.argmax(axis=0)]
        if share[-1] < 0.9999 and TWO_STATE_DP:
            tm = grid[:, None] * (alone @ sold.T) + alone @ Vm[idx].T
            tm[grid < floor] = -np.inf
            Vm = tm.max(axis=0)
            W[t] = (1.0 - gone) * V + gone * Vm
        else:
            W[t] = V
    return W, POL


def _poisson_pmf('''
def joint(path, out):
    """Monopoly days go into the demand fit (rival price 1000 = no rival). v7.8 leaves them out, so 45 seasons without one
    sale at $31 (run 9, 4LkEXn) never reach the model that sets the monopoly price."""
    t = open(path).read()
    a = """        if not (SKIP_SOLD_OUT_RIVAL_DAYS and not _rival_was_selling(period - 1, state)):
            state.setdefault("training_history", []).append([
                my_prev_price, price_diff, norm_t, last_demand
            ])
"""
    b = """        if not (SKIP_SOLD_OUT_RIVAL_DAYS and not _rival_was_selling(period - 1, state)):
            state.setdefault("training_history", []).append([
                my_prev_price, price_diff, norm_t, last_demand
            ])
        elif my_prev_price < TERMINAL_SOLDOUT_PRICE - 1.0:
            state.setdefault("training_history", []).append([my_prev_price, 1000.0 - my_prev_price, norm_t, last_demand])
"""
    assert t.count(a) == 1; t = t.replace(a, b)
    a = "        hist_data = np.array(history[-TRAINING_WINDOW_SIZE:], dtype=float)\n"; assert t.count(a) == 1
    t = t.replace(a, a + "        hist_data = hist_data[hist_data[:, 0] + hist_data[:, 1] < 999.0]          # the linear model sees duopoly days only\n")
    open(out, "w").write(t)
def build(src, out, two, scen):
    s = open(os.path.join(ROOT, src)).read()
    assert s.count(OLD_CALL) == 1 and s.count("def _poisson_pmf(") == 1
    s = s.replace(OLD_CALL, NEW_CALL).replace("def _poisson_pmf(", FUNCS % (two, scen))
    open(out, "w").write(s)
if __name__ == "__main__":
    os.makedirs("/tmp/cand", exist_ok=True); X = "analytics/experiments/duopoly_v78x_single.py"
    build("duopoly.py", "/tmp/cand/base_2s.py", True, False); build("duopoly.py", "/tmp/cand/base_sc.py", False, True)
    build("duopoly.py", "/tmp/cand/base_2s_sc.py", True, True); build(X, "/tmp/cand/xgb_2s.py", True, False); build(X, "/tmp/cand/xgb_2s_sc.py", True, True)
    joint("duopoly.py" if os.path.exists("duopoly.py") else os.path.join(ROOT, "duopoly.py"), "/tmp/cand/base_joint.py")
    joint("/tmp/cand/base_2s.py", "/tmp/cand/base_joint_2s.py"); joint("/tmp/cand/xgb_2s.py", "/tmp/cand/xgb_joint_2s.py"); joint(os.path.join(ROOT, X), "/tmp/cand/xgb_joint.py")
    # upper limit of any sell-out forecast: the two-state DP told this season's true sell-out day (same_match.py fills TRUE_CAPS)
    build("duopoly.py", "/tmp/cand/perfect_2s.py", True, False); t = open("/tmp/cand/perfect_2s.py").read()
    a = "        share = RIVAL_INV_BLEND * est + (1.0 - RIVAL_INV_BLEND) * share\n    return path, share"
    assert t.count(a) == 1
    t = t.replace(a, """        share = RIVAL_INV_BLEND * est + (1.0 - RIVAL_INV_BLEND) * share
    c = TRUE_CAPS[int(state.get("last_season_seen", 1)) - 1].astype(float)
    share = np.r_[1.0, c, c[-1]]; share[: period + 1] = 1.0
    return path, share""").replace("TWO_STATE_DP = True", "TRUE_CAPS = None\nTWO_STATE_DP = True")
    open("/tmp/cand/perfect_2s.py", "w").write(t)
    # rival that answers our price one day later
    LAG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lag_dp_part.py")).read()
    for src, out in (("/tmp/cand/base_joint.py", "joint_lag"),):
        t = open(os.path.join(ROOT, src)).read()
        a = "        if not _rival_is_copier(state):\n            coop = _coop_price(period, state, raw_price)\n"; assert t.count(a) == 1
        t = t.replace(a, "        lag = None if _rival_is_copier(state) else _lag_dp_price(period, remaining_capacity, state)\n        if lag is not None:\n            raw_price = lag\n            state[\"dp_price_today\"] = True\n        elif not _rival_is_copier(state):\n            coop = _coop_price(period, state, raw_price)\n")
        a = "        prev = (state.get(\"rival_model\") or {}).get(\"response\")\n"; assert t.count(a) == 1
        t = t.replace(a, "        state[\"lag_model\"] = _fit_lag_model(own_all, paths, state.get(\"lag_model\"))\n" + a)
        t = t.replace("def _poisson_pmf(", LAG + "\n\ndef _poisson_pmf(", 1); open(f"/tmp/cand/{out}.py", "w").write(t)
