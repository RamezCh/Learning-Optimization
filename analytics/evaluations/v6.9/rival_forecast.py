"""
Can we forecast the rival's price better? Next-day and multi-day-ahead forecasts of the rival's price, trained on
seasons 1-50 of each match and tested on seasons 51-100 (days on which the rival is selling and posts a real price).
Forecasts (h = days ahead, made at day t for day t+h):
  last        rival's last price r_t (naive)
  profile_ar  current duopoly.py idea: per-day median profile m(d) + AR(1) on the deviation r - m
  same_day    rival's price on the same day last season (seasonal naive)
  rf          random forest (300 trees): day, h, r_t, r_{t-1}, r_{t-2}, our p_t, p_{t-1}, profile m(t+h), m(t),
              last season's price on day t+h, rival selling share on day t+h
  gbm         gradient-boosted trees with the same features
Metric: mean absolute error ($) per horizon, and how often each model is the best per match.
Usage: python analytics/evaluations/v6.9/rival_forecast.py v6.9 v6.8 v6.7
"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics"))
import testbed as tb
H = (1, 3, 7, 20)

def one(args):
    key, P, R, C = args                      # (seasons, 100): our price, rival price, rival selling
    n = P.shape[0]; tr = slice(0, 50)
    Rm = np.where(C & (R < 120), R, np.nan)
    prof = np.nanmedian(Rm[tr], axis=0); prof = pd.Series(prof).ffill().bfill().fillna(40.0).values
    share = np.nanmean(C[tr], axis=0)
    dev = Rm[tr] - prof
    a, b = dev[:, :-1].ravel(), dev[:, 1:].ravel(); ok = ~np.isnan(a) & ~np.isnan(b)
    phi = float(np.clip(np.dot(a[ok], b[ok]) / max(np.dot(a[ok], a[ok]), 1e-9), 0, 0.99)) if ok.sum() > 50 else 0.5
    rows = []
    for s in range(1, n):
        for t in range(2, 99):
            for h in H:
                d = t + h
                if d > 99: continue
                if np.isnan(Rm[s, t]) or np.isnan(Rm[s, d]): continue
                last = Rm[s - 1, d] if not np.isnan(Rm[s - 1, d]) else prof[d]
                rows.append((s, t, h, Rm[s, d], Rm[s, t], Rm[s, t - 1] if not np.isnan(Rm[s, t - 1]) else Rm[s, t],
                             Rm[s, t - 2] if not np.isnan(Rm[s, t - 2]) else Rm[s, t], P[s, t], P[s, t - 1], prof[d], prof[t], last, share[d],
                             prof[d] + phi ** h * (Rm[s, t] - prof[t])))
    df = pd.DataFrame(rows, columns=["s", "t", "h", "y", "r0", "r1", "r2", "p0", "p1", "md", "mt", "lastseason", "share", "profile_ar"])
    if len(df) < 500: return None
    feats = ["t", "h", "r0", "r1", "r2", "p0", "p1", "md", "mt", "lastseason", "share"]
    df["t"] = df.t.astype(float)
    trn, tst = df[df.s < 50], df[df.s >= 50].copy()
    if len(trn) < 300 or len(tst) < 300: return None
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=20, max_features=0.5, n_jobs=1, random_state=0).fit(trn[feats], trn.y)
    gb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40).fit(trn[feats], trn.y)
    tst["rf"] = rf.predict(tst[feats]); tst["gbm"] = gb.predict(tst[feats])
    tst["last"] = tst.r0; tst["same_day"] = tst.lastseason
    out = []
    for h in H:
        x = tst[tst.h == h]
        if len(x) < 50: continue
        out.append(dict(key=key, h=h, n=len(x), sd=float(x.y.std()), **{m: float(np.abs(x[m] - x.y).mean()) for m in ["last", "profile_ar", "same_day", "rf", "gbm"]}))
    return out

if __name__ == "__main__":
    jobs = []
    for v in sys.argv[1:] or ["v6.9"]:
        tb.set_data(v); D = tb.load()
        keys = sorted(D.key.unique()); keys = keys[::3] if len(keys) > 70 else keys
        for k in keys:
            g = D[D.key == k]
            P = g.price.values.reshape(-1, 100); R = g.price_competitor.values.reshape(-1, 100); C = g.cap.values.reshape(-1, 100).astype(bool)
            jobs.append((v + "/" + k, P, R, C))
    with Pool(2) as pool:
        res = [r for o in pool.map(one, jobs, chunksize=1) if o for r in o]
    df = pd.DataFrame(res); df.to_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "rival_forecast.csv"), index=False)
    M = ["last", "profile_ar", "same_day", "rf", "gbm"]
    for h in H:
        x = df[df.h == h]; w = x.n
        print(f"h={h:2d} matches {len(x)}  MAE ($): " + "  ".join(f"{m} {np.average(x[m], weights=w):.2f}" for m in M) +
              f"   rf best in {(x[M].idxmin(axis=1) == 'rf').mean():.0%}, rf beats profile_ar in {(x.rf < x.profile_ar).mean():.0%}")
