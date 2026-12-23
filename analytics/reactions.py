"""Which rivals answer our price a day later? Per match, least squares of the rival's price today on its price yesterday, its
median price for that day and OUR price yesterday. Clear reaction: slope on our price > 0.3 and R2 +0.05 from it.
Usage: python analytics/reactions.py "v7.8/Day 1" "v7.8/Day 2"
Prints them and writes analytics/out/reactions.json (match -> slope on our price, slope on its own), used by same_match.py --react."""
import json, os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import testbed as tb
warnings.filterwarnings("ignore")

def reaction(g):
    P = g.price.values.reshape(-1, 100).astype(float); P = np.where(P < 120, P, np.nan)
    R = np.where(g.cap.values, g.price_competitor.values, np.nan).reshape(-1, 100).astype(float)
    y, r1, p1 = R[:, 1:], R[:, :-1], P[:, :-1]; day = np.broadcast_to(np.nanmedian(R, 0)[1:], y.shape)
    ok = np.isfinite(y) & np.isfinite(r1) & np.isfinite(p1) & np.isfinite(day); Y = y[ok]; one = np.ones(ok.sum())
    def fit(X): b = np.linalg.lstsq(X, Y, rcond=None)[0]; return 1 - np.var(Y - X @ b) / max(np.var(Y), 1e-9), b
    without, _ = fit(np.c_[one, r1[ok], day[ok]]); full, b = fit(np.c_[one, r1[ok], day[ok], p1[ok]])
    return dict(rival=g.competitor_id.iloc[0], slope=b[3], own_slope=float(np.clip(b[1], 0, 0.95)), R2_without=without, R2_with=full)

if __name__ == "__main__":
    rows = []
    for v in sys.argv[1:]:
        tb.set_data(v); rows += [dict(match=k, **reaction(g)) for k, g in tb.load().groupby("key")]
    t = pd.DataFrame(rows).set_index("match"); t["reacts"] = (t.slope > 0.3) & (t.R2_with - t.R2_without > 0.05)
    r = t[t.reacts].sort_values("slope", ascending=False); print(r.drop(columns="reacts").round(2).to_string()); print(len(r), "of", len(t), "matches")
    json.dump({k: [float(x.slope), float(x.own_slope)] for k, x in r.iterrows()}, open(os.path.join(tb.OUT, "reactions.json"), "w"), indent=0)
