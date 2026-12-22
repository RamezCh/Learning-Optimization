"""Sell-out forecast inside the algorithm: v7.8's own estimate (rival's remaining seats) vs the XGBoost model vs the plain share of
past seasons, on the days the algorithm asks for it (run-9 matches, rival prices and sell-outs as logged)."""
import sys, os, json, glob, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import same_match as S
from multiprocessing import Pool
tb = S.tb
def one(a):
    key, fit = a; m = S._orig(os.path.join(S.ROOT, "analytics/experiments/duopoly_v78x_single.py")); rows = []; caps = tb._D[tb._D.key == key].cap.values.reshape(-1, 100); real = m._ml_rival_still_selling
    est_f, seen = m._rival_still_selling, {}
    def est(period, path, state): seen["est"] = est_f(period, path, state); return seen["est"]
    def ml(period, state):
        r = real(period, state)
        if r is not None and period % 10 == 1 and seen.get("est") is not None:
            sh = np.r_[1.0, state["rival_model"]["share"]]; s = int(state["last_season_seen"])
            for d, p in zip(*r):
                if (d - period) % 10 == 0: rows.append((key, s, period, d, seen["est"][d], p, min(1.0, sh[d] / max(sh[period], 1e-6)), float(caps[s - 1, d - 1])))
        return r
    m._rival_still_selling, m._ml_rival_still_selling = est, ml; m.poisson = S._FastCdf; tb._module = lambda p: m; tb._play(("x", key, 1, fit, 60, "perfect")); return rows
if __name__ == "__main__":
    tb.set_data("run9"); F = json.load(open(tb.FITS)); tb._D = tb.load(); ids = open("/tmp/w/so9.txt").read().split(",")[::2]
    with Pool(2) as p: r = sum(p.map(one, [(k, F[k]) for k in F if k.split("/")[-1] in ids], chunksize=1), [])
    d = pd.DataFrame(r, columns="key season t d est xgb share y".split()).drop_duplicates(["key", "season", "t", "d"]); d.to_csv("/tmp/w/fc.csv", index=False)
    print(len(d), d.key.nunique(), {c: round(float(((d[c] - d.y) ** 2).mean()), 4) for c in ("share", "est", "xgb")})
    b = d.assign(**{c: (d[c] - d.y) ** 2 for c in ("share", "est", "xgb")}).groupby("key")[["share", "est", "xgb"]].mean(); print("xgb better than v7.8's estimate in", (b.xgb < b.est).sum(), "of", len(b))
