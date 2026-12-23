"""XGBoost demand model: feature engineering + grid search, compared with our choice (logit) model.

Target: our sales per day (count) -> objective count:poisson.  Rows: days with seats left, all matches of
data/v6.9 ... v7.5 (198 + 36 matches).  Every feature is known before the day starts (no leakage):
  prices     p, rival r (missing when sold out), rival_selling, p - r, p / r, cheaper
  time       day, tau, season
  inventory  our seats left, sold so far
  this season lag1 sales, sales last 7 days, our and rival price yesterday
  market     from the PREVIOUS (up to 5) seasons of the same match: sales per day, our and rival mean price,
             share of days the rival had sold out, sales per day when we were cheaper / dearer, last season's
             total; and a market cluster (k-means on these, the lecture's hint "group competitions of similar
             demand realisations")
Evaluation: leave one tournament out (train on the other five, test on the held-out one), Poisson deviance
explained D2 = 1 - dev/dev(null) and bias, overall, season 1 (days 10-49) and seasons 51-100.
Baseline: our choice model, (a) fitted on the match's seasons 1-50 (honest, for seasons 51-100),
(b) fitted on all 100 seasons (in-sample ceiling, as the test bed uses).
Grid search: max_depth x learning_rate x min_child_weight, GroupKFold by tournament, early stopping.
"""
import sys, os, json, itertools, time
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.cluster import KMeans
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); RES = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(ROOT, "analytics")); sys.path.insert(0, ROOT)
import testbed as tb
DATA = ["v6.9", "v7", "v7.1", "v7.3", "v7.4", "v7.5"]
CACHE = os.path.join(tb.OUT, "demand_features_6t.pkl")
MKT = ["m_sales", "m_price", "m_rival", "m_soldout", "m_sales_cheap", "m_sales_dear", "m_last_total"]
FEAT = ["p", "r", "rival_selling", "diff", "ratio", "cheaper", "day", "tau", "season", "seats_left", "sold_so_far",
        "lag1", "last7", "p_lag1", "r_lag1"] + MKT + ["cluster"]

def features():
    cache = CACHE
    if os.path.exists(cache): return pd.read_pickle(cache)
    out = []
    for v in DATA:
        tb.set_data(v); tb._D = None; d = tb.load().sort_values(["key", "selling_season", "selling_period"])
        d["v"] = v; d["key"] = v + "/" + d.key
        g = d.groupby(["key", "selling_season"])
        d["sold_so_far"] = g.demand.cumsum() - d.demand; d["seats_left"] = 80 - d.sold_so_far
        d["lag1"] = g.demand.shift(1); d["last7"] = g.demand.transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
        d["p_lag1"] = g.price.shift(1); d["r_lag1"] = g.rival_eff.shift(1)
        d["p"] = d.price; d["r"] = np.where(d.cap, d.price_competitor, np.nan); d["rival_selling"] = d.cap.astype(int)
        d["diff"] = d.p - d.r; d["ratio"] = d.p / d.r; d["cheaper"] = (d.p < d.r).astype(float)
        d["day"] = d.selling_period; d["season"] = d.selling_season
        # market features from previous seasons
        s = d.assign(cheap_sales=np.where(d.p < d.r, d.demand, np.nan), dear_sales=np.where(d.p >= d.r, d.demand, np.nan),
                     sold_out=(~d.cap).astype(float), rr=d.r)
        per = s.groupby(["key", "selling_season"]).agg(m_sales=("demand", "mean"), m_price=("p", "mean"), m_rival=("rr", "mean"),
                                                        m_soldout=("sold_out", "mean"), m_sales_cheap=("cheap_sales", "mean"),
                                                        m_sales_dear=("dear_sales", "mean"), m_last_total=("demand", "sum")).reset_index()
        roll = per.groupby("key")[MKT[:-1]].transform(lambda c: c.shift(1).rolling(5, min_periods=1).mean())
        roll["m_last_total"] = per.groupby("key").m_last_total.shift(1)
        roll[["key", "selling_season"]] = per[["key", "selling_season"]]
        d = d.merge(roll, on=["key", "selling_season"], how="left")
        out.append(d[d.seats_left > 0])
    d = pd.concat(out, ignore_index=True)
    km_rows = d[["m_sales", "m_rival"]].dropna().drop_duplicates().sample(20000, random_state=0, replace=True)
    km = KMeans(4, n_init=5, random_state=0).fit(np.log1p(km_rows.values))
    ok = d[["m_sales", "m_rival"]].notna().all(axis=1)
    d["cluster"] = np.nan; d.loc[ok, "cluster"] = km.predict(np.log1p(d.loc[ok, ["m_sales", "m_rival"]].values))
    d = d[["v", "key", "selling_season", "selling_period", "demand", "rival_eff", "price"] + FEAT]
    d.to_pickle(cache); return d

def dev(y, mu):
    mu = np.maximum(mu, 1e-9); return 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0) - (y - mu)).sum()

def d2(y, mu): return 1 - dev(y, mu) / dev(y, np.full(len(y), y.mean()))

def logit_fit(df):
    """Our choice model on these rows (same likelihood and priors as the test bed)."""
    p, r, tau, y = df.price.values, df.rival_eff.values, df.tau.values, df.demand.values
    def nll(t):
        lam = tb.rate(t, p, r, tau) + 1e-12
        return -(y * np.log(lam) - lam).sum() + sum(w * (t[i] - m) ** 2 for i, (m, w) in enumerate(tb.PRIORS))
    best = None
    for m0 in (25, 50, 80):
        res = minimize(nll, [np.log(0.5), np.log(m0), np.log(0.2), 0.6], method="Nelder-Mead", options={"maxiter": 3000})
        if best is None or res.fun < best.fun: best = res
    return best.x

PARAMS = dict(objective="count:poisson", tree_method="hist", subsample=0.8, colsample_bytree=0.8, max_delta_step=0.7, nthread=os.cpu_count())

def grid_search(d):
    rng = np.random.default_rng(0)
    keep = d.groupby("key").selling_season.transform(lambda s: s.isin(rng.choice(100, 12, replace=False) + 1))
    sub = d[keep]
    folds = [["v6.9", "v7.5"], ["v7", "v7.4"], ["v7.1", "v7.3"]]
    grid = list(itertools.product([3, 5, 7], [0.05, 0.15], [1, 20]))
    rows = []
    for depth, lr, mcw in grid:
        devs, iters = [], []
        for hold in folds:
            tr, te = sub[~sub.v.isin(hold)], sub[sub.v.isin(hold)]
            dtr, dte = xgb.DMatrix(tr[FEAT], tr.demand), xgb.DMatrix(te[FEAT], te.demand)
            bst = xgb.train(dict(PARAMS, max_depth=depth, eta=lr, min_child_weight=mcw), dtr, 2000, evals=[(dte, "val")],
                            early_stopping_rounds=50, verbose_eval=False)
            devs.append(d2(te.demand.values, bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)))); iters.append(bst.best_iteration + 1)
        rows.append(dict(max_depth=depth, eta=lr, min_child_weight=mcw, D2=np.mean(devs), trees=int(np.mean(iters))))
        print(rows[-1], flush=True)
    g = pd.DataFrame(rows).sort_values("D2", ascending=False); g.to_csv(os.path.join(RES, "xgb_grid.csv"), index=False)
    return g.iloc[0]

def evaluate(d, best):
    fits = {}
    for v in DATA: fits.update({v + "/" + k: np.array(f["theta"]) for k, f in json.load(open(tb.out_file("demand_fits", v, "json"))).items()})
    res, imp = [], None
    for hold in DATA:
        tr, te = d[d.v != hold], d[d.v == hold].copy()
        tr = tr[tr.groupby("key").selling_season.transform(lambda s: s % 3 == 0)]            # every 3rd season: speed
        bst = xgb.train(dict(PARAMS, max_depth=int(best.max_depth), eta=float(best.eta), min_child_weight=float(best.min_child_weight)),
                        xgb.DMatrix(tr[FEAT], tr.demand), int(best.trees))
        te["xgb"] = bst.predict(xgb.DMatrix(te[FEAT]))
        te["full"] = np.concatenate([tb.rate(fits[k], g.price.values, g.rival_eff.values, g.tau.values) if k in fits else np.full(len(g), np.nan)
                                     for k, g in te.groupby("key", sort=False)])
        half = []
        for k, g in te.groupby("key", sort=False):
            th = logit_fit(g[g.selling_season <= 50]); half.append(tb.rate(th, g.price.values, g.rival_eff.values, g.tau.values))
        te["half"] = np.concatenate(half)
        for name, sel in [("all", te.v.notna()), ("season 1, days 10-49", (te.selling_season == 1) & te.selling_period.between(10, 49)),
                          ("seasons 51-100", te.selling_season > 50)]:
            s = te[sel & te.full.notna()]; y = s.demand.values
            row = dict(test=hold, part=name, rows=len(s), sales=y.sum(), D2_xgb=d2(y, s.xgb.values), D2_logit_full=d2(y, s.full.values),
                       bias_xgb=100 * (s.xgb.sum() / y.sum() - 1), bias_logit_full=100 * (s.full.sum() / y.sum() - 1))
            if name == "seasons 51-100": row.update(D2_logit_half=d2(y, s.half.values), bias_logit_half=100 * (s.half.sum() / y.sum() - 1))
            res.append(row); print(row, flush=True)
        g = bst.get_score(importance_type="gain"); imp = pd.Series(g) if imp is None else imp.add(pd.Series(g), fill_value=0)
    pd.DataFrame(res).to_csv(os.path.join(RES, "xgb_eval.csv"), index=False)
    (imp / imp.sum()).sort_values(ascending=False).to_csv(os.path.join(RES, "xgb_importance.csv"), header=["gain_share"])

if __name__ == "__main__":
    t0 = time.time(); d = features(); print(len(d), "rows", round(time.time() - t0), "s", flush=True)
    best = grid_search(d) if "--eval-only" not in sys.argv else pd.read_csv(os.path.join(RES, "xgb_grid.csv")).iloc[0]
    print("best", dict(best), flush=True)
    evaluate(d, best)
