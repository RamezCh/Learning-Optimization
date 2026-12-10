"""XGBoost, part 2: where can it help our choice model?

A. Season 1, cold start (days 10-49): XGBoost trained on season 1 of the OTHER tournaments (it has no market
   history, so only price/time/inventory/this-season features) vs the choice model fitted on days 1-9 the way
   v7.5 does it (typical-market prior) and with the old prior.
B. Seasons 51-100, hybrid: the choice model fitted on seasons 1-50 of the match is added as a feature
   (log of its forecast); XGBoost learns the corrections. Leave one tournament out; vs the choice model alone.
Uses xgb_features.pkl and the best grid-search parameters (xgb_grid.csv).
"""
import sys, os, json
import numpy as np, pandas as pd, xgboost as xgb
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analytics"))
import xgb_demand as X, testbed as tb, duopoly as D
from scipy.optimize import minimize
best = pd.read_csv(os.path.join(HERE, "xgb_grid.csv")).iloc[0]
P = dict(X.PARAMS, max_depth=int(best.max_depth), eta=float(best.eta), min_child_weight=float(best.min_child_weight))
COLD = ["p", "r", "rival_selling", "diff", "ratio", "cheaper", "day", "tau", "seats_left", "sold_so_far", "lag1", "last7", "p_lag1", "r_lag1"]

def fit_prior(df, prior, weight):
    p, r, tau, y = df.price.values, df.rival_eff.values, df.tau.values, df.demand.values
    f = lambda t: float(-(y * np.log(D._logit_rate(t, p, r, tau) + 1e-12) - D._logit_rate(t, p, r, tau)).sum() + (weight * (t - prior) ** 2).sum())
    return minimize(f, prior, method="Nelder-Mead", options={"maxiter": 400}).x

def half_fit(args):
    key, g = args
    th = X.logit_fit(g[g.selling_season <= 50])
    return key, th

if __name__ == "__main__":
    d = X.features(); d["tau"] = (d.day - 1) / 99.0
    # ---- A: season 1
    s1 = d[d.selling_season == 1]; res = []
    newP, newW = np.array(D.LOGIT_PRIOR_S1), np.array(D.LOGIT_PRIOR_WEIGHT_S1)
    oldP, oldW = np.array(D.LOGIT_PRIOR), np.array(D.LOGIT_PRIOR_WEIGHT)
    for hold in X.DATA:
        tr, te = s1[s1.v != hold], s1[(s1.v == hold) & s1.selling_period.between(10, 49)].copy()
        bst = xgb.train(P, xgb.DMatrix(tr[COLD], tr.demand), int(best.trees))
        te["xgb"] = bst.predict(xgb.DMatrix(te[COLD]))
        new, old = [], []
        for k, g in te.groupby("key", sort=False):
            early = s1[(s1.key == k) & (s1.selling_period < 10)]
            for prior, w, out in ((newP, newW, new), (oldP, oldW, old)):
                th = fit_prior(early, prior, w); out.append(D._logit_rate(th, g.price.values, g.rival_eff.values, g.tau.values))
        te["new"], te["old"] = np.concatenate(new), np.concatenate(old)
        y = te.demand.values
        res.append(dict(test=hold, rows=len(te), D2_xgb=X.d2(y, te.xgb.values), D2_v75_fit=X.d2(y, te.new.values), D2_old_prior=X.d2(y, te.old.values),
                        bias_xgb=100 * (te.xgb.sum() / y.sum() - 1), bias_v75=100 * (te.new.sum() / y.sum() - 1), bias_old=100 * (te.old.sum() / y.sum() - 1)))
        print(res[-1], flush=True)
    pd.DataFrame(res).to_csv(os.path.join(HERE, "xgb_season1.csv"), index=False)
    # ---- B: hybrid on seasons 51-100
    cache = os.path.join(HERE, "logit_half_fits.json")
    if os.path.exists(cache): H = {k: np.array(v) for k, v in json.load(open(cache)).items()}
    else:
        with Pool(os.cpu_count()) as pool: H = dict(pool.map(half_fit, list(d.groupby("key")), chunksize=4))
        json.dump({k: list(map(float, v)) for k, v in H.items()}, open(cache, "w"))
    late = d[d.selling_season > 50].copy()
    late["logit"] = np.concatenate([D._logit_rate(H[k], g.price.values, g.rival_eff.values, g.tau.values) for k, g in late.groupby("key", sort=False)])
    late["log_logit"] = np.log(late.logit + 1e-6)
    FE = X.FEAT + ["log_logit"]; res = []
    for hold in X.DATA:
        tr = late[(late.v != hold) & (late.selling_season % 2 == 0)]; te = late[late.v == hold]
        dtr = xgb.DMatrix(tr[FE], tr.demand, base_margin=tr.log_logit.values)       # start from the choice model, learn corrections
        dte = xgb.DMatrix(te[FE], base_margin=te.log_logit.values)
        bst = xgb.train(dict(P, eta=0.03), dtr, 300)
        hyb = bst.predict(dte); y = te.demand.values
        res.append(dict(test=hold, rows=len(te), D2_logit=X.d2(y, te.logit.values), D2_hybrid=X.d2(y, hyb),
                        bias_logit=100 * (te.logit.sum() / y.sum() - 1), bias_hybrid=100 * (hyb.sum() / y.sum() - 1)))
        print(res[-1], flush=True)
    pd.DataFrame(res).to_csv(os.path.join(HERE, "xgb_hybrid.csv"), index=False)
