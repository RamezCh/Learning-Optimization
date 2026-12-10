"""Season 1, days 10-49, fair comparisons (results: xgb_season1_prices_only.csv, season1_v75_refit5.csv):
(a) XGBoost on prices and time only (no this-season sales), trained on season 1 of the other tournaments;
(b) the choice model with the v7.5 season-1 prior, refitted every 5 days on the days so far (as v7.5 does live),
    each fit predicting the next 5 days."""
import sys, os, numpy as np, pandas as pd, xgboost as xgb
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import xgb_stage2 as S, xgb_demand as X, duopoly as D

def refit5(args):
    k, g = args; out = []; P, W = np.array(D.LOGIT_PRIOR_S1), np.array(D.LOGIT_PRIOR_WEIGHT_S1)
    for t in range(10, 50, 5):
        tr, te = g[g.selling_period < t], g[(g.selling_period >= t) & (g.selling_period < t + 5)]
        if len(te):
            th = S.fit_prior(tr, P, W)
            out.append(pd.DataFrame({"key": k, "selling_period": te.selling_period.values, "roll": D._logit_rate(th, te.price.values, te.rival_eff.values, te.tau.values)}))
    return pd.concat(out) if out else None

if __name__ == "__main__":
    d = X.features(); d["tau"] = (d.day - 1) / 99.0; s1 = d[d.selling_season == 1]
    F = ["p", "r", "rival_selling", "diff", "ratio", "cheaper", "day", "tau"]; rows = []
    for hold in X.DATA:
        tr, te = s1[s1.v != hold], s1[(s1.v == hold) & s1.selling_period.between(10, 49)]
        pr = xgb.train(S.P, xgb.DMatrix(tr[F], tr.demand), int(S.best.trees)).predict(xgb.DMatrix(te[F])); y = te.demand.values
        rows.append(dict(test=hold, rows=len(te), D2_xgb_prices_only=X.d2(y, pr), bias=100 * (pr.sum() / y.sum() - 1)))
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "xgb_season1_prices_only.csv"), index=False)
    with Pool(os.cpu_count()) as pool: R = pd.concat([r for r in pool.map(refit5, list(s1.groupby("key"))) if r is not None])
    m = s1.merge(R, on=["key", "selling_period"])
    pd.DataFrame([dict(test=v, rows=len(g), D2_v75_refit5=X.d2(g.demand.values, g.roll.values), bias=100 * (g.roll.sum() / g.demand.sum() - 1))
                  for v, g in m.groupby("v")]).to_csv(os.path.join(HERE, "season1_v75_refit5.csv"), index=False)
