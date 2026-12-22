"""Does the XGBoost sell-out forecast get better with more tournaments? Train on the first N, score on runs 8 and 9 (never in training)."""
import os, sys, glob
import numpy as np, pandas as pd, xgboost as xgb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); import rival_soldout_xgb as R
def rows(v):
    o = []
    for f in sorted(glob.glob(os.path.join(R.ROOT, "data", v, "*.csv"))):
        d = pd.read_csv(f)
        for cid, g in d.groupby("competition_id"):
            m = R.match_rows(g, v, v + "/" + os.path.basename(f) + "/" + cid)
            if m is not None: o.append(m)
    return pd.concat(o)
c = "/tmp/w/rows89.pkl"
if not os.path.exists(c): pd.concat([rows("run8"), rows("run9")]).to_pickle(c)
new = pd.read_pickle(c); old = R.build(); order = ["v6.9", "v7", "v7.1", "v7.3", "v7.4", "v7.5", "v7.6", "v7.7", "q-learning", "16_12_2026"]
best = pd.read_csv(os.path.join(os.path.dirname(HERE), "rival_soldout_grid.csv")).iloc[0]
P = dict(R.P0, max_depth=int(best.max_depth), eta=float(best.eta), min_child_weight=float(best.min_child_weight))
al = pd.concat([old, new]); out = []
for n in (1, 2, 3, 5, 7, 9, 10, 11):
    seq = order + ["run8"]; tr = al[al.v.isin(seq[:n])]; b = xgb.train(P, xgb.DMatrix(tr[R.FEAT], tr.y), int(best.trees))
    for v in ("run8", "run9"):
        if v in seq[:n]: continue
        te = new[new.v == v]; p = b.predict(xgb.DMatrix(te[R.FEAT])); y = te.y.values
        out.append(dict(tournaments=n, train_rows=len(tr), test=v, brier_base=R.brier(y, te.base.values), brier=R.brier(y, p), skill=100 * (1 - R.brier(y, p) / R.brier(y, te.base.values)), logloss=R.logloss(y, p)))
        print(out[-1], flush=True)
pd.DataFrame(out).to_csv(os.path.join(HERE, "forecast_more_data.csv"), index=False)
