"""Machine learning on the rival instead of on our own demand: when will the rival sell out?

The pricing DP needs P(rival still has seats on day d | it has seats today, day t). v7.7 gets it from the
share of past seasons of this match in which the rival was still selling on day d (and an inventory estimate).
Unlike our own demand, the rival's prices and sell-out days are observed whatever we charge, so a model trained
on them is not limited by our own prices.

Rows: (match, every 2nd season s >= 6, decision day t in 1, 11, ..., 81, target day d in t+10, t+20, ..., 100) with the
rival still selling on day t. Target: rival still selling on day d. Every feature is known on day t.
Models: baseline = this match's past seasons, share selling on d / share selling on t (what v7.7 starts from);
XGBoost binary:logistic with the features below, grid search by tournament (GroupKFold); leave one tournament out.
Score: Brier score and log loss on the held-out tournament; skill = 1 - Brier / Brier(baseline).
"""
import os, sys, glob, itertools, json
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, xgboost as xgb
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); RES = os.path.join(HERE, "results"); OUT = os.path.join(ROOT, "analytics", "out")
DATA = ["v6.9", "v7", "v7.1", "v7.3", "v7.4", "v7.5", "v7.6", "v7.7", "q-learning", "16_12_2026"]
NEWER = ["v7.8/Day 1", "v7.8/Day 2"]                     # runs 8 and 9, never used for training
TS = list(range(1, 91, 10)); STEP = 10
WINDOW = 10                      # past seasons used, as duopoly.py keeps (RIVAL_PATH_SEASONS)
sys.path.insert(0, HERE)
import rival_sellout_ml as RS            # the same feature code experiments/duopoly_v80x.py contains
FEAT = RS.FEAT

def match_rows(g, v, key):
    S = g.selling_season.max()
    cap = np.ones((S, 100), bool); R = np.full((S, 100), np.nan); P = np.full((S, 100), np.nan); Y = np.zeros((S, 100))
    s, t = g.selling_season.values - 1, g.selling_period.values - 1
    cap[s, t] = g.competitor_has_capacity.astype(bool).values
    R[s, t] = np.where(cap[s, t], g.price_competitor.values, np.nan); P[s, t] = g.price.values; Y[s, t] = g.demand.values
    # sold out = first day without capacity; once out it stays out
    so = np.where((~cap).any(1), (~cap).argmax(1) + 1, 101)
    sell = np.arange(1, 101)[None, :] < so[:, None]                      # selling on day (index) d
    out = []
    for si in range(5, S, 2):
        past = slice(max(0, si - WINDOW), si)
        for tt in TS:
            if not sell[si, tt - 1]: continue
            ti = tt - 1; days = np.arange(tt + STEP, 101, STEP)
            if not len(days): continue
            X = RS.features(R[past], Y[past], R[si, :ti], P[si, :ti], Y[si, :ti], tt, si + 1, days)
            f = pd.DataFrame(X, columns=FEAT); f["v"] = v; f["key"] = key; f["y"] = sell[si, days - 1].astype(int)
            out.append(f)
    if not out: return None
    df = pd.concat(out, ignore_index=True)
    for c in df.columns:
        if df[c].dtype == np.float64: df[c] = df[c].astype(np.float32)
    return df

def build():
    cache = os.path.join(OUT, "rival_sellout_rows.pkl"); os.makedirs(OUT, exist_ok=True)
    if os.path.exists(cache): return pd.read_pickle(cache)
    rows = []
    for v in DATA:
        for f in sorted(glob.glob(os.path.join(ROOT, "data", v, "*.csv"))):
            d = pd.read_csv(f)
            for cid, g in d.groupby("competition_id"):
                m = match_rows(g, v, v + "/" + os.path.basename(f) + "/" + cid)
                if m is not None: rows.append(m)
        print(v, sum(len(r) for r in rows), flush=True)
    df = pd.concat(rows, ignore_index=True); df.to_pickle(cache); return df

def brier(y, p): return float(np.mean((p - y) ** 2))
def logloss(y, p): p = np.clip(p, 1e-4, 1 - 1e-4); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
P0 = dict(objective="binary:logistic", tree_method="hist", subsample=0.8, colsample_bytree=0.8, nthread=os.cpu_count(), eval_metric="logloss")

def train_and_save(df, path, exclude=()):
    """Final model for duopoly: settings from the grid search, trained on all tournaments except `exclude`."""
    best = pd.read_csv(os.path.join(RES, "rival_sellout_grid.csv")).iloc[0]
    tr = df[~df.v.isin(exclude)]
    b = xgb.train(dict(P0, max_depth=int(best.max_depth), eta=float(best.eta), min_child_weight=float(best.min_child_weight)),
                  xgb.DMatrix(tr[FEAT], tr.y), int(best.trees))
    b.save_model(path); return b

if __name__ == "__main__":
    df = build(); print(len(df), "rows; rival still selling on target day:", round(df.y.mean(), 3), flush=True)
    if "--save" in sys.argv:
        i = sys.argv.index("--save"); excl = sys.argv[i + 2].split(",") if len(sys.argv) > i + 2 else []
        train_and_save(df, sys.argv[i + 1], excl); print("saved", sys.argv[i + 1], "without", excl); sys.exit()
    # grid search: 3 folds of tournaments, early stopping
    folds = [["v6.9", "v7.4", "v7.7"], ["v7", "v7.5", "q-learning"], ["v7.1", "v7.3", "v7.6"]]
    sub = df[df.season % 2 == 0]; grid = []
    for depth, eta, mcw in ([] if "--no-grid" in sys.argv else itertools.product([3, 5, 7], [0.05, 0.15], [1, 50])):
        ll, it = [], []
        for hold in folds:
            tr, te = sub[~sub.v.isin(hold)], sub[sub.v.isin(hold)]
            b = xgb.train(dict(P0, max_depth=depth, eta=eta, min_child_weight=mcw), xgb.DMatrix(tr[FEAT], tr.y), 1500,
                          evals=[(xgb.DMatrix(te[FEAT], te.y), "v")], early_stopping_rounds=40, verbose_eval=False)
            ll.append(b.best_score); it.append(b.best_iteration + 1)
        grid.append(dict(max_depth=depth, eta=eta, min_child_weight=mcw, logloss=np.mean(ll), trees=int(np.mean(it)))); print(grid[-1], flush=True)
    g = pd.DataFrame(grid).sort_values("logloss") if grid else pd.read_csv(os.path.join(RES, "rival_sellout_grid.csv")); g.to_csv(os.path.join(RES, "rival_sellout_grid.csv"), index=False); best = g.iloc[0]
    res, imp = [], None
    for hold in DATA:
        tr, te = df[df.v != hold], df[df.v == hold]
        b = xgb.train(dict(P0, max_depth=int(best.max_depth), eta=float(best.eta), min_child_weight=float(best.min_child_weight)),
                      xgb.DMatrix(tr[FEAT], tr.y), int(best.trees))
        p = b.predict(xgb.DMatrix(te[FEAT])); y = te.y.values
        res.append(dict(test=hold, rows=len(te), still_selling=y.mean(), brier_base=brier(y, te.base.values), brier_xgb=brier(y, p),
                        logloss_base=logloss(y, te.base.values), logloss_xgb=logloss(y, p),
                        skill=1 - brier(y, p) / brier(y, te.base.values)))
        for lab, sel in [("t<=30", te.t <= 30), ("t>=50", te.t >= 50)]:
            res[-1]["skill_" + lab] = 1 - brier(y[sel], p[sel]) / brier(y[sel], te.base.values[sel])
        print(res[-1], flush=True)
        s = pd.Series(b.get_score(importance_type="gain")); imp = s if imp is None else imp.add(s, fill_value=0)
    r = pd.DataFrame(res); r.to_csv(os.path.join(RES, "rival_sellout_eval.csv"), index=False)
    (imp / imp.sum()).sort_values(ascending=False).to_csv(os.path.join(RES, "rival_sellout_importance.csv"), header=["gain_share"])
    w = r.rows / r.rows.sum()
    print("weighted: Brier base %.4f xgb %.4f skill %.3f" % ((r.brier_base * w).sum(), (r.brier_xgb * w).sum(), 1 - (r.brier_xgb * w).sum() / (r.brier_base * w).sum()))
