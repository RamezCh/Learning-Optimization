"""Machine-learning methods on the same demand-forecasting task (for the ML presentation).

Same features and leave-one-tournament-out split as demand_xgboost.py. Models:
  Poisson regression (GLM, linear in the features), Random forest, XGBoost, LightGBM, and our choice model.
Each tree model has a small grid search (folds by tournament, Poisson deviance). Score D2 = share of the error of
"always the average" removed (Poisson deviance). Parts: seasons 51-100 (choice model fitted on seasons 1-50), and
season 1 days 10-49 with this season's sales as features (choice model refitted every 5 days, as v7.5 does).
Fit time per model is recorded."""
import sys, os, json, time, itertools
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); sys.path.insert(0, HERE)
import demand_xgboost as X
F = X.FEAT

def thin(df, every, seed=0):
    return df[df.selling_season % every == 0] if every > 1 else df

def models(grid_best):
    xb = pd.read_csv(os.path.join(RES, "xgb_grid.csv")).iloc[0]
    return {
        "Poisson regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PoissonRegressor(alpha=1e-4, max_iter=300)),
        "Random forest": lambda: RandomForestRegressor(n_estimators=60, min_samples_leaf=grid_best["rf_leaf"], max_features=0.5, n_jobs=os.cpu_count(), random_state=0),
        "XGBoost": lambda: ("xgb", dict(X.PARAMS, max_depth=int(xb.max_depth), eta=float(xb.eta), min_child_weight=float(xb.min_child_weight)), int(xb.trees)),
        "LightGBM": lambda: lgb.LGBMRegressor(objective="poisson", n_estimators=grid_best["lgb_trees"], learning_rate=0.05, num_leaves=grid_best["lgb_leaves"],
                                              min_child_samples=grid_best["lgb_min"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=os.cpu_count()),
    }

def fit_predict(make, tr, te, feats):
    m = make(); t0 = time.time()
    if isinstance(m, tuple):
        _, params, trees = m
        bst = xgb.train(params, xgb.DMatrix(tr[feats], tr.demand), trees); pred = bst.predict(xgb.DMatrix(te[feats]))
    else:
        Xtr, Xte = tr[feats], te[feats]
        if isinstance(m, RandomForestRegressor): Xtr, Xte = Xtr.fillna(-1), Xte.fillna(-1)
        m.fit(Xtr, tr.demand.values); pred = np.maximum(m.predict(Xte), 1e-6)
    return pred, time.time() - t0

def grid(d):
    sub = thin(d, 10); folds = [["v6.9", "v7.5"], ["v7", "v7.4"], ["v7.1", "v7.3"]]; rows = []
    for leaves, mn in itertools.product([15, 31, 63], [20, 200]):
        sc, it = [], []
        for hold in folds:
            tr, te = sub[~sub.v.isin(hold)], sub[sub.v.isin(hold)]
            m = lgb.LGBMRegressor(objective="poisson", n_estimators=2000, learning_rate=0.05, num_leaves=leaves, min_child_samples=mn,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=os.cpu_count())
            m.fit(tr[F], tr.demand, eval_set=[(te[F], te.demand)], callbacks=[lgb.early_stopping(50, verbose=False)])
            sc.append(X.d2(te.demand.values, m.predict(te[F], num_iteration=m.best_iteration_))); it.append(m.best_iteration_)
        rows.append(dict(model="LightGBM", num_leaves=leaves, min_child_samples=mn, D2=np.mean(sc), trees=int(np.mean(it)))); print(rows[-1], flush=True)
    for leaf in [20, 100, 400]:
        sc = []
        for hold in folds:
            tr, te = thin(sub[~sub.v.isin(hold)], 2), sub[sub.v.isin(hold)]
            m = RandomForestRegressor(n_estimators=40, min_samples_leaf=leaf, max_features=0.5, n_jobs=os.cpu_count(), random_state=0).fit(tr[F].fillna(-1), tr.demand)
            sc.append(X.d2(te.demand.values, np.maximum(m.predict(te[F].fillna(-1)), 1e-6)))
        rows.append(dict(model="Random forest", min_samples_leaf=leaf, D2=np.mean(sc))); print(rows[-1], flush=True)
    g = pd.DataFrame(rows); g.to_csv(os.path.join(RES, "ml_grid.csv"), index=False)
    lg = g[g.model == "LightGBM"].sort_values("D2", ascending=False).iloc[0]; rf = g[g.model == "Random forest"].sort_values("D2", ascending=False).iloc[0]
    return dict(lgb_leaves=int(lg.num_leaves), lgb_min=int(lg.min_child_samples), lgb_trees=int(lg.trees), rf_leaf=int(rf.min_samples_leaf))

if __name__ == "__main__":
    d = X.features(); d["tau"] = (d.day - 1) / 99.0
    best = grid(d); print("best", best, flush=True)
    H = {k: np.array(v) for k, v in json.load(open(os.path.join(RES, "logit_half_fits.json"))).items()}
    import duopoly as D
    late = d[d.selling_season > 50].copy()
    late["logit"] = np.concatenate([D._logit_rate(H[k], g.price.values, g.rival_eff.values, g.tau.values) for k, g in late.groupby("key", sort=False)])
    s1 = d[d.selling_season == 1]; roll = None
    rows = []
    for name, make in models(best).items():
        for hold in X.DATA:
            every = 12 if name == "Random forest" else 3
            tr = thin(d[d.v != hold], every); te = late[late.v == hold]
            pred, secs = fit_predict(make, tr, te, F)
            rows.append(dict(model=name, part="seasons 51-100", test=hold, D2=X.d2(te.demand.values, pred), bias=100 * (pred.sum() / te.demand.sum() - 1), fit_s=secs))
            tr1, te1 = s1[s1.v != hold], s1[(s1.v == hold) & s1.selling_period.between(10, 49)]
            cold = [f for f in F if not f.startswith("m_") and f not in ("cluster", "season")]
            pred1, _ = fit_predict(make, tr1, te1, cold)
            rows.append(dict(model=name, part="season 1, days 10-49", test=hold, D2=X.d2(te1.demand.values, pred1), bias=100 * (pred1.sum() / te1.demand.sum() - 1)))
            print(rows[-2], rows[-1], flush=True)
    for hold in X.DATA:
        te = late[late.v == hold]; rows.append(dict(model="Our choice model", part="seasons 51-100", test=hold, D2=X.d2(te.demand.values, te.logit.values), bias=100 * (te.logit.sum() / te.demand.sum() - 1)))
    r1 = pd.read_csv(os.path.join(RES, "season1_v75_refit5.csv"))
    for _, r in r1.iterrows(): rows.append(dict(model="Our choice model", part="season 1, days 10-49", test=r.test, D2=r.D2_v75_refit5, bias=r.bias))
    r = pd.DataFrame(rows); r.to_csv(os.path.join(RES, "ml_compare.csv"), index=False)
    sizes = late.groupby("v").size(); s1n = s1[s1.selling_period.between(10, 49)].groupby("v").size()
    print(r.groupby(["part", "model"]).agg(D2=("D2", "mean"), D2_min=("D2", "min"), D2_max=("D2", "max"), bias=("bias", "mean")).round(3).to_string())
