"""Does XGBoost learn that demand falls when our price rises?
(1) Partial dependence: XGBoost's forecast when only our own price is changed (all other features as observed),
    vs the choice model; (2) the same model with monotone constraints (demand falls in our price, rises in the
    rival's price); (3) the raw correlation between our price and sales inside a match (price endogeneity)."""
import sys, os, numpy as np, pandas as pd, xgboost as xgb
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); sys.path.insert(0, HERE)
import demand_xgboost as X
d = X.features(); best = pd.read_csv(os.path.join(RES, "xgb_grid.csv")).iloc[0]
P = dict(X.PARAMS, max_depth=int(best.max_depth), eta=float(best.eta), min_child_weight=float(best.min_child_weight))
rng = np.random.default_rng(0)
tr = d[(d.v != "v7.5") & (d.selling_season % 4 == 0)]; te = d[(d.v == "v7.5") & (d.selling_season > 50)]
# price features that move with p: diff, ratio, cheaper -> recomputed when p changes
def with_price(df, p):
    z = df.copy(); z["p"] = p; z["diff"] = z.p - z.r; z["ratio"] = z.p / z.r; z["cheaper"] = (z.p < z.r).astype(float); return z
mono = {f: 0 for f in X.FEAT}; mono.update(p=-1, diff=-1, ratio=-1, cheaper=1, r=1)
res = {}
for name, extra in [("free", {}), ("monotone", {"monotone_constraints": "(" + ",".join(str(mono[f]) for f in X.FEAT) + ")"})]:
    bst = xgb.train(dict(P, **extra), xgb.DMatrix(tr[X.FEAT], tr.demand), int(best.trees))
    y = te.demand.values; res[name] = X.d2(y, bst.predict(xgb.DMatrix(te[X.FEAT])))
    sample = te.sample(5000, random_state=0)
    pdp = [bst.predict(xgb.DMatrix(with_price(sample, p)[X.FEAT])).mean() for p in (20, 30, 40, 50, 60, 70, 80)]
    print(name, "D2 on data/v7.5 seasons 51-100: %.3f" % res[name], "| mean forecast at our price $20..$80:", np.round(pdp, 3))
c = d.groupby("key").apply(lambda g: np.corrcoef(g.p, g.demand)[0, 1] if g.p.std() > 0 else np.nan)
print("correlation of our price and our sales inside a match: median %.2f, positive in %.0f%% of matches" % (c.median(), 100 * (c > 0).mean()))
