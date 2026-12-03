"""
Why is the demand model's R2 low? Daily sales are Poisson counts with a mean below 1, so most day-to-day variation
is chance. Ceiling: take each match's fitted model as the TRUTH, draw sales from it on the same prices and days,
and score the true model on those draws. No model can beat that. Also: the same model scored on 10-day and season totals.
"""
import sys, os, json, numpy as np, pandas as pd
from scipy.special import gammaln
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics"))
import testbed as tb
rng = np.random.default_rng(0)
def ll(y, lam): lam = np.maximum(lam, 1e-9); return y * np.log(lam) - lam - gammaln(y + 1)
def pr2(y, lam):                                   # Poisson pseudo-R2 against the mean
    sat, mod, null = ll(y, y.astype(float)).sum(), ll(y, lam).sum(), ll(y, np.full(len(y), y.mean())).sum()
    return 1 - (sat - mod) / (sat - null)
def r2(y, yhat): return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
rows = []
for v in ("v6.8", "v6.7"):
    tb.set_data(v); D = tb.load(); F = json.load(open(tb.FITS)); D = D[D.price < 120]
    for k, g in D.groupby("key"):
        if g.demand.sum() < 200 or k not in F: continue
        lam = tb.rate(np.array(F[k]["theta"]), g.price.values, g.rival_eff.values, g.tau.values)
        y = g.demand.values; ysim = rng.poisson(lam)
        blk = (g.selling_season.values * 10 + (g.selling_period.values - 1) // 10)
        agg = lambda a, key: pd.Series(a).groupby(key).sum().values
        rows.append(dict(data=v, key=k, mean_daily=y.mean(),
            real_daily_pr2=pr2(y, lam), ceiling_daily_pr2=pr2(ysim, lam),
            real_daily_r2=r2(y, lam), ceiling_daily_r2=r2(ysim, lam),
            real_10day_r2=r2(agg(y, blk), agg(lam, blk)), ceiling_10day_r2=r2(agg(ysim, blk), agg(lam, blk)),
            real_season_r2=r2(agg(y, g.selling_season.values), agg(lam, g.selling_season.values))))
r = pd.DataFrame(rows); r.to_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.7", "r2_ceiling.csv"), index=False)
print(f"{len(r)} matches, mean daily sales {r.mean_daily.mean():.2f} seats")
print(r[[c for c in r.columns if c.endswith("r2")]].median().round(3).to_string())
print("share of the ceiling reached (daily pseudo-R2): %.0f%%" % (100 * r.real_daily_pr2.median() / r.ceiling_daily_pr2.median()))
