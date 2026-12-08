"""Can the demand model be trusted early in season 1? Check against REAL season-1 sales.

For every match: fit the model exactly as duopoly.py does (same prior and prior weights) on real season-1
days 1..t-1, then predict our real sales on days t..49 at the prices we really posted. t = 10, 20, 30.
Compared with: the prior alone, and the average sales so far. Score: Poisson deviance (lower = better)
and total bias. The fit on all 100 seasons ("full") is the ceiling.
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analytics"))
import duopoly as D, testbed as tb
PRIOR, W = np.array(D.LOGIT_PRIOR), np.array(D.LOGIT_PRIOR_WEIGHT)

def dev(y, mu):
    mu = np.maximum(mu, 1e-9); return 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0) - (y - mu)).sum()

def eb_prior(skip):
    """Empirical prior from the fitted demand models of the OTHER tournaments (leave this one out)."""
    T = np.array([f["theta"] for v in ["v6.9", "v7", "v7.1", "v7.3", "v7.4"] if v != skip
                  for f in json.load(open(os.path.join(ROOT, "analytics", f"demand_fits_{v}.json"))).values()])
    med = np.median(T, axis=0); sd = (np.percentile(T, 75, axis=0) - np.percentile(T, 25, axis=0)) / 1.35
    return med, 1.0 / (2 * sd ** 2)

def fit(p, r, tau, y, PRIOR=PRIOR, W=W):
    f = lambda t: float(-(y * np.log(D._logit_rate(t, p, r, tau) + 1e-12) - D._logit_rate(t, p, r, tau)).sum() + (W * (t - PRIOR) ** 2).sum())
    return minimize(f, PRIOR, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-3}).x

def one(args):
    key, g, full, ebp, ebw = args
    s1 = g[(g.selling_season == 1) & g.cap].copy()
    s1["left"] = 80 - s1.demand.cumsum().shift(1).fillna(0); s1 = s1[s1.left > 0]
    out = {"key": key}
    for t in (10, 20, 30):
        tr, te = s1[s1.selling_period < t], s1[(s1.selling_period >= t) & (s1.selling_period < 50)]
        if len(te) < 5: return None
        y = te.demand.values
        pred = lambda th: D._logit_rate(np.array(th), te.price.values, te.rival_eff.values, te.tau.values)
        th = fit(tr.price.values, tr.rival_eff.values, tr.tau.values, tr.demand.values)
        te_ = fit(tr.price.values, tr.rival_eff.values, tr.tau.values, tr.demand.values, ebp, ebw)
        out.update({f"y{t}": y.sum(), f"fit{t}": pred(th).sum(), f"prior{t}": pred(PRIOR).sum(), f"full{t}": pred(full).sum(),
                    f"mean{t}": tr.demand.mean() * len(te), f"eb{t}": pred(te_).sum(), f"deb{t}": dev(y, pred(te_)), f"ebprior{t}": pred(ebp).sum(), f"debprior{t}": dev(y, pred(ebp)),
                    f"dfit{t}": dev(y, pred(th)), f"dprior{t}": dev(y, pred(PRIOR)), f"dfull{t}": dev(y, pred(full)),
                    f"dmean{t}": dev(y, np.full(len(y), max(tr.demand.mean(), 1e-3)))})
    return out

if __name__ == "__main__":
    jobs = []
    for v in ["v6.9", "v7", "v7.1", "v7.3", "v7.4"]:
        tb.DATA_GLOB = os.path.join(ROOT, "data", v, "**", "*.csv"); d = tb.load()
        F = json.load(open(os.path.join(ROOT, "analytics", f"demand_fits_{v}.json"))); ebp, ebw = eb_prior(v); print(v, "prior", np.round(ebp, 3), "weights", np.round(ebw, 2))
        for key, g in d.groupby("key"):
            if key in F: jobs.append((v + "/" + key, g, np.array(F[key]["theta"]), ebp, ebw))
    with Pool(os.cpu_count()) as p: rows = [r for r in p.map(one, jobs) if r]
    r = pd.DataFrame(rows); r.to_csv(os.path.join(os.path.dirname(__file__), "early_fit_check.csv"), index=False)
    print(len(r), "matches")
    for t in (10, 20, 30):
        print(f"fit from day {t}: real sales days {t}-49 = {r[f'y{t}'].sum():.0f}")
        for m in ("fit", "eb", "prior", "ebprior", "mean", "full"):
            print(f"   {m:5s} predicted {r[f'{m}{t}'].sum():7.0f} ({100*(r[f'{m}{t}'].sum()/r[f'y{t}'].sum()-1):+5.1f}%)  deviance {r[f'd{m}{t}'].sum():7.0f}")
