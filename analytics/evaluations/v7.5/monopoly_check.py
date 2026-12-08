"""Is the demand model right when the rival has sold out (monopoly days)?

For every match with enough monopoly days: fit the logit demand model on DUOPOLY days of seasons 1-50 only,
then predict our sales on MONOPOLY days of seasons 51-100 (rival removed from the choice -> share w/(1+w)).
Compared with: (a) a scaled version (fitted factor s on monopoly days 1-50, the "x2" idea),
(b) a separate Poisson regression on monopoly days 1-50 (log lambda = a + b*price + c*tau).
Score: Poisson deviance and total-sales bias on monopoly days 51-100.
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics"))
import testbed as tb

def dev(y, mu):
    mu = np.maximum(mu, 1e-9); t = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0)
    return 2 * (t - (y - mu)).sum()

def fit_logit(price, rival, tau, sold):
    def nll(t):
        lam = tb.rate(t, price, rival, tau) + 1e-12
        return -(sold * np.log(lam) - lam).sum() + sum(w * (t[i] - m) ** 2 for i, (m, w) in enumerate(tb.PRIORS))
    best = None
    for m0 in (20, 40, 60, 80):
        for b0 in (0.1, 0.25):
            r = minimize(nll, [np.log(0.34), np.log(m0), np.log(b0), 0.62], method="Nelder-Mead", options={"maxiter": 4000})
            if best is None or r.fun < best.fun: best = r
    return best.x

def fit_pois(X, y):
    def nll(c):
        eta = np.clip(X @ c, -20, 5); return -(y * eta - np.exp(eta)).sum()
    return minimize(nll, np.zeros(X.shape[1]), method="BFGS").x

def one(args):
    key, g = args
    g = g.copy(); g["left"] = 80 - g.groupby("selling_season").demand.transform(lambda q: q.cumsum().shift(1).fillna(0))
    g = g[g.left > 0]                     # days after we sold out tell nothing about demand
    duo = g[g.cap & (g.selling_season <= 50)]; m1 = g[~g.cap & (g.selling_season <= 50)]; m2 = g[~g.cap & (g.selling_season > 50)]
    th = fit_logit(duo.price.values, duo.rival_eff.values, duo.tau.values, duo.demand.values)
    pred = lambda z: tb.rate(th, z.price.values, np.full(len(z), 1000.0), z.tau.values)
    p1, p2 = pred(m1), pred(m2)
    s = m1.demand.sum() / max(p1.sum(), 1e-9)
    X = lambda z: np.c_[np.ones(len(z)), z.price.values / 50, z.tau.values]
    c = fit_pois(X(m1), m1.demand.values); pr = np.exp(np.clip(X(m2) @ c, -20, 5))
    y = m2.demand.values
    return dict(key=key, days=len(m2), sold=y.sum(), logit=p2.sum(), scaled=s * p2.sum(), s=s, reg=pr.sum(),
                dev_logit=dev(y, p2), dev_scaled=dev(y, s * p2), dev_reg=dev(y, pr), dev_null=dev(y, np.full(len(y), m1.demand.mean())),
                duo_share_dd=float(g.cap.mean()))

if __name__ == "__main__":
    frames = []
    for v in ["v6.9", "v7", "v7.1", "v7.3", "v7.4"]:
        tb.DATA_GLOB = os.path.join(ROOT, "data", v, "**", "*.csv"); d = tb.load(); d["key"] = v + "/" + d.key; frames.append(d)
    d = pd.concat(frames)
    jobs = []
    for key, g in d.groupby("key"):
        if (~g.cap[g.selling_season <= 50]).sum() >= 100 and (~g.cap[g.selling_season > 50]).sum() >= 100 and g[~g.cap].demand.sum() >= 50:
            jobs.append((key, g))
    with Pool(os.cpu_count()) as p: rows = p.map(one, jobs)
    r = pd.DataFrame(rows); out = os.path.join(os.path.dirname(__file__), "monopoly_check.csv"); r.to_csv(out, index=False)
    print(len(r), "matches with >=100 monopoly days in both halves")
    for c in ["logit", "scaled", "reg"]:
        print(f"{c:7s} total pred {r[c].sum():8.0f} vs sold {r.sold.sum():8.0f} ({100*(r[c].sum()/r.sold.sum()-1):+.1f}%)  deviance {r['dev_'+c].sum():9.0f}")
    print("null    deviance", round(r.dev_null.sum()))
    print("scale factor s: median %.2f, IQR %.2f-%.2f" % (r.s.median(), r.s.quantile(.25), r.s.quantile(.75)))
