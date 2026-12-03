"""
Which demand model predicts our daily sales best on seasons it has not seen?
Fit on seasons 1-50 of every match, score on seasons 51-100 (days we still had seats and a real price).
Score: Poisson log-likelihood per day; pseudo-R2 = 1 - deviance(model) / deviance(per-match constant mean).
Models
  choice     current: buyers n*e^{k tau}, share e^{b(m-p)} / (1 + e^{b(m-p)} + e^{b(m-r)})       (4 parameters / match)
  choice_5p  same choice share, buyers n_j for each 20-day block j = 1..5 (the user's idea)  (7 parameters / match)
  class3     the current model fitted once per demand class (low / medium / high mean sales in seasons 1-50)
  mlr        multiple linear regression: sales ~ p + r + tau + rival selling                    (per match, OLS)
  gbm        gradient-boosted trees, Poisson loss: price, rival price, tau, p - r, rival selling (per match)
Usage: python analytics/evaluations/v6.7/demand_compare.py v6.8 v6.7
"""
import sys, os, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics"))
import testbed as tb

def share(m, b, p, r):
    o = np.exp(np.clip(b * (m - p), -50, 50)); t = np.exp(np.clip(b * (m - r), -50, 50))
    return o / (1 + o + t)

def lam_choice(th, p, r, tau): return np.exp(th[0] + th[3] * tau) * share(np.exp(th[1]), np.exp(th[2]), p, r)
def lam_5p(th, p, r, tau):
    j = np.minimum((tau * 99 // 20).astype(int), 4)
    return np.exp(np.asarray(th[:5])[j]) * share(np.exp(th[5]), np.exp(th[6]), p, r)

def fit(f, x0s, p, r, tau, y):
    def nll(th):
        lam = f(th, p, r, tau) + 1e-12
        return -(y * np.log(lam) - lam).sum()
    best = None
    for x0 in x0s:
        res = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-5, "fatol": 1e-4})
        if best is None or res.fun < best.fun: best = res
    return best.x

def starts4(): return [[np.log(0.4), np.log(m), np.log(b), 0.6] for m in (30, 50, 80) for b in (0.1, 0.25)]
def starts7(th4):
    base = [th4[0] + th4[3] * (j * 20 + 10) / 99 for j in range(5)]
    return [base + [th4[1], th4[2]], [np.log(0.4)] * 5 + [np.log(50), np.log(0.2)]]

def ll(y, lam):
    lam = np.maximum(lam, 1e-6)
    return y * np.log(lam) - lam - gammaln(y + 1)

def one(args):
    key, g = args
    tr, te = g[g.selling_season <= 50], g[g.selling_season > 50]
    X = lambda d: (d.price.values, d.rival_eff.values, d.tau.values, d.demand.values)
    p, r, tau, y = X(tr); pt, rt, taut, yt = X(te)
    out = {"key": key, "n_test": len(yt), "y_test_sum": float(yt.sum()), "mean_train": float(y.mean())}
    th4 = fit(lam_choice, starts4(), p, r, tau, y); out["choice"] = ll(yt, lam_choice(th4, pt, rt, taut)).sum()
    th7 = fit(lam_5p, starts7(th4), p, r, tau, y); out["choice_5p"] = ll(yt, lam_5p(th7, pt, rt, taut)).sum()
    out["null"] = ll(yt, np.full(len(yt), y.mean())).sum()
    out["sat"] = ll(yt, yt.astype(float)).sum()
    F = lambda pp, rr, tt: np.c_[np.ones(len(pp)), pp, np.minimum(rr, 200), tt, (rr < 200).astype(float)]
    beta, *_ = np.linalg.lstsq(F(p, r, tau), y, rcond=None); out["mlr"] = ll(yt, F(pt, rt, taut) @ beta).sum()
    from sklearn.ensemble import HistGradientBoostingRegressor
    G = lambda pp, rr, tt: np.c_[pp, np.minimum(rr, 200), tt, pp - np.minimum(rr, 200), (rr < 200).astype(float)]
    gb = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40)
    gb.fit(G(p, r, tau), y); out["gbm"] = ll(yt, gb.predict(G(pt, rt, taut))).sum()
    # does the model say: higher price -> fewer sales? (share of test days where +$5 lowers predicted sales)
    out["mono_choice"] = float(np.mean(lam_choice(th4, pt + 5, rt, taut) < lam_choice(th4, pt, rt, taut)))
    out["mono_gbm"] = float(np.mean(gb.predict(G(pt + 5, rt, taut)) <= gb.predict(G(pt, rt, taut))))
    out["th4"] = list(map(float, th4))
    return out

def main(versions):
    jobs, data = [], {}
    for v in versions:
        tb.set_data(v); D = tb.load()
        D = D[(D.price < 120)]
        keys = sorted(D.key.unique())
        if len(keys) > 70: keys = keys[::3]
        for k in keys:
            g = D[D.key == k]
            if g[g.selling_season <= 50].demand.sum() < 20 or g[g.selling_season > 50].demand.sum() < 20:
                continue                                        # dead market: nothing to predict
            jobs.append((v + "/" + k, D[D.key == k][["selling_season", "price", "rival_eff", "tau", "demand"]].copy()))
    with Pool(2) as pool:
        res = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    # class3: pooled choice model per demand class (terciles of mean training sales)
    q = res.mean_train.quantile([1 / 3, 2 / 3]).values
    res["cls"] = np.where(res.mean_train < q[0], 0, np.where(res.mean_train > q[1], 2, 1))
    J = dict(jobs)
    for c in range(3):
        ks = res.key[res.cls == c]
        tr = pd.concat([J[k][J[k].selling_season <= 50] for k in ks])
        th = fit(lam_choice, starts4(), tr.price.values, tr.rival_eff.values, tr.tau.values, tr.demand.values)
        for k in ks:
            te = J[k][J[k].selling_season > 50]
            res.loc[res.key == k, "class3"] = ll(te.demand.values, lam_choice(th, te.price.values, te.rival_eff.values, te.tau.values)).sum()
    res.drop(columns=["th4"]).to_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.7", "demand_compare.csv"), index=False)
    dev = lambda col: 2 * (res.sat - res[col]).sum()
    print(f"matches {len(res)}, test days {res.n_test.sum():,}")
    for col in ["choice", "choice_5p", "class3", "mlr", "gbm"]:
        better = (res[col] > res.choice + 1).sum(); worse = (res[col] < res.choice - 1).sum()
        print(f"  {col:10s} log-lik/day {res[col].sum() / res.n_test.sum():+.4f}  pseudo-R2 {1 - dev(col) / dev('null'):.4f}"
              f"  vs choice: {res[col].sum() - res.choice.sum():+9.0f}  better/worse matches {better}/{worse}")
    print(f"  higher price -> fewer sales: choice {res.mono_choice.mean():.1%}, gbm {res.mono_gbm.mean():.1%} of test days")

if __name__ == "__main__":
    main(sys.argv[1:] or ["v6.8"])
