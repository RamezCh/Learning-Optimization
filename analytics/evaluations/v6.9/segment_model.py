"""
Does a demand model built from the game rules predict better than ours?
Rules: buyers arrive Poisson(n e^{k tau}); each belongs to a segment with willingness to pay uniform on [0, cap],
caps ~ $50 / $85 / $150 (segment shares random per simulation); among the fares a buyer can afford, he picks us
or the rival by a logit on the price gap (sensitivity b). If only one fare is affordable he buys it.
  P_s(us) = [ (cap - max(p,r))^+ * e^{-bp}/(e^{-bp}+e^{-br})  +  (min(r,cap) - p)^+ * 1[p<r] ] / cap
Models fitted on seasons 1-50 of each match, scored on seasons 51-100 (Poisson log-likelihood):
  choice    current model (4 parameters)
  seg3      3 segments, caps fixed at 50/85/150 (n, k, b, 2 shares = 5 parameters)
  seg3c     3 segments, caps fitted too (8 parameters)
Usage: python analytics/evaluations/v6.9/segment_model.py v6.9 v6.8 v6.7
"""
import sys, os, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, softmax
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics")); sys.path.insert(0, os.path.join(ROOT, "analytics", "evaluations", "v6.7"))
import testbed as tb
from demand_compare import lam_choice, fit, starts4

def seg_share(p, r, b, caps, w):
    rv = np.where(r >= 200, 1e9, r)
    sig = 1.0 / (1.0 + np.exp(np.clip(b * (p - rv), -50, 50)))          # logit share when both affordable
    out = 0.0
    for c, ws in zip(caps, w):
        both = np.clip(c - np.maximum(p, rv), 0, None)
        only = np.where(p < rv, np.clip(np.minimum(rv, c) - p, 0, None), 0.0)
        out = out + ws * (both * sig + only) / c
    return out

def lam_seg(th, p, r, tau, caps=(50.0, 85.0, 150.0)):
    w = softmax(np.r_[0.0, th[3], th[4]])
    return np.exp(th[0] + th[1] * tau) * seg_share(p, r, np.exp(th[2]), caps, w)

def lam_segc(th, p, r, tau):
    caps = np.cumsum(np.exp(th[5:8]))                                     # increasing caps
    return lam_seg(th[:5], p, r, tau, caps)

def ll(y, lam):
    lam = np.maximum(lam, 1e-9); return y * np.log(lam) - lam - gammaln(y + 1)

def one(args):
    key, g = args
    tr, te = g[g.selling_season <= 50], g[g.selling_season > 50]
    X = lambda d: (d.price.values, d.rival_eff.values, d.tau.values, d.demand.values)
    p, r, tau, y = X(tr); pt, rt, taut, yt = X(te)
    o = {"key": key, "n_test": len(yt)}
    th4 = fit(lam_choice, starts4(), p, r, tau, y); o["choice"] = ll(yt, lam_choice(th4, pt, rt, taut)).sum()
    s5 = [[np.log(1.0), 0.6, np.log(b), a1, a2] for b in (0.1, 0.4) for a1, a2 in ((0, 0), (1, -1), (-1, 1))]
    th5 = fit(lam_seg, s5, p, r, tau, y); o["seg3"] = ll(yt, lam_seg(th5, pt, rt, taut)).sum()
    th8 = fit(lam_segc, [list(th5) + [np.log(50), np.log(35), np.log(65)]], p, r, tau, y)
    o["seg3c"] = ll(yt, lam_segc(th8, pt, rt, taut)).sum()
    o["shares"] = softmax(np.r_[0.0, th5[3], th5[4]]).round(2).tolist(); o["b_seg"] = float(np.exp(th5[2]))
    o["caps_fit"] = np.cumsum(np.exp(th8[5:8])).round(0).tolist()
    o["null"] = ll(yt, np.full(len(yt), y.mean())).sum(); o["sat"] = ll(yt, yt.astype(float)).sum()
    return o

if __name__ == "__main__":
    jobs = []
    for v in sys.argv[1:] or ["v6.9"]:
        tb.set_data(v); D = tb.load(); D = D[D.price < 120]
        keys = sorted(D.key.unique()); keys = keys[::3] if len(keys) > 70 else keys
        for k in keys:
            g = D[D.key == k]
            if g[g.selling_season <= 50].demand.sum() >= 20 and g[g.selling_season > 50].demand.sum() >= 20:
                jobs.append((v + "/" + k, g[["selling_season", "price", "rival_eff", "tau", "demand"]].copy()))
    with Pool(2) as pool:
        res = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    res.to_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "segment_model.csv"), index=False)
    dev = lambda c: 2 * (res.sat - res[c]).sum()
    print(f"matches {len(res)}, test days {res.n_test.sum():,}")
    for c in ["choice", "seg3", "seg3c"]:
        print(f"  {c:7s} pseudo-R2 {1 - dev(c) / dev('null'):.4f}  log-lik vs choice {res[c].sum() - res.choice.sum():+8.0f}"
              f"  better/worse matches {(res[c] > res.choice + 1).sum()}/{(res[c] < res.choice - 1).sum()}")
