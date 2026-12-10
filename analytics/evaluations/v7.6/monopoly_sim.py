"""Exploiting monopoly: does it pay to plan with the RIVAL's seats too?

Simulator with an endogenous rival: buyers arrive as in the fitted choice model of the match; the rival keeps
its logged prices, sells to its share of buyers (scaled by rho, calibrated so that the model's rival sales match
the observed sell-out days) and sells out after 80 seats; then its buyers choose us or nobody (share w/(1+w)).

Two policies, both planning on the rival's TYPICAL day profile (median over seasons), as our algorithm does:
  own  - DP over our seats only; rival assumed selling until it really sells out, then a monopoly DP.
  joint- DP over (our seats, rival seats): it sees that a higher price sends buyers to the rival, which sells
         out sooner and leaves us the market.
Revenue over 100 seasons with the same random buyers for both.
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from scipy.stats import poisson
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics")); import testbed as tb
G = np.arange(18.0, 100.01, 1.0); C = 80; T = 100; K = 25

MONO_SCALE = float(os.environ.get("MONO_SCALE", "1.0"))   # true monopoly demand vs the model (real data: ~0.89)
PLAN_SCALE = float(os.environ.get("PLAN_SCALE", "1.0"))   # what the policies assume

def rates(th, p, r, tau, mono, scale=1.0):
    n, m, b, k = np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3]
    arr = n * np.exp(k * tau); wu = np.exp(b * (m - p))
    if mono: return scale * arr * wu / (1 + wu), 0.0
    wr = np.exp(b * (m - r)); return arr * wu / (1 + wu + wr), arr * wr / (1 + wu + wr)

def trans(lam):
    """M[s, s'] = P(seats s -> s') with sales min(Poisson(lam), s)."""
    pm = poisson.pmf(np.arange(C + 1), lam); M = np.zeros((C + 1, C + 1))
    for s in range(C + 1):
        M[s, s - np.arange(s)] = pm[:s]; M[s, 0] += 1 - pm[:s].sum()
    return M

def exp_sales(lam):
    """E[min(Poisson(lam), s)] for s = 0..C."""
    pm = poisson.pmf(np.arange(C + 1), lam); sf = 1 - np.cumsum(pm)
    return np.r_[0, np.cumsum(sf[:-1])]

def solve(th, prof, rho, joint):
    """Policy tables. joint: P[t][x, y]; own: (Pd[t][x] duopoly, Pm[t][x] monopoly)."""
    Vm = np.zeros(C + 1); Pm = np.zeros((T + 1, C + 1))
    Vd = np.zeros(C + 1); Pd = np.zeros((T + 1, C + 1))
    V = np.zeros((C + 1, C + 1)); P = np.zeros((T + 1, C + 1, C + 1))
    for t in range(T, 0, -1):
        tau = (t - 1) / 99.0
        bestm = np.full(C + 1, -1.0); bestd = np.full(C + 1, -1.0); best = np.full((C + 1, C + 1), -1.0)
        newPm = np.zeros(C + 1); newPd = np.zeros(C + 1); newP = np.zeros((C + 1, C + 1))
        for p in G:
            lm, _ = rates(th, p, prof[t - 1], tau, True, PLAN_SCALE); M1m = trans(lm)
            vm = p * exp_sales(lm) + M1m @ Vm
            sel = vm > bestm; bestm[sel] = vm[sel]; newPm[sel] = p
            lu, lr = rates(th, p, prof[t - 1], tau, False); M1 = trans(lu)
            vd = p * exp_sales(lu) + M1 @ (Vd if not joint else Vd)
            sel = vd > bestd; bestd[sel] = vd[sel]; newPd[sel] = p
            if joint:
                M2 = trans(rho * lr)
                v = p * exp_sales(lu)[:, None] + M1 @ V @ M2.T
                v[:, 0] = vm                         # rival already sold out: monopoly
                sel = v > best; best[sel] = v[sel]; newP[sel] = p
        Vm, Pm[t] = bestm, newPm
        Vd, Pd[t] = bestd, newPd
        if joint: V, P[t] = best, newP
    return (P if joint else None), Pd, Pm

def calibrate_rho(th, R, cap):
    """rho such that predicted rival sales (at the logged prices, our price = rival price as a proxy) reach 80 on the
    observed sell-out day, median over seasons that sold out."""
    ratios = []
    for s in range(R.shape[0]):
        out = np.where(~cap[s])[0]
        if len(out) == 0: continue
        d = out[0]; tau = np.arange(d) / 99.0
        _, lr = rates(th, R[s, :d], R[s, :d], tau, False)
        if lr.sum() > 1: ratios.append(80.0 / lr.sum())
    return float(np.median(ratios)) if len(ratios) >= 3 else None

def simulate(th, R, rho, pol, seed=1):
    P, Pd, Pm = pol; rng = np.random.default_rng(seed); tot = 0.0; mono_days = 0
    for s in range(R.shape[0]):
        x, y = C, C
        for t in range(1, T + 1):
            if x <= 0: break
            r = R[s, t - 1]; tau = (t - 1) / 99.0
            if P is not None: p = P[t][x, y] if y > 0 else Pm[t][x]
            else: p = Pd[t][x] if y > 0 else Pm[t][x]
            u1, u2 = rng.random(), rng.random()
            if y > 0:
                lu, lr = rates(th, p, r, tau, False)
                d1 = min(int(poisson.ppf(u1, lu)), x); d2 = min(int(poisson.ppf(u2, rho * lr)), y)
                y -= d2
            else:
                lu, _ = rates(th, p, r, tau, True, MONO_SCALE); d1 = min(int(poisson.ppf(u1, lu)), x); mono_days += 1
            x -= d1; tot += p * d1
    return tot, mono_days

def one(args):
    key, th, R, cap = args
    rho = calibrate_rho(th, R, cap)
    if rho is None: return None
    prof = np.nanmedian(R, axis=0)
    own = solve(th, prof, rho, False); jnt = solve(th, prof, rho, True)
    a, ma = simulate(th, R, rho, own); b, mb = simulate(th, R, rho, jnt)
    return dict(key=key, rho=rho, own=a, joint=b, gain=100 * (b / a - 1), mono_own=ma, mono_joint=mb)

if __name__ == "__main__":
    ONLY = set(open(sys.argv[1]).read().split()) if len(sys.argv) > 1 else None
    out_name = os.environ.get("OUT", "monopoly_sim.csv")
    jobs = []
    for v in ["v6.9", "v7", "v7.1", "v7.3", "v7.4", "v7.5"]:
        tb.set_data(v); tb._D = None; d = tb.load(); F = json.load(open(tb.FITS))
        for key, g in d.groupby("key"):
            if key not in F: continue
            cap = g.pivot(index="selling_season", columns="selling_period", values="cap").values.astype(bool)
            if (~cap).any(axis=1).mean() < 0.2: continue          # rival sells out in >= 20% of seasons
            if ONLY and (v + "/" + key) not in ONLY: continue
            R = g.pivot(index="selling_season", columns="selling_period", values="price_competitor").values
            R = np.where(R > 200, np.nan, R); R = pd.DataFrame(R).ffill(axis=1).bfill(axis=1).values
            jobs.append((v + "/" + key, np.array(F[key]["theta"]), R, cap))
    print(len(jobs), "matches where the rival sells out in >= 20% of seasons", flush=True)
    with Pool(os.cpu_count()) as p: rows = [r for r in p.map(one, jobs, chunksize=1) if r]
    r = pd.DataFrame(rows); r.to_csv(os.path.join(os.path.dirname(__file__), out_name), index=False)
    print(r.round(2).to_string()); print("TOTAL joint vs own: %+.2f%%" % (100 * (r.joint.sum() / r.own.sum() - 1)))
