"""Same matches, same buyers' random draws, two or more algorithms; keeps the revenue of every season.
Usage: python analytics/same_match.py "v7.8/Day 2" analytics/out/test.csv 50 1 duopoly.py experiments/duopoly_v81.py [--match id,id] [--react]
  <data folder> <out.csv> <seasons> <seeds> <algo.py ...>; --react: the rival answers our price (run reactions.py first)
  then: python analytics/same_summary.py duopoly.py analytics/out/test.csv"""
import sys, os, json, zlib
import numpy as np, pandas as pd, scipy.special
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics")); import testbed as tb

class _FastPoisson:                       # same values as scipy.stats.poisson.ppf, without its overhead per call
    @staticmethod
    def ppf(u, lam):
        k, p = 0, np.exp(-lam); c = p
        while c < u and k < 200: k += 1; p *= lam / k; c += p
        return k
tb.poisson = _FastPoisson
class _FastCdf:                           # scipy.stats.poisson.cdf without its overhead (scipy calls the same function)
    @staticmethod
    def cdf(k, mu): return scipy.special.pdtr(k, mu)
_orig = tb._module

REACT_TOP = float(os.environ.get('REACT_TOP', 0.995))   # highest price the rival is moved to (quantile of its logged prices)
REACT = None                              # --react: {key: (b, c)}; the rival answers our price as it did in the logs
def play_react(path, key, seed, fit, n):
    """r_t = logged r_t + b (our price yesterday - logged) + c (its price yesterday - logged): with our logged prices the
    log comes out unchanged. b, c: least squares on the match's own log. Sell-out days as logged."""
    b, c = REACT[key]; g = tb._D[tb._D.key == key]; rl = g.price_competitor.values.reshape(-1, 100); pl = g.price.values.reshape(-1, 100); caps = g.cap.values.reshape(-1, 100)
    lo, hi = np.min(rl[caps]), np.quantile(rl[caps], REACT_TOP); mod = tb._module(path); th = fit["theta"]; info, rev, seats = None, [], []
    for s in range(1, n + 1):
        rng = np.random.default_rng(seed * 100003 + s * 7919 + zlib.crc32(key.encode()) % 9973); draws = rng.random(100); own, riv, sold, left = [], [], [], 80
        for t in range(1, 101):
            cap = bool(caps[s - 1, t - 1]); r = float(rl[s - 1, t - 1])
            if cap and t > 1 and caps[s - 1, t - 2] and pl[s - 1, t - 2] < 120 and own[-1] < 120:
                r = float(np.clip(r + b * (own[-1] - pl[s - 1, t - 2]) + c * (riv[-1] - rl[s - 1, t - 2]), lo, max(hi, r)))
            price, info = mod.p(s, t, np.array([own, riv]) if t > 1 else None, np.array(sold) if t > 1 else None, cap, info); price = float(price)
            lam = tb.rate(th, price, r if (cap and r < 200) else 1000.0, (t - 1) / 99.0)
            q = int(min(left, _FastPoisson.ppf(draws[t - 1], lam))) if left > 0 else 0
            left -= q; own.append(price); riv.append(r); sold.append(q)
        mod.p(s, 101, np.array([own, riv]), np.array(sold), caps[s - 1, -1], info); rev.append(float(np.dot(own, sold))); seats.append(int(sum(sold)))
    return key, rev, seats

def job(a):
    path, key, seed, fit, n = a
    def module(p):
        m = _orig(p); m.poisson = _FastCdf; return m
    tb._module = module
    k, rev, seats = tb._play((path, key, seed, fit, n, "perfect")) if REACT is None else play_react(path, key, seed, fit, n)
    return [(key, os.path.basename(path), seed, s + 1, r, q) for s, (r, q) in enumerate(zip(rev, seats))]

if __name__ == "__main__":
    args = sys.argv[1:]; ids = None
    if "--react" in args: args.remove("--react"); REACT = json.load(open(os.path.join(tb.OUT, "reactions.json")))
    if "--match" in args: i = args.index("--match"); ids = args[i + 1].split(","); args = args[:i]
    v, out, n, seeds, algos = args[0], args[1], int(args[2]), int(args[3]), [os.path.abspath(p) for p in args[4:]]
    tb.set_data(v); tb._D = tb.load(); fits = tb.fit_all(tb._D, 2)
    keys = [k for k in sorted(fits) if (ids is None or k.split("/")[-1] in ids) and (REACT is None or k in REACT)]
    jobs = [(p, k, s, fits[k], n) for k in keys for s in range(1, seeds + 1) for p in algos]
    rows = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            rows += r
            if i % 20 == 19 or i == len(jobs) - 1:
                pd.DataFrame(rows, columns=["key", "algo", "seed", "season", "rev", "seats"]).to_csv(out, index=False); print(i + 1, "/", len(jobs), flush=True)
    print("DONE", flush=True)
