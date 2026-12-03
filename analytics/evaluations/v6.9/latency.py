"""Time per call of duopoly.p (limits: average <= 0.2 s, maximum 5 s).
Plays duopoly.py against the v6.9 baseline for 30 seasons in three markets (normal, rich, low willingness to pay)
and records the wall time of every call of duopoly.p.
Usage: python analytics/evaluations/v6.9/latency.py [algorithm.py]"""
import os, sys, time, importlib.util
import numpy as np
from scipy.stats import poisson
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics"))
import testbed as tb


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def run(path, theta, seasons=30, seed=1):
    A = load(path, "lat_a"); B = load(os.path.join(ROOT, "analytics/experiments/duopoly_v69.py"), "lat_b")
    ia = ib = None; times = []
    for s in range(1, seasons + 1):
        rng = np.random.default_rng(seed * 1000 + s)
        pa_h, pb_h, sa, sb = [], [], [], []; la = lb = 80
        for t in range(1, 102):
            ha = np.array([pa_h, pb_h]) if t > 1 else None
            hb = np.array([pb_h, pa_h]) if t > 1 else None
            t0 = time.perf_counter()
            p1, ia = A.p(s, t, ha, np.array(sa) if t > 1 else None, lb > 0, ia)
            times.append(time.perf_counter() - t0)
            p2, ib = B.p(s, t, hb, np.array(sb) if t > 1 else None, la > 0, ib)
            if t == 101:
                break
            p1, p2 = float(p1), float(p2); tau = (t - 1) / 99.0
            q1 = int(min(la, poisson.ppf(rng.random(), tb.rate(theta, p1, p2 if lb > 0 else 1000.0, tau)))) if la > 0 else 0
            q2 = int(min(lb, poisson.ppf(rng.random(), tb.rate(theta, p2, p1 if la > 0 else 1000.0, tau)))) if lb > 0 else 0
            la -= q1; lb -= q2; pa_h.append(p1); pb_h.append(p2); sa.append(q1); sb.append(q2)
    return np.array(times)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "duopoly.py")
    markets = {"normal": [np.log(1.0), np.log(55.0), np.log(0.20), 0.6],
               "rich": [np.log(2.0), np.log(80.0), np.log(0.12), 0.8],
               "low_m": [np.log(1.6), np.log(15.0), np.log(0.30), 0.6]}
    allt = []
    for name, th in markets.items():
        t = run(path, np.array(th)); allt.append(t)
        print("%-7s calls %5d  mean %6.1f ms  p99 %6.1f ms  max %6.1f ms" % (name, len(t), 1e3 * t.mean(), 1e3 * np.quantile(t, .99), 1e3 * t.max()))
    t = np.concatenate(allt)
    print("ALL     calls %5d  mean %6.1f ms  p99 %6.1f ms  max %6.1f ms" % (len(t), 1e3 * t.mean(), 1e3 * np.quantile(t, .99), 1e3 * t.max()))
