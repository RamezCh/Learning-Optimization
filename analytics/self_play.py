"""Our versions against each other (accounts do meet): both sell 80 seats, same buyers choose between them, 40 seasons.
Usage: python analytics/self_play.py experiments/duopoly_v82.py"""
import sys, os, json, numpy as np, importlib.util
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.join(ROOT, "analytics")); import testbed as tb
def load(p, i):
    s = importlib.util.spec_from_file_location("sp%d" % i, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def play(pa, pb, th, S=40, seed=1):
    A, B = load(pa, 1), load(pb, 2); ia = ib = None; rng = np.random.default_rng(seed); ra = rb = 0.0
    for s in range(1, S + 1):
        a, b, qa, qb = [], [], [], []
        for t in range(1, 102):
            la, lb = 80 - sum(qa), 80 - sum(qb)
            x, ia = A.p(s, t, np.array([a, b]) if t > 1 else None, np.array(qa) if t > 1 else None, lb > 0, ia); y, ib = B.p(s, t, np.array([b, a]) if t > 1 else None, np.array(qb) if t > 1 else None, la > 0, ib)
            if t == 101: break
            x, y = float(x), float(y); tau = (t - 1) / 99.0
            q1 = min(la, rng.poisson(tb.rate(th, x, y if lb else 1000.0, tau))); q2 = min(lb, rng.poisson(tb.rate(th, y, x if la else 1000.0, tau)))
            a.append(x); b.append(y); qa.append(q1); qb.append(q2); ra += x * q1; rb += y * q2
    return ra / S, rb / S
if __name__ == "__main__":
    old, new = os.path.join(ROOT, "duopoly.py"), sys.argv[1]
    for name, th in (("small market", [np.log(.55), np.log(50), np.log(.25), .6]), ("large market", [np.log(1.3), np.log(60), np.log(.25), .6])):
        print(name, "| v7.8 vs v7.8 %.0f / %.0f" % play(old, old, th), "| new vs v7.8 %.0f / %.0f" % play(new, old, th), "| new vs new %.0f / %.0f" % play(new, new, th), flush=True)
