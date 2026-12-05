import sys, importlib.util, numpy as np, pandas as pd
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
A, B = load(sys.argv[1], "a"), load(sys.argv[2], "b")
g = pd.read_csv(sys.argv[3]); g = g[g.competition_id == sys.argv[4]]
ia = ib = None; diff = 0; n = 0; low = 0
for s in range(1, int(sys.argv[5]) + 1):
    x = g[g.selling_season == s].sort_values("selling_period")
    own, riv, dem, cap = x.price.values, x.price_competitor.values, x.demand.values, x.competitor_has_capacity.astype(bool).values
    for t in range(1, 102):
        h = np.array([own[:t - 1], riv[:t - 1]]) if t > 1 else None; dd = dem[:t - 1] if t > 1 else None; c = bool(cap[min(t, 100) - 1])
        pa, ia = A.p(s, t, h, dd, c, ia); pb, ib = B.p(s, t, h, dd, c, ib)
        n += 1; diff += abs(pa - pb) > 1e-9; low += pa < 17.9
print("days", n, "different prices", diff, "days below $18", low)
