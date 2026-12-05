import sys, importlib.util, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("algo", "duopoly.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
g = pd.read_csv(sys.argv[1]); g = g[g.competition_id == sys.argv[2]]
info = None; rows = []
for s in range(1, 101):
    x = g[g.selling_season == s].sort_values("selling_period")
    own, riv, dem, cap = x.price.values, x.price_competitor.values, x.demand.values, x.competitor_has_capacity.astype(bool).values
    for t in range(1, 102):
        hist = np.array([own[:t - 1], riv[:t - 1]]) if t > 1 else None
        price, info = mod.p(s, t, hist, dem[:t - 1] if t > 1 else None, bool(cap[min(t, 100) - 1]), info)
        if t == 50:
            r = mod._rival_response(info)
            rows.append(dict(season=s, resp=None if r is None else round(float(r[1]), 2), floor=mod._price_floor(info), logged=own[49], replay=round(float(price), 2), rival=riv[49], sold=int(dem.sum())))
df = pd.DataFrame(rows); df.to_csv(f"work/rtrace_{sys.argv[2]}.csv", index=False)
print("response active share", df.resp.notna().mean()); print(df.iloc[::8].to_string())
