import sys, importlib.util, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("algo", sys.argv[3] if len(sys.argv) > 3 else "duopoly.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
g = pd.read_csv(sys.argv[1]); g = g[g.competition_id == sys.argv[2]]
info = None; rows = []
for s in range(1, 101):
    x = g[g.selling_season == s].sort_values("selling_period")
    own, riv, dem, cap = x.price.values, x.price_competitor.values, x.demand.values, x.competitor_has_capacity.astype(bool).values
    for t in range(1, 102):
        hist = np.array([own[:t - 1], riv[:t - 1]]) if t > 1 else None
        price, info = mod.p(s, t, hist, dem[:t - 1] if t > 1 else None, bool(cap[min(t, 100) - 1]), info)
        if t == 50:
            th = info.get("logit_theta"); rm = info.get("rival_model") or {}
            rows.append(dict(season=s, floor=mod._price_floor(info), follows=mod._rival_follows(info), m=float(np.exp(th[1])) if th is not None else np.nan,
                             reaction=None if rm.get("reaction") is None else [round(float(v), 2) for v in rm["reaction"][:3]], logged=own[49], replay=float(price), sold=int(dem.sum())))
df = pd.DataFrame(rows); df.to_csv("work/ftrace_"+sys.argv[2]+".csv", index=False); print(df.iloc[[0, 1, 2, 3, 4, 5, 10, 20, 30, 49, 50, 60, 99]].to_string()); print("follows share", df.follows.mean(), "floor18 share", (df.floor == 18).mean())
