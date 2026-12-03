"""Replay one logged match through duopoly.py with the real history (our prices, rival prices, our sales) and
record, for every day, whether the price is reproduced and the algorithm's state flags.
Usage: python analytics/evaluations/v6.9/replay_match.py data/v7/ProficientCivet_3.csv MqQ6B6 [seasons]"""
import os, sys, importlib.util
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def main(path, cid, seasons=10):
    spec = importlib.util.spec_from_file_location("algo_replay", os.path.join(ROOT, "duopoly.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    g = pd.read_csv(path); g = g[g.competition_id == cid]
    info, rows = None, []
    for s in range(1, seasons + 1):
        x = g[g.selling_season == s].sort_values("selling_period")
        own, riv, dem, cap = x.price.values, x.price_competitor.values, x.demand.values, x.competitor_has_capacity.astype(bool).values
        for t in range(1, 102):
            hist = np.array([own[:t - 1], riv[:t - 1]]) if t > 1 else None
            c = bool(cap[t - 1]) if t <= 100 else bool(cap[-1])
            price, info = mod.p(s, t, hist, dem[:t - 1] if t > 1 else None, c, info)
            if t <= 100:
                st = info if isinstance(info, dict) else {}
                flags = {k: st.get(k) for k in st if any(w in k for w in ("copier", "coop", "war", "dp_active", "low_demand", "follower", "dumper"))
                         and isinstance(st.get(k), (bool, int, float, str, type(None)))}
                rows.append(dict(season=s, day=t, logged=own[t - 1], replay=float(price), rival=riv[t - 1], sold=dem[t - 1], **flags))
    df = pd.DataFrame(rows)
    df["match"] = (df.logged - df.replay).abs() < 0.06
    return df


if __name__ == "__main__":
    df = main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
    out = os.path.join(ROOT, "work", f"replay_{sys.argv[2]}.csv"); df.to_csv(out, index=False)
    print("reproduced", round(df.match.mean(), 3), "of days;", out)
    print(df.columns.tolist())
