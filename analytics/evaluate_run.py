"""Evaluate live tournament logs: revenue / best achievable revenue (oracle O1, prices from $1), per account and by situation.
Usage: python analytics/evaluate_run.py "v7.8/Day 1" "v7.8/Day 2"
Each argument is a folder under data/ with the downloaded logs. The first run fits the demand of every match and solves the
oracle (about 5 minutes per folder on 2 cores); results are kept in analytics/out/."""
import json, os, subprocess, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import testbed as tb
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)

def run_table(v):
    """One row per season (S) and one per match (M) of data/<v>."""
    if not os.path.exists(tb.out_file("oracle", v, "csv")): subprocess.run([sys.executable, os.path.join(HERE, "oracle.py"), "--data", v], check=True)
    tb.set_data(v); d = tb.load(); fits = json.load(open(tb.FITS)); s = pd.read_csv(tb.out_file("oracle", v, "csv")).rename(columns={"o1_floor1": "oracle"})
    d["r"] = d.price_competitor.where(d.rival_eff < 200); d["alone"] = d.r.isna()
    alone = d.groupby(["key", "selling_season"]).alone.sum().rename("mono_days").rename_axis(["key", "season"]).reset_index()
    s = s.merge(alone, on=["key", "season"]); g = d.groupby("key")
    m = pd.DataFrame(dict(rival=g.competitor_id.first(), rival_price=g.r.median(), our_price=g.price.median(), seats=g.demand.sum() / 100,
                          sold_out_seasons=alone[alone.mono_days > 0].groupby("key").size())).fillna({"sold_out_seasons": 0})
    m["buyers"] = np.exp([fits[k]["theta"][0] for k in m.index]); m = m.join(s.groupby("key")[["actual", "oracle"]].sum())
    m["eff"] = 100 * m.actual / m.oracle; m["lost_k"] = (m.oracle - m.actual) / 1e3
    for x in (s, m): x["run"] = v
    m["file"] = [k.split("/")[-2].replace(".csv", "") for k in m.index]; s["file"] = s.key.map(m.file); return s, m

def eff(g): return 100 * g.actual.sum() / g.oracle.sum()

if __name__ == "__main__":
    t = [run_table(v) for v in sys.argv[1:]]; s, m = pd.concat([x[0] for x in t]), pd.concat([x[1] for x in t])
    by = ["run", "file"]; x = m.groupby(by).agg(matches=("eff", "size"), revenue=("actual", "sum"), oracle=("oracle", "sum")); x["% of oracle"] = m.groupby(by).apply(eff)
    x["season 1"] = s[s.season == 1].groupby(by).apply(eff); x["seasons 2-100"] = s[s.season > 1].groupby(by).apply(eff); print(x.round(1).to_string())
    for name, c in {"rival price": pd.cut(m.rival_price, [0, 15, 25, 40, 60, 1e3]), "seasons the rival sold out": pd.cut(m.sold_out_seasons, [-1, 0, 9, 49, 100]),
                    "buyers per day": pd.cut(m.buyers, [0, .5, 1, 2, 1e3])}.items():
        y = m.groupby(c, observed=True).agg(matches=("eff", "size"), lost_k=("lost_k", "sum")); y["% of oracle"] = m.groupby(c, observed=True).apply(eff); y.index.name = name
        y["% of the gap"] = 100 * y.lost_k / m.lost_k.sum(); print("\n" + y.round(1).to_string())
    s["seasons"] = pd.cut(s.season, [0, 1, 10, 25, 50, 75, 100]); print("\n" + s.groupby("seasons", observed=True).apply(eff).round(1).to_string())
    print("\nMost revenue lost ($k)\n" + m.sort_values("lost_k", ascending=False).head(12)[["rival", "eff", "lost_k", "rival_price", "our_price", "seats", "sold_out_seasons", "buyers"]].round(1).to_string())
