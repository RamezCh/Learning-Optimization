"""Live runs 7-9: v7.8 vs v7.8x (XGBoost rival sell-out forecast) by situation. Revenue / oracle (O1, $1 floor)."""
import glob, json, os, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
RUNS = {"16_12_2026": 7, "run8": 8, "run9": 9}
def table():
    S, M = [], []
    for v, run in RUNS.items():
        s = pd.read_csv(f"analytics/oracle_{v}.csv"); fits = json.load(open(f"analytics/demand_fits_{v}.json"))
        raw = pd.concat([pd.read_csv(f).assign(key=lambda d, f=f: v + "/" + os.path.basename(f) + "/" + d.competition_id) for f in glob.glob(f"data/{v}/*.csv")])
        raw["cap"] = raw.competitor_has_capacity.astype(bool); raw["r"] = raw.price_competitor.where(raw.cap & (raw.price_competitor < 200))
        raw["mono"] = raw.r.isna(); raw["rev"] = raw.price * raw.demand
        md = raw.groupby(["key", "selling_season"]).agg(mdays=("mono", "sum"), sold=("demand", "sum"), rmed=("r", "median"), pmed=("price", "median")).reset_index().rename(columns={"selling_season": "season"})
        s = s.drop(columns="sold").merge(md, on=["key", "season"]); s["run"] = run; S.append(s)
        g = raw.groupby("key")
        m = pd.DataFrame(dict(rival=g.competitor_id.first(), rival_price=g.r.median(), rival_sd=raw.groupby(["key", "selling_period"]).r.std().groupby("key").median(),
                              our_price=g.price.median(), sold=g.demand.sum() / 100))
        m["so_seasons"] = md[md.mdays > 0].groupby("key").size().reindex(m.index).fillna(0); m["mono_days"] = 100 * g.mono.mean()
        th = np.array([fits[k]["theta"] for k in m.index]); m["n"], m["wtp"], m["b"], m["k"] = np.exp(th[:, 0]), np.exp(th[:, 1]), np.exp(th[:, 2]), th[:, 3]
        m["copier"] = [fits[k]["copier"] for k in m.index]; m["run"] = run; M.append(m)
    s, m = pd.concat(S), pd.concat(M)
    f = lambda k: "v7.7" if "v7.7" in k else ("v7.8x" if "XGB" in k else "v7.8")
    s["ver"] = s.key.map(f); m["ver"] = m.index.map(f); s["acct"] = s.key.str.split("/").str[1].str.split("_").str[0]; m["acct"] = s.groupby("key").acct.first()
    t = s.groupby("key").agg(actual=("actual", "sum"), oracle=("o1_floor1", "sum"), fair=("o2_floor1", "sum")); m = m.join(t)
    m["eff"] = 100 * m.actual / m.oracle; m["eff_fair"] = 100 * m.actual / m.fair; m["gap"] = (m.oracle - m.actual) / 1e3
    return s, m
def eff(g): return 100 * g.actual.sum() / g.oracle.sum()
def boot(a, b, n=4000, seed=0):
    r = np.random.default_rng(seed); A, B = a[["actual", "oracle"]].values, b[["actual", "oracle"]].values; o = []
    for _ in range(n):
        x, y = A[r.integers(len(A), size=len(A))].sum(0), B[r.integers(len(B), size=len(B))].sum(0); o.append(100 * (y[0] / y[1] - x[0] / x[1]))
    return np.percentile(o, [2.5, 97.5])
if __name__ == "__main__":
    s, m = table(); s.to_pickle("/tmp/w/s.pkl"); m.to_pickle("/tmp/w/m.pkl"); s = s.rename(columns={"o1_floor1": "oracle"})
    print("== account"); x = m.groupby(["run", "acct", "ver"]).apply(lambda g: pd.Series(dict(matches=len(g), eff=eff(g), fair=100 * g.actual.sum() / g.fair.sum(), median=g.eff.median(), under80=(g.eff < 80).sum(), rev=g.actual.sum() / 1e6)))
    x["s1"] = s[s.season == 1].groupby(["run", "acct", "ver"]).apply(eff); x["s2_100"] = s[s.season > 1].groupby(["run", "acct", "ver"]).apply(eff); print(x.round(2))
    a, b = m[m.ver == "v7.8"], m[m.ver == "v7.8x"]
    print("== pooled", eff(a), len(a), eff(b), len(b), "diff CI", boot(a, b)); 
    for r in (7, 8, 9): print(r, eff(b[b.run == r]) - eff(a[a.run == r]), boot(a[a.run == r], b[b.run == r]))
    cuts = {"rival price": pd.cut(m.rival_price, [0, 15, 25, 40, 60, 1e3]), "rival sold out in": pd.cut(m.so_seasons, [-1, 0, 9, 49, 100]),
            "buyers n": pd.cut(m.n, [0, .5, 1, 2, 1e3]), "wtp": pd.cut(m.wtp, [0, 25, 40, 60, 90, 150, 1e9]), "rival price sd": pd.cut(m.rival_sd.fillna(0), [-1, 1, 4, 10, 1e3]), "copier": m.copier}
    for name, c in cuts.items():
        rows = []
        for lab, g in m[m.ver != "v7.7"].groupby(c, observed=True):
            p, q = g[g.ver == "v7.8"], g[g.ver == "v7.8x"]; ci = boot(p, q) if min(len(p), len(q)) > 4 else [np.nan] * 2
            rows.append((lab, len(p), eff(p) if len(p) else np.nan, len(q), eff(q) if len(q) else np.nan, *ci, g.gap.sum(), g.oracle.sum() / 1e3))
        t = pd.DataFrame(rows, columns=[name, "n_78", "eff_78", "n_78x", "eff_78x", "lo", "hi", "gap$k", "oracle$k"]); t["gapshare"] = 100 * t["gap$k"] / t["gap$k"].sum(); print(t.round(1).to_string(index=False))
    s["phase"] = pd.cut(s.season, [0, 1, 5, 10, 25, 50, 75, 100]); s["oracle_"] = s.oracle
    print(s[s.ver != "v7.7"].groupby(["phase", "ver"], observed=True).apply(eff).unstack().round(1))
    s["mg"] = pd.cut(s.mdays, [-1, 0, 5, 20, 50, 100]); print(s[(s.ver != "v7.7") & (s.season > 1)].groupby(["mg", "ver"], observed=True).apply(lambda g: pd.Series(dict(seasons=len(g), eff=eff(g), gap=(g.oracle - g.actual).sum() / 1e3))).unstack().round(1))
    print(m[m.ver != "v7.7"].sort_values("gap", ascending=False).head(30)[["run", "ver", "rival", "eff", "eff_fair", "gap", "rival_price", "rival_sd", "our_price", "sold", "so_seasons", "mono_days", "n", "wtp", "b", "copier"]].round(2).to_string())
