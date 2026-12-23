"""Summary of same_match.py outputs: algorithms against a base on the same matches and draws."""
import sys, glob, numpy as np, pandas as pd
def load(files): return pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["key", "algo", "seed", "season"])
def compare(d, base, algo, top=4):
    a = d[d.algo == base].set_index(["key", "seed", "season"]).rev; b = d[d.algo == algo].set_index(["key", "seed", "season"]).rev
    j = pd.concat([a, b], axis=1, join="inner", keys=["a", "b"]).reset_index(); k = j.groupby("key")[["a", "b"]].sum(); k["d"] = 100 * (k.b / k.a - 1)
    r = np.random.default_rng(0); A = k[["a", "b"]].values; bs = [100 * (x[1] / x[0] - 1) for x in (A[r.integers(len(A), size=len(A))].sum(0) for _ in range(3000))]
    print(f"{algo:26s} vs {base}: {100 * (k.b.sum() / k.a.sum() - 1):+.2f}% [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]  ${(k.b - k.a).sum():+,.0f}  {len(k)} matches, better/worse (>0.5%) {(k.d > .5).sum()}/{(k.d < -.5).sum()}  worst {k.d.min():+.1f}% best {k.d.max():+.1f}%  mean per match {k.d.mean():+.2f}%")
    j["blk"] = pd.cut(j.season, [0, 1, 5, 10, 25, 50, 75, 100]); g = j.groupby("blk", observed=True)[["a", "b"]].sum(); print("   by season:", {str(i): round(100 * (x.b / x.a - 1), 2) for i, x in g.iterrows()})
    if top: k["m"] = k.index.str[-6:]; k = k.sort_values("d"); print("   worst", [(x.m, round(x.d, 1), round(x.b - x.a)) for x in k.head(top).itertuples()], "best", [(x.m, round(x.d, 1), round(x.b - x.a)) for x in k.tail(top).itertuples()])
    return k
if __name__ == "__main__":
    d = load(sys.argv[2:]); 
    for a in d.algo.unique():
        if a != sys.argv[1]: compare(d, sys.argv[1], a)
