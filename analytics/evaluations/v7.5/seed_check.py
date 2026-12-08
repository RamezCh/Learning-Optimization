"""Re-run the matches whose revenue moved by more than 3% (results/volatile.csv) with seeds 2 and 3,
v7.4 (analytics/experiments/duopoly_v74.py) vs v7.5 with the leave-one-out season-1 prior (variants/v75_<data>.py,
made by build_loo_variants.py). Result: results/seeds.csv."""
import sys, os, json
import pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics")); import testbed as tb

if __name__ == "__main__":
    vol = pd.read_csv(os.path.join(HERE, "results", "volatile.csv")); rows = []
    base = os.path.join(ROOT, "analytics", "experiments", "duopoly_v74.py")
    for v, g in vol.groupby("v"):
        tb.set_data(v); tb._D = None; F = json.load(open(os.path.join(ROOT, "analytics", f"demand_fits_{v}.json")))
        new = os.path.join(HERE, "variants", f"v75_{v}.py")
        jobs = [(p, k, s, F[k], 0, "perfect") for k in g.key for s in (2, 3) for p in (base, new)]
        with Pool(os.cpu_count()) as pool: res = pool.map(tb._play, jobs, chunksize=1)
        for j, (k, rev, _) in zip(jobs, res):
            rows.append(dict(v=v, key=k, seed=j[2], algo="new" if j[0] == new else "base", rev=sum(rev)))
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "seeds.csv"), index=False)
