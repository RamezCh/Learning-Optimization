"""Summary table of the v7.0 vs v6.9 evaluation (analytics/evaluations/v6.9/evaluate_v70.sh) with bootstrap intervals.
Usage: python analytics/evaluations/v6.9/summarize_v70.py  ->  analytics/evaluations/v6.9/e70_summary.csv"""
import os
import numpy as np, pandas as pd
O = os.path.join(os.path.dirname(os.path.abspath(__file__)))
NEW, OLD = "duopoly.py", "duopoly_v69.py"
CHECKS = [("tb69", "data/v6.9, 100 seasons"), ("tb68", "data/v6.8, 100 seasons"),
          ("tb67d34", "data/v6.7 days 3-4, 20 seasons"), ("tb67", "data/v6.7, 20 seasons"),
          ("tb66", "data/v6.6, 20 seasons"), ("tb65", "data/v6.5, 20 seasons"), ("tb64", "data/v6.4 unseen, 10 seasons"),
          ("cop100", "copier matches, 100 seasons"), ("cop_lag2", "lag-2 copiers"), ("cop_noise", "noisy copiers"),
          ("cop_partial", "partial copiers")]


def boot(new, old, n=4000, seed=0):
    rng = np.random.default_rng(seed); k = len(new)
    idx = rng.integers(0, k, (n, k))
    r = new[idx].sum(1) / old[idx].sum(1) - 1
    return 100 * np.quantile(r, [0.025, 0.975])


rows = []
for tag, label in CHECKS:
    p = os.path.join(O, f"e70_{tag}.csv")
    if not os.path.exists(p):
        continue
    t = pd.read_csv(p); t = t[t[OLD] > 0]
    new, old = t[NEW].to_numpy(float), t[OLD].to_numpy(float)
    lo, hi = boot(new, old); rel = 100 * (new / old - 1)
    rows.append(dict(check=f"{label} ({len(t)} matches)", change=100 * (new.sum() / old.sum() - 1), lo=lo, hi=hi,
                     better=int((new > 1.005 * old).sum()), worse=int((new < 0.995 * old).sum()),
                     worst=rel[old > 1000].min(), best=rel[old > 1000].max(),
                     sellout_new=100 * t[NEW + ":sellout"].mean(), sellout_old=100 * t[OLD + ":sellout"].mean()))

p = os.path.join(O, "e70_sp.csv")
if os.path.exists(p):
    sp = pd.read_csv(p)
    both_new = sp[sp.pair == f"{NEW} vs {NEW}"].groupby("market")[["rev_a", "rev_b"]].sum().sum(1)
    both_old = sp[sp.pair.str.endswith(f"{OLD} vs {OLD}") | (sp.pair == f"{OLD} vs {OLD}")].groupby("market")[["rev_a", "rev_b"]].sum().sum(1)
    m = both_new.index.intersection(both_old.index)
    lo, hi = boot(both_new[m].to_numpy(), both_old[m].to_numpy())
    rows.append(dict(check=f"self-play, v7.0 vs itself compared with v6.9 vs itself ({len(m)} markets)",
                     change=100 * (both_new[m].sum() / both_old[m].sum() - 1), lo=lo, hi=hi,
                     better=int((both_new[m] > 1.005 * both_old[m]).sum()), worse=int((both_new[m] < 0.995 * both_old[m]).sum()),
                     worst=(100 * (both_new[m] / both_old[m] - 1)).min(), best=(100 * (both_new[m] / both_old[m] - 1)).max()))
    mix = sp[sp.pair == f"{NEW} vs {OLD}"].groupby("market")[["rev_a", "rev_b"]].sum()
    if len(mix):
        lo, hi = boot(mix.rev_a.to_numpy(), mix.rev_b.to_numpy())
        rows.append(dict(check=f"self-play, v7.0 against v6.9 head to head ({len(mix)} markets)",
                         change=100 * (mix.rev_a.sum() / mix.rev_b.sum() - 1), lo=lo, hi=hi,
                         better=int((mix.rev_a > 1.005 * mix.rev_b).sum()), worse=int((mix.rev_a < 0.995 * mix.rev_b).sum()),
                         worst=(100 * (mix.rev_a / mix.rev_b - 1)).min(), best=(100 * (mix.rev_a / mix.rev_b - 1)).max()))

for tag, label in [("bots", "simulated classmate rivals"), ("bots_lowm", "simulated rivals, low-price markets")]:
    p = os.path.join(O, f"e70_{tag}.csv")
    if not os.path.exists(p):
        continue
    b = pd.read_csv(p); g = b.groupby(["algo", "key"]).rev.sum().unstack(0)
    new, old = g[NEW].to_numpy(), g[OLD].to_numpy()
    lo, hi = boot(new, old); rel = 100 * (new / np.maximum(old, 1e-9) - 1)
    rows.append(dict(check=f"{label} ({len(g)} rivals)", change=100 * (new.sum() / old.sum() - 1), lo=lo, hi=hi,
                     better=int((new > 1.005 * old).sum()), worse=int((new < 0.995 * old).sum()),
                     worst=rel[old > 100].min(), best=rel[old > 100].max()))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(O, "e70_summary.csv"), index=False)
pd.set_option("display.width", 200)
print(out.round(2).to_string(index=False))
