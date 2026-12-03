"""Offline DP evaluation: same fitted demand model, same rival forecast, with vs without dynamic programming.

For each match (DeftDalmatian, both runs, matches against our own accounts excluded) and each of its 100 seasons:
  with DP     : prices from the Bellman policy POL[t][s], planned on the rival's typical price per day
  without DP  : every day the best single-day price argmax_p p * lambda(p, typical rival), seats only as a stop
Both are evaluated exactly (expected revenue, no random draws) against that season's ACTUAL logged rival prices.
Floor as in the algorithm: $18, $5 where the fitted willingness to pay m < $25.
"""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics"))
import testbed as tb
import oracle as O

OWN = {"ProficientCivet", "AirborneTody", "AirboneTody", "DeftDalmatian"}
rows = []
for ver, f in [("v7", "DeftDalmatian_2.csv"), ("v7.1", "DeftDalmatian_4.csv")]:
    tb.set_data(ver); D = tb.load(); fits = json.load(open(tb.FITS))
    raw = pd.read_csv(os.path.join(ROOT, "data", ver, f)); rival_of = raw.groupby("competition_id").competitor_id.first()
    for key in sorted(k for k in fits if f in k):
        cid = key.split("/")[-1]
        if rival_of[cid] in OWN:
            continue
        theta, copier = np.array(fits[key]["theta"]), bool(fits[key]["copier"])
        floor = 5.0 if np.exp(theta[1]) < 25 else 18.0
        grid = np.arange(floor, 100.01, 1.0)
        g = D[D.key == key]; R = g.rival_eff.values.reshape(-1, O.T)
        typical = np.nanmedian(np.where(R < 200, R, np.nan), axis=0)
        typical = pd.Series(typical).ffill().bfill().fillna(1000.0).values
        _, POL_dp = O.dp_solve(theta, typical, grid, copier)
        POL_sd = np.zeros_like(POL_dp)
        for t in range(1, O.T + 1):
            r = grid if copier else typical[t - 1]
            POL_sd[t] = grid[int(np.argmax(grid * tb.rate(theta, grid, r, (t - 1) / 99.0)))]
        for s in range(R.shape[0]):
            rows.append(dict(key=key, run=ver, match=cid, rival=rival_of[cid], season=s + 1, m=float(np.exp(theta[1])),
                             dp=O.dp_evaluate(theta, R[s], POL_dp, copier), sd=O.dp_evaluate(theta, R[s], POL_sd, copier)))
        print(key, rival_of[cid], flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dp_offline.csv"), index=False)
m = df.groupby(["run", "match", "rival"])[["dp", "sd", "m"]].agg({"dp": "sum", "sd": "sum", "m": "first"})
m["gain%"] = 100 * (m.dp / m.sd - 1)
print(m.sort_values("gain%").round(1).to_string())
print("total gain %", 100 * (df.dp.sum() / df.sd.sum() - 1), "seasons DP better", (df.dp > df.sd + 0.5).mean(),
      "worse", (df.dp < df.sd - 0.5).mean(), "matches", df.match.nunique())
