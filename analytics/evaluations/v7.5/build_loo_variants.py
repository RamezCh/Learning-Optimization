"""Test copies of duopoly.py (v7.5) whose season-1 prior comes from the OTHER four tournaments only, so a
tournament is never tested with a prior learned from its own matches. Writes variants/v75_<data>.py."""
import os, re, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = ["v6.9", "v7", "v7.1", "v7.3", "v7.4"]

def prior(skip=None):
    T = np.array([f["theta"] for v in DATA if v != skip
                  for f in json.load(open(os.path.join(ROOT, "analytics", f"demand_fits_{v}.json"))).values()])
    med = np.median(T, axis=0); sd = (np.percentile(T, 75, axis=0) - np.percentile(T, 25, axis=0)) / 1.35
    return med, 1.0 / (2 * sd ** 2), len(T)

if __name__ == "__main__":
    src = open(os.path.join(ROOT, "duopoly.py")).read(); os.makedirs(os.path.join(HERE, "variants"), exist_ok=True)
    for v in DATA:
        med, w, n = prior(v)
        s = re.sub(r"LOGIT_PRIOR_S1: Tuple.*\n", lambda _: "LOGIT_PRIOR_S1: Tuple[float, float, float, float] = (%r, np.log(35.0), np.log(0.25), %r)\n" % (round(float(med[0]), 4), round(float(med[3]), 4)), src, count=1)
        s = re.sub(r"LOGIT_PRIOR_WEIGHT_S1: Tuple.*\n", lambda _: "LOGIT_PRIOR_WEIGHT_S1: Tuple[float, float, float, float] = (%r, 1.0, 5.0, 5.0)\n" % round(float(w[0]), 3), s, count=1)
        open(os.path.join(HERE, "variants", f"v75_{v}.py"), "w").write(s)
    med, w, n = prior()
    print("all %d markets: n = %.2f buyers/day, k = %.3f, weight on ln n = %.3f" % (n, np.exp(med[0]), med[3], w[0]))
