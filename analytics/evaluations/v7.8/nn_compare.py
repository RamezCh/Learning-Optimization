"""Neural networks vs XGBoost vs our choice model on the daily-sales task (for the ML presentation).

Same features, target and test as analytics/evaluations/v7.6/xgb_demand.py, now with 9 tournaments
(v6.9 ... v7.5 plus run 6: v7.6, v7.7, q-learning). Leave one tournament out, score D2 (Poisson deviance explained)
on seasons 51-100 of the held-out tournament.

Models
  logit      our choice model, fitted per match on its seasons 1-50 (what the algorithm does)
  xgb        XGBoost count:poisson, settings from the v7.6 grid search
  mlp        neural net, 2 hidden layers x 64 ReLU, Poisson loss, Adam, early stopping on one training tournament
  nn_logit   "structured" neural net: the net sees only the market / time / inventory features (no prices) and
             outputs the choice model's parameters (n, m, b, k); the price response is the logit formula.
             = the choice model, with its parameters predicted by a net from what the past seasons showed.
"""
import sys, os, json, time
import numpy as np, pandas as pd, xgboost as xgb
import jax, jax.numpy as jnp, optax
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics", "evaluations", "v7.6")); sys.path.insert(0, os.path.join(ROOT, "analytics"))
import xgb_demand as X, testbed as tb
X.DATA = ["v6.9", "v7", "v7.1", "v7.3", "v7.4", "v7.5", "v7.6", "v7.7", "q-learning"]
X.HERE = HERE                                     # cache features here
F = X.FEAT
PRICE = ["p", "r", "diff", "ratio", "cheaper", "p_lag1", "r_lag1"]
CTX = [f for f in F if f not in PRICE]

def prep(tr, te, cols):
    A = tr[cols].astype(float).values; m = np.nanmean(A, 0); s = np.nanstd(A, 0) + 1e-6; mi = np.isnan(A).any(0)
    def f(df):
        B = df[cols].astype(float).values; miss = np.isnan(B)
        return np.concatenate([np.where(miss, 0.0, (B - m) / s), miss[:, mi]], 1).astype(np.float32)
    return f(tr), f(te)

def init(key, sizes):
    ps = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key); ps.append((jax.random.normal(k, (a, b)) * np.sqrt(2.0 / a), jnp.zeros(b)))
    return ps

def mlp(ps, x):
    for W, b in ps[:-1]: x = jax.nn.relu(x @ W + b)
    W, b = ps[-1]; return x @ W + b

def rate_mlp(ps, x, aux): return jnp.exp(jnp.clip(mlp(ps, x)[:, 0], -10, 3))

def rate_struct(ps, x, aux):
    o = mlp(ps, x)
    ln_n = jnp.log(1.07) + o[:, 0]; m = 46.4 * jnp.exp(0.5 * jnp.tanh(o[:, 1])) ; b = 0.26 * jnp.exp(jnp.tanh(o[:, 2])); k = 0.64 + 0.5 * jnp.tanh(o[:, 3])
    p, r, tau = aux[:, 0], aux[:, 1], aux[:, 2]
    ours = jnp.exp(jnp.clip(b * (m - p), -50, 50)); theirs = jnp.exp(jnp.clip(b * (m - r), -50, 50))
    return jnp.exp(ln_n + k * tau) * ours / (1 + ours + theirs)

def train(kind, Xtr, ytr, Atr, Xva, yva, Ava, epochs=12, seed=0):
    f = rate_mlp if kind == "mlp" else rate_struct
    ps = init(jax.random.PRNGKey(seed), [Xtr.shape[1], 64, 64, 1 if kind == "mlp" else 4])
    if kind != "mlp": ps[-1] = (ps[-1][0] * 0.01, ps[-1][1])      # start at the prior market
    opt = optax.adam(2e-3); st = opt.init(ps)
    def loss(ps, x, y, a): lam = f(ps, x, a) + 1e-9; return jnp.mean(lam - y * jnp.log(lam))
    @jax.jit
    def step(ps, st, x, y, a):
        l, g = jax.value_and_grad(loss)(ps, x, y, a); u, st = opt.update(g, st); return optax.apply_updates(ps, u), st, l
    pred = jax.jit(f)
    best, best_ps, rng, bs = np.inf, ps, np.random.default_rng(seed), 8192
    for ep in range(epochs):
        idx = rng.permutation(len(ytr))
        for i in range(0, len(idx) - bs + 1, bs):
            j = idx[i:i + bs]; ps, st, _ = step(ps, st, Xtr[j], ytr[j], Atr[j])
        v = X.dev(yva, np.asarray(pred(ps, Xva, Ava)))
        if v < best: best, best_ps, bad = v, ps, 0
        else:
            bad += 1
            if bad >= 2: break
    return lambda Xs, As: np.asarray(pred(best_ps, Xs, As))

def aux(df): return np.stack([df.price.values, df.rival_eff.values, df.tau.values], 1).astype(np.float32)

if __name__ == "__main__":
    t0 = time.time(); d = X.features(); d["tau"] = (d.selling_period - 1) / 99.0; print(len(d), "rows", round(time.time() - t0), "s", flush=True)
    xb = pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v7.6", "xgb_grid.csv")).iloc[0]
    half_path = os.path.join(HERE, "logit_half_fits.json")
    half = json.load(open(half_path)) if os.path.exists(half_path) else {}
    rows = []
    only = sys.argv[1:] or X.DATA
    for hold in only:
        t1 = time.time()
        tr_all, te = d[d.v != hold], d[(d.v == hold) & (d.selling_season > 50)].copy()
        val_v = [v for v in X.DATA if v != hold][-1]
        tr_all = tr_all[tr_all.selling_season % 3 == 0]
        tr, va = tr_all[tr_all.v != val_v], tr_all[tr_all.v == val_v]
        for k, g in d[d.v == hold].groupby("key"):
            if k not in half: half[k] = [float(x) for x in X.logit_fit(g[g.selling_season <= 50])]
        json.dump(half, open(half_path, "w"))
        te["logit"] = np.concatenate([tb.rate(np.array(half[k]), g.price.values, g.rival_eff.values, g.tau.values) for k, g in te.groupby("key", sort=False)])
        bst = xgb.train(dict(X.PARAMS, max_depth=int(xb.max_depth), eta=float(xb.eta), min_child_weight=float(xb.min_child_weight)),
                        xgb.DMatrix(tr_all[F], tr_all.demand), int(xb.trees))
        te["xgb"] = bst.predict(xgb.DMatrix(te[F]))
        for kind, cols in [("mlp", F), ("nn_logit", CTX)]:
            A, B = prep(tr, pd.concat([va, te]), cols); Bva, Bte = B[:len(va)], B[len(va):]
            fn = train(kind, A, tr.demand.values.astype(np.float32), aux(tr), Bva, va.demand.values.astype(np.float32), aux(va))
            te[kind] = fn(Bte, aux(te))
        y = te.demand.values
        for m in ["logit", "xgb", "mlp", "nn_logit"]:
            rows.append(dict(test=hold, model=m, rows=len(te), D2=X.d2(y, te[m].values), bias=100 * (te[m].sum() / y.sum() - 1)))
        print(hold, round(time.time() - t1), "s", {r["model"]: round(r["D2"], 3) for r in rows[-4:]}, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(HERE, "nn_compare" + ("" if not sys.argv[1:] else "_" + "_".join(only)) + ".csv"), index=False)
    r = pd.DataFrame(rows); print(r.pivot(index="test", columns="model", values="D2").round(3).to_string())
    print(r.groupby("model").D2.mean().round(3).to_string())
