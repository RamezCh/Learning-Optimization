"""Is the demand model good?  Out-of-sample checks on data/v6.9 (fit seasons 1-50, test seasons 51-100).
Metrics (count data, so no ordinary/adjusted R^2):
  - Poisson deviance pseudo-R^2 = 1 - D(model) / D(constant mean per match)          (daily)
  - log-likelihood per test day, vs the constant-mean baseline
  - calibration: mean observed vs mean predicted sales in 10 bins of predicted sales
  - price response: observed vs predicted sale rate by our price minus the rival's
  - season totals: mean absolute error and correlation of predicted vs actual seats per season
Output: analytics/evaluations/v6.9/demand_calibration.csv (bins), imgs/v70_calibration.png, printed summary."""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics")); sys.path.insert(0, os.path.join(ROOT, "analytics", "evaluations", "v6.7"))
import testbed as tb
import demand_compare as dc


def one(args):
    key, g = args
    tr, te = g[g.selling_season <= 50], g[g.selling_season > 50]
    th = dc.fit(dc.lam_choice, dc.starts4(), tr.price.values, tr.rival_eff.values, tr.tau.values, tr.demand.values)
    lam = dc.lam_choice(th, te.price.values, te.rival_eff.values, te.tau.values)
    out = te[["selling_season", "selling_period", "price", "rival_eff", "demand"]].copy()
    out["pred"] = lam; out["null"] = tr.demand.mean(); out["key"] = key
    return out


def main():
    tb.set_data("v7.3"); Dd = tb.load(); Dd = Dd[(Dd.price < 120) & Dd.key.str.contains("DeftDalmatian_1")]
    jobs = []
    for k in sorted(Dd.key.unique()):
        g = Dd[Dd.key == k]
        if g[g.selling_season <= 50].demand.sum() >= 20 and g[g.selling_season > 50].demand.sum() >= 20:
            jobs.append((k, g[["selling_season", "selling_period", "price", "rival_eff", "tau", "demand"]].copy()))
    with Pool(2) as pool:
        T = pd.concat(pool.map(one, jobs, chunksize=1))
    T.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos_v73dd.csv.gz"), index=False)
    y, mu, mu0 = T.demand.values, np.maximum(T.pred.values, 1e-9), np.maximum(T.null.values, 1e-9)
    dev = lambda m: 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m))
    r2 = 1 - dev(mu) / dev(mu0)
    ll = lambda m: np.mean(y * np.log(m) - m)
    T["bin"] = pd.qcut(T.pred.rank(method="first"), 10, labels=False)
    cal = T.groupby("bin").agg(pred=("pred", "mean"), obs=("demand", "mean"), n=("demand", "size")).reset_index()
    gap = (T.price - np.minimum(T.rival_eff, 200)).clip(-30, 30)
    T["gap"] = pd.cut(gap, bins=[-31, -15, -8, -4, -1, 1, 4, 8, 15, 31])
    pr = T[T.rival_eff < 200].groupby("gap", observed=True).agg(pred=("pred", "mean"), obs=("demand", "mean"), n=("demand", "size")).reset_index()
    S = T.groupby(["key", "selling_season"]).agg(a=("demand", "sum"), p=("pred", "sum")).reset_index()
    mae = np.mean(np.abs(S.a - S.p)); corr = np.corrcoef(S.a, S.p)[0, 1]
    cal.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_calibration_v73dd.csv"), index=False)
    print(f"matches {len(jobs)}, test days {len(T):,}")
    print(f"pseudo-R2 (deviance, daily) {r2:.3f}; log-lik/day model {ll(mu):+.4f} vs constant {ll(mu0):+.4f}")
    print(f"calibration: max |obs-pred| over deciles {np.max(np.abs(cal.obs - cal.pred)):.3f} seats/day; slope {np.polyfit(cal.pred, cal.obs, 1)[0]:.3f}")
    print(f"season totals: MAE {mae:.2f} seats, corr {corr:.3f}, mean seats {S.a.mean():.1f}")
    print(f"WAPE season {100*np.abs(S.a-S.p).sum()/S.a.sum():.1f}%  bias {100*(S.p.sum()/S.a.sum()-1):+.2f}%")
    W = T.assign(w=(T.selling_season-1)//1).groupby(["key","selling_season"])
    T["blk"] = 0
    print(f"WAPE daily {100*np.abs(T.demand-T.pred).sum()/T.demand.sum():.1f}%")
    from scipy.special import gammaln
    lam = np.maximum(T.pred.values, 1e-12); fl = np.floor(lam)
    mad = 2 * np.exp(-lam + (fl + 1) * np.log(lam) - gammaln(fl + 1))     # E|Y - lambda| for Poisson(lambda)
    print(f"WAPE daily of a perfect forecast (model as truth) {100*mad.sum()/lam.sum():.1f}%; mean predicted seats/day {lam.mean():.3f}")
    print(pr.round(3).to_string(index=False))

    from plot_style import apply_style, plt
    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    mx = max(cal.pred.max(), cal.obs.max()) * 1.08
    ax[0].plot([0, mx], [0, mx], color="#8A94A6", lw=1.5, ls="--", label="perfect calibration")
    ax[0].plot(cal.pred, cal.obs, "o-", color="#00897B", lw=2.5, ms=8, label="choice model (unseen seasons)")
    ax[0].set_xlabel("Predicted seats per day (decile mean)"); ax[0].set_ylabel("Observed seats per day")
    ax[0].set_title("Calibration: predicted vs observed"); ax[0].legend(loc="upper left")
    x = np.arange(len(pr))
    ax[1].bar(x - 0.2, pr.obs, 0.4, color="#00897B", label="observed")
    ax[1].bar(x + 0.2, pr.pred, 0.4, color="#E76F51", label="predicted")
    ax[1].set_xticks(x); ax[1].set_xticklabels([str(i).replace("(", "").replace("]", "").replace(", ", " to ") for i in pr.gap], rotation=30, fontsize=9)
    ax[1].set_xlabel("Our price minus rival price ($)"); ax[1].set_ylabel("Seats per day")
    ax[1].set_title("Price response: predicted vs observed by price gap"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "imgs", "v70_calibration.png"), dpi=170)


if __name__ == "__main__":
    main()
