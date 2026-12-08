"""Figures for the presentation (imgs/deck/*.png). Palette checked with the dataviz validator:
teal #00897B, coral #E76F51, blue #3B7DD8, gold #D4A017 (gold only with direct labels)."""
import os, sys, json
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analytics"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import duopoly as D
import testbed as tb

TEAL, CORAL, BLUE, GOLD = "#00897B", "#E76F51", "#3B7DD8", "#B8860B"
INK, SOFT, GRID = "#1F2A44", "#5A6478", "#E6E2DA"
OUT = os.path.join(ROOT, "imgs", "deck")
PRES = os.path.join(ROOT, "analytics", "evaluations", "presentation")
plt.rcParams.update({"text.parse_math": False, "font.size": 15, "axes.edgecolor": "#C9C3B8", "axes.labelcolor": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlesize": 18, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linestyle": "-",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.dpi": 170, "savefig.bbox": "tight", "legend.frameon": False})
FITS = json.load(open(os.path.join(ROOT, "analytics", "demand_fits_v6.9.json")))
tb.set_data("v6.9"); DATA = tb.load()
KEY = [k for k in FITS if k.endswith("QJUrrM")][0]
TH = np.array(FITS[KEY]["theta"])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print(name)


def demand_visual():
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    days = np.arange(1, 101); tau = (days - 1) / 99
    C = np.array([np.exp(np.array(f["theta"])[0] + np.array(f["theta"])[3] * tau) for f in FITS.values()])
    lo, med, hi = np.percentile(C, [10, 50, 90], axis=0)
    ax[0].fill_between(days, lo, hi, color=TEAL, alpha=0.15, label="10%-90% of the 60 markets")
    ax[0].plot(days, med, color=TEAL, lw=3, label="median market")
    ax[0].plot(days, np.exp(TH[0] + TH[3] * tau), color=CORAL, lw=2.5, ls="--", label="market A")
    ax[0].text(100, hi[-1] + 0.12, f"{hi[-1]:.1f}", color=TEAL, ha="right", fontsize=13); ax[0].text(100, med[-1] + 0.12, f"{med[-1]:.1f}", color=TEAL, ha="right", fontsize=13)
    ax[0].text(1.5, hi[0] + 0.12, f"{hi[0]:.1f}", color=TEAL, fontsize=13); ax[0].text(1.5, med[0] + 0.12, f"{med[0]:.1f}", color=TEAL, fontsize=13)
    ax[0].set_title("Buyers arriving per day: fitted n·e^(kτ), latest tournament"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Buyers per day (all options)")
    ax[0].legend(loc="upper left", fontsize=13); ax[0].set_xlim(1, 100); ax[0].set_ylim(0, max(hi) * 1.25)
    g = DATA[(DATA.key == KEY) & (DATA.price < 120) & (DATA.rival_eff < 120)].copy()
    g["arr"] = np.exp(TH[0] + TH[3] * g.tau.values)
    g["bin"] = pd.cut(g.price - g.rival_eff, [-40, -12, -8, -4, 0, 4, 8, 40])
    a_ = g.groupby("bin", observed=True).agg(sold=("demand", "sum"), arr=("arr", "sum"), n=("demand", "size"), gap=("price", lambda x: 0)).reset_index()
    mid = g.groupby("bin", observed=True).apply(lambda h: (h.price - h.rival_eff).mean()).values
    a_["share"] = a_.sold / a_.arr; a_["mid"] = mid; a_ = a_[a_.n >= 150]
    gp = np.linspace(-30, 25, 200); r0 = 51.0
    o = np.exp(np.exp(TH[2]) * (np.exp(TH[1]) - (r0 + gp))); t = np.exp(np.exp(TH[2]) * (np.exp(TH[1]) - r0))
    ax[1].plot(gp, o / (1 + o + t), color=CORAL, lw=3, label="model: e^b(m-p) / (1 + e^b(m-p) + e^b(m-r))")
    ax[1].scatter(a_.mid, a_.share, s=np.clip(a_.n / 12, 30, 300), color=TEAL, zorder=3, label="observed: seats sold / buyers arriving")
    ax[1].axvline(0, color=SOFT, ls="--", lw=1.2); ax[1].text(0.8, 0.95, "same price\nas the rival", color=SOFT, fontsize=12, va="top")
    ax[1].set_title("Market A: share of arriving buyers who choose us"); ax[1].set_xlabel("Our price minus the rival's price ($)"); ax[1].set_ylabel("Share choosing us")
    ax[1].legend(loc="lower left", fontsize=12); ax[1].set_ylim(0, 1.06); ax[1].set_xlim(-30, 25)
    print(a_[["bin", "share", "n"]].round(3))
    fig.tight_layout(); save(fig, "demand_visual.png")
    print("arrivals day1 med/p90", med[0].round(2), hi[0].round(2), "day100 med/p90", med[-1].round(2), hi[-1].round(2))


def policy_map():
    rival = float(DATA[(DATA.key == KEY) & (DATA.rival_eff < 200)].rival_eff.median())
    V, P = D._dp_values(TH, rival, 1, floor=18.0)
    M = np.array([[P[t][s] for s in range(1, 81)] for t in range(1, 101)])
    fig, ax = plt.subplots(figsize=(10, 6.2))
    im = ax.imshow(M.T, origin="lower", aspect="auto", extent=[1, 100, 1, 80], cmap="YlGnBu")
    cb = fig.colorbar(im, ax=ax); cb.set_label("Optimal price today ($)")
    ax.set_xlabel("Day of the season"); ax.set_ylabel("Seats left"); ax.grid(False)
    ax.set_title(f"Market A: the DP's price for every (day, seats left), rival at ${rival:.0f}")
    save(fig, "policy_map.png"); print("policy range", M.min(), M.max(), "day1 80 seats", M[0, 79], "day100 80 seats", M[99, 79], "day100 5 seats", M[99, 4])


def randomness():
    g = DATA[DATA.key == KEY].copy()
    g["lam"] = D._logit_rate(TH, g.price.values, g.rival_eff.values, g.tau.values)
    g.loc[g.price >= 120, "lam"] = 0.0
    s = g[g.selling_season == 60]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].bar(s.selling_period, s.demand, color=TEAL, alpha=0.55, width=0.8, label="seats sold that day")
    ax[0].plot(s.selling_period, s.lam, color=CORAL, lw=3, label="model: expected seats λ_t")
    ax[0].set_title("One season: the expected rate is predictable,\nthe daily count around it is not"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Seats")
    ax[0].legend(loc="upper left"); ax[0].set_ylim(0, max(s.demand.max(), 4) + 1)
    a = g[g.price < 120].groupby("selling_period").agg(obs=("demand", "mean"), pred=("lam", "mean")).reset_index()
    ax[1].plot(a.selling_period, a.obs, color=TEAL, lw=2.5, label="observed, mean of 100 seasons")
    ax[1].plot(a.selling_period, a.pred, color=CORAL, lw=3, ls="--", label="model, mean of 100 seasons")
    ax[1].set_title("Averaged over seasons: the systematic part\n(time trend, prices) is captured"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Seats per day")
    ax[1].legend(loc="upper left"); ax[1].set_ylim(0, a[["obs", "pred"]].values.max() * 1.4)
    fig.tight_layout(); save(fig, "randomness.png")


def trajectory():
    g = DATA[(DATA.key == KEY) & (DATA.selling_season == 60)].sort_values("selling_period")
    rival = np.r_[np.nan, g.rival_eff.clip(upper=100).values, g.rival_eff.values[-1]]
    V, POL = D._dp_values(TH, rival, 1, floor=18.0)
    rng = np.random.default_rng(3); seats = 80; P, S, Q = [], [], []
    for t in range(1, 101):
        p = POL[t][seats] if seats > 0 else np.nan
        q = min(rng.poisson(D._logit_rate(TH, p, rival[t], (t - 1) / 99)), seats) if seats > 0 else 0
        P.append(p); S.append(seats); Q.append(q); seats -= q
    days = np.arange(1, 101)
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ax[0].plot(days, rival[1:101], color=SOFT, lw=2, label="rival (logged)")
    ax[0].plot(days, P, color=TEAL, lw=3, label="our DP price")
    ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower left", ncol=2); ax[0].set_title("Market A: one simulated season with the DP")
    ax[0].annotate("A: early, a few $ under the rival", xy=(20, P[19]), xytext=(22, max(P[:40]) + 9), fontsize=14, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    lt = 90; ax[0].annotate("B: rival drops, we stay above:\nfew seats left, each worth more", xy=(lt, P[lt - 1]), xytext=(58, max(P[:40]) + 6), fontsize=14, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    ax[0].set_ylim(min(np.nanmin(P), np.nanmin(rival[1:101])) - 5, max(P[:40]) + 18)
    ax[1].fill_between(days, S, color=CORAL, alpha=0.2); ax[1].plot(days, S, color=CORAL, lw=3)
    ax[1].set_ylabel("Seats left"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylim(0, 85); ax[1].set_xlim(1, 100)
    so = next((d for d, s_ in zip(days, S) if s_ == 0), None)
    if so: ax[1].annotate(f"last seat sold on day {so}", xy=(so, 0), xytext=(so - 30, 30), color=INK, fontsize=14, arrowprops=dict(arrowstyle="->", color=SOFT))
    fig.tight_layout(); save(fig, "trajectory.png")
    return sum(np.nan_to_num(P) * np.array(Q))


def rival_visual():
    g = DATA[(DATA.key == KEY) & (DATA.rival_eff < 120)]
    t0, phi = 30, 0.85; d = np.arange(t0, 100); best = []
    for ss in range(20, 100):
        prof = g[(g.selling_season >= ss - 10) & (g.selling_season < ss)].groupby("selling_period").rival_eff.median().reindex(range(1, 101)).ffill().bfill()
        s = g[g.selling_season == ss].set_index("selling_period").rival_eff.reindex(range(1, 101)).ffill()
        if s.isna().any() or len(g[g.selling_season == ss]) < 100: continue
        fc = prof.loc[d].values + phi ** (d - t0) * (s[t0] - prof[t0])
        best.append((np.mean(np.abs(fc - s.loc[d].values)), ss, prof, s, fc))
    best.sort(key=lambda z: z[0]); err, ss, prof, s, fc = best[len(best) // 2]
    print("rival example season", ss, "MAE", round(err, 2))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].plot(prof.index, prof.values, color=SOFT, lw=2, ls="--", label="profile: median of the last 10 seasons")
    ax[0].plot(s.index[:t0], s.values[:t0], color=INK, lw=2.5, label="rival so far (day 1-30)")
    ax[0].plot(d, fc, color=TEAL, lw=3, label="forecast from day 30")
    ax[0].plot(s.index[t0 - 1:99], s.values[t0 - 1:99], color=CORAL, lw=1.8, alpha=0.8, label="what the rival then did")
    ax[0].set_title("Market A: rival price forecast (a typical season)"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Rival price ($)")
    ax[0].legend(loc="upper left", fontsize=12); ax[0].set_xlim(1, 100)
    th = TH; days = np.arange(50, 101)
    from scipy.stats import poisson
    for p, c in [(45, BLUE), (50, TEAL), (60, CORAL)]:
        lam = np.array([D._logit_rate(th, 51.0, p, (t - 1) / 99) for t in days])   # market A, rival at $51, roles swapped
        cum = np.cumsum(lam); share = poisson.cdf(79, 60 + cum) / poisson.cdf(79, 60)
        ax[1].plot(days, share, color=c, lw=3, label=f"we charge ${p}")
    ax[1].set_title("Market A: P(rival still selling), rival at $51 sold 60 by day 50"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Probability"); ax[1].set_ylim(0, 1.05)
    ax[1].legend(loc="lower left", fontsize=14)
    ax[1].set_xlim(50, 100)
    fig.tight_layout(); save(fig, "rival_visual.png")


def oracle_gap():
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v6.9.csv"))
    m = o.groupby("key").agg(actual=("actual", "sum"), o1=("o1", "sum")).reset_index()
    m["gap"] = (m.o1 - m.actual).clip(lower=0); m = m.sort_values("gap", ascending=False).reset_index(drop=True)
    m["cum"] = 100 * m.gap.cumsum() / m.gap.sum()
    eff = 100 * m.actual.sum() / m.o1.sum()
    fig, ax = plt.subplots(figsize=(15, 5.6)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(1, len(m) + 1)
    ax.bar(x, m.gap / 1000, color=[CORAL if i < 10 else "#C9C3B8" for i in range(len(m))], width=0.8)
    ax.set_xlabel("Matches, sorted by revenue lost to the oracle"); ax.set_ylabel("Revenue lost over 100 seasons ($k)")
    ax2 = ax.twinx(); ax2.plot(x, m.cum, color=TEAL, lw=3); ax2.set_ylim(0, 105); ax2.set_ylabel("Cumulative share of the gap (%)", color=TEAL)
    ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax2.annotate(f"10 matches = {m.cum[9]:.0f}% of the gap", xy=(10, m.cum[9]), xytext=(18, m.cum[9] - 22), color=INK, fontsize=15,
                 fontweight="bold", arrowprops=dict(arrowstyle="->", color=SOFT))
    ax.set_title(f"Latest tournament: we earned {eff:.1f}% of the oracle; the rest is concentrated"); ax.set_xlim(0, len(m) + 1)
    fig.tight_layout(); save(fig, "oracle_gap.png"); print("eff", eff, "top10", m.cum[9])


def waterfall():
    steps = [("$58 hold only\nbefore fit", 0.08), ("no $25 minimum\non DP price", 0.23), ("$5 floor where\nWTP < $25", 1.00), ("rival's remaining\nseats", 0.09)]
    fig, ax = plt.subplots(figsize=(15, 5.6)); base = 0; ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    for i, (lab, v) in enumerate(steps):
        ax.bar(i, v, bottom=base, color=TEAL if v >= 0 else CORAL, width=0.6)
        ax.text(i, base + v + 0.04, f"+{v:.2f}", ha="center", color=INK, fontsize=16, fontweight="bold")
        if i < len(steps) - 1: ax.plot([i + 0.3, i + 0.7], [base + v, base + v], color=SOFT, lw=1.2)
        base += v
    ax.bar(len(steps), base, color=BLUE, width=0.6); ax.text(len(steps), base + 0.04, f"+{base:.2f}%", ha="center", color=INK, fontsize=17, fontweight="bold")
    ax.set_xticks(range(len(steps) + 1)); ax.set_xticklabels([s[0] for s in steps] + ["total"], fontsize=14)
    ax.set_ylabel("Revenue vs previous release (%)"); ax.set_ylim(0, base * 1.2)
    ax.set_title("Each change added on top of the last (test bed, latest tournament, same buyers)")
    fig.tight_layout(); save(fig, "waterfall.png")


def box(ax, x, y, w, h, text, fc, ec, fs=17, tc=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


def arrow(ax, a, b, text=None, off=(0, 0.12), color=SOFT, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=22, color=color, lw=2.2, connectionstyle=f"arc3,rad={rad}"))
    if text: ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=15, color=SOFT)


def mdp_diagram():
    fig, ax = plt.subplots(figsize=(15, 4.8)); ax.set_xlim(0, 15); ax.set_ylim(0, 4.8); ax.axis("off")
    y0, h = 2.4, 1.4
    box(ax, 0.1, y0, 2.6, h, "State\nday t, seats s", "#E0F2EF", TEAL, bold=True)
    box(ax, 3.9, y0, 2.4, h, "Action\nprice p", "#E3EDFB", BLUE, bold=True)
    box(ax, 7.5, y0, 3.2, h, "Random buyers\nD_t ~ Poisson(λ_t)", "#FBE6E0", CORAL, bold=True)
    box(ax, 11.9, y0, 3.0, h, "Next state\nday t+1, seats s − q", "#E0F2EF", TEAL, bold=True)
    for a_, b_ in [((2.75, 3.1), (3.85, 3.1)), ((6.35, 3.1), (7.45, 3.1)), ((10.75, 3.1), (11.85, 3.1))]:
        arrow(ax, a_, b_)
    ax.text(9.1, 4.3, "we sell q = min(D_t, s) seats and earn p · q", ha="center", fontsize=16, color=INK, fontweight="bold")
    arrow(ax, (13.4, 2.35), (1.4, 2.35), rad=-0.12)
    ax.text(7.4, 0.55, "repeat every day until day 100; unsold seats are worth $0", ha="center", fontsize=15, color=SOFT)
    save(fig, "mdp_diagram.png")


def bellman_tree():
    fig, ax = plt.subplots(figsize=(15, 5.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 5.2); ax.axis("off")
    box(ax, 0.2, 2.1, 2.8, 1.2, "Today: day t\n10 seats, try $50", "#E3EDFB", BLUE, bold=True)
    outs = [(4.0, "sell 0 · chance 55%", "V(t+1, 10) = $412"), (2.3, "sell 1 · chance 33%", "$50 + V(t+1, 9) = $431"),
            (0.6, "sell 2 · chance 12%", "$100 + V(t+1, 8) = $447")]
    for y, lab, val in outs:
        arrow(ax, (3.05, 2.7), (4.55, y + 0.45))
        box(ax, 4.6, y, 6.1, 0.9, lab + "  →  " + val, "#F5F2EC", "#C9C3B8", fs=13)
    ax.text(13.1, 3.3, "Value of trying $50", ha="center", fontsize=17, color=INK, fontweight="bold")
    ax.text(13.1, 2.7, "0.55·412 + 0.33·431 + 0.12·447", ha="center", fontsize=14, color=SOFT)
    ax.text(13.1, 2.1, "= $422", ha="center", fontsize=20, color=TEAL, fontweight="bold")
    ax.text(13.1, 1.25, "Do this for every price $18-$100;\nthe best one gives V(t, 10)", ha="center", fontsize=14, color=SOFT)
    ax.text(0.2, 0.05, "Illustrative numbers. Solved from day 100 backwards, so tomorrow's values V(t+1, ·) are already known.", fontsize=13, color=SOFT)
    save(fig, "bellman_tree.png")


def testbed_diagram():
    fig, ax = plt.subplots(figsize=(15, 4.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 4.2); ax.axis("off")
    box(ax, 0.1, 1.3, 4.0, 1.6, "Identical conditions\n• logged rival prices\n• same random buyers", "#FBE6E0", CORAL, fs=16)
    box(ax, 5.4, 2.6, 3.4, 1.1, "Comparison version", "#F5F2EC", "#C9C3B8", bold=True)
    box(ax, 5.4, 0.5, 3.4, 1.1, "Current algorithm", "#E0F2EF", TEAL, bold=True)
    arrow(ax, (4.15, 2.4), (5.35, 3.1)); arrow(ax, (4.15, 1.8), (5.35, 1.05))
    box(ax, 10.2, 1.5, 4.7, 1.2, "Revenue difference\n= effect of the code only", "#E3EDFB", BLUE, bold=True)
    arrow(ax, (8.85, 3.1), (10.15, 2.4)); arrow(ax, (8.85, 1.05), (10.15, 1.8))
    save(fig, "testbed_diagram.png")


if __name__ == "__main__" and len(sys.argv) == 1:
    os.makedirs(OUT, exist_ok=True)
    demand_visual(); policy_map(); randomness(); print("traj revenue", trajectory()); rival_visual(); oracle_gap(); waterfall()
    mdp_diagram(); bellman_tree(); testbed_diagram()


def sim_figures(season=32):
    """Rival forecast, P(rival still selling) and one season, all from our algorithm itself (deck_sim.npz)."""
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_sim.npz"))
    P, Lf, R, C, FP, FS = z["prices"], z["left"], z["rival"], z["cap"], z["fc_path"], z["fc_share"]
    s = season - 1; days = np.arange(1, 101)
    riv = np.where(C[s] & (R[s] < 200), R[s], np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].plot(days[:30], riv[:30], color=INK, lw=2.5, label="rival's price up to day 30 (observed)")
    ax[0].plot(days[30:], FP[s][31:101], color=TEAL, lw=3, label="our forecast, made on day 30")
    ax[0].plot(days[29:], riv[29:], color=CORAL, lw=1.8, alpha=0.85, label="what the rival actually charged")
    mae = np.nanmean(np.abs(FP[s][31:101] - riv[30:]))
    ax[0].set_title(f"Rival price forecast, market A, season {season}"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Rival price ($)")
    ax[0].legend(loc="upper left", fontsize=12); ax[0].set_xlim(1, 100)
    lo_, hi_ = np.nanmin(np.r_[riv, FP[s][31:101]]), np.nanmax(np.r_[riv, FP[s][31:101]])
    ax[0].set_ylim(lo_ - 5, hi_ + 22)
    picks = [(season, BLUE)] + [(ss + 1, c) for ss, c in zip([i for i in range(100) if not C[i][-1] and FS[i][100] < 0.5][:2], [CORAL, GOLD])]
    for ss, c in picks:
        out = int(np.argmin(C[ss - 1])) + 1 if not C[ss - 1][-1] else None
        lab = f"season {ss}: rival " + (f"sold out on day {out}" if out else "never sold out")
        ax[1].plot(days[29:], FS[ss - 1][30:101], color=c, lw=3, label=lab)
        if out: ax[1].scatter([out], [FS[ss - 1][out]], color=c, s=90, zorder=4, edgecolor="white", linewidth=1.5)
    ax[1].set_title("Our estimate on day 30: P(rival still has seats)"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Probability")
    ax[1].legend(loc="lower left", fontsize=12); ax[1].set_ylim(0, 1.05); ax[1].set_xlim(30, 100)
    fig.tight_layout(); save(fig, "rival_visual.png")
    print("forecast MAE season", season, round(mae, 2), "picks", picks, [np.round(FS[p - 1][[60, 90, 100]], 2) for p, _ in picks])
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ours = np.where(Lf[s] > 0, P[s], np.nan)
    ax[0].plot(days, riv, color=SOFT, lw=2, label="rival (logged)")
    ax[0].plot(days, ours, color=TEAL, lw=3, label="our price")
    ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower left", ncol=2); ax[0].set_title(f"Test bed, market A, season {season}: our algorithm against the logged rival")
    left_end = Lf[s][-1] - 0
    ax[1].fill_between(days, Lf[s], color=CORAL, alpha=0.2); ax[1].plot(days, Lf[s], color=CORAL, lw=3)
    ax[1].set_ylabel("Seats left (start of day)"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylim(0, 85); ax[1].set_xlim(1, 100)
    fig.tight_layout(); save(fig, "trajectory.png")
    gap = np.nanmean(ours[:60] - riv[:60]); print("season", season, "revenue", z["rev"][s], "seats left start of day 100", Lf[s][-1], "mean gap days1-60", round(gap, 2),
          "last day with seats", int(np.max(np.where(Lf[s] > 0)[0]) + 1))


def oos_figures():
    """Observed vs predicted on unseen seasons (fit on seasons 1-50, test 51-100), from demand_oos.csv.gz."""
    T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos.csv.gz"))
    a = T[T.key.str.endswith("QJUrrM")]
    s = a[a.selling_season == 88]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].bar(s.selling_period, s.demand, color=TEAL, alpha=0.55, width=0.8, label="seats we sold that day (observed)")
    ax[0].plot(s.selling_period, s.pred, color=CORAL, lw=3, label="model forecast λ_t")
    ax[0].set_title("Market A, season 88 (unseen, typical error): daily sales vs forecast"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Seats")
    ax[0].legend(loc="upper left"); ax[0].set_ylim(0, max(s.demand.max(), 4) + 1.5)
    m = a.groupby("selling_period").agg(obs=("demand", "mean"), pred=("pred", "mean")).reset_index()
    ax[1].plot(m.selling_period, m.obs, color=TEAL, lw=2.5, label="observed: mean of seasons 51-100")
    ax[1].plot(m.selling_period, m.pred, color=CORAL, lw=3, ls="--", label="forecast: mean of seasons 51-100")
    ax[1].set_title("Market A, seasons 51-100 (unseen): mean by day"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Seats per day")
    ax[1].legend(loc="upper left"); ax[1].set_ylim(0, m[["obs", "pred"]].values.max() * 1.45)
    fig.tight_layout(); save(fig, "randomness.png")
    print("market A unseen: days", len(a), "season88 sold", s.demand.sum(), "pred", round(s.pred.sum(), 1))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    g = T.groupby("selling_period").agg(obs=("demand", "mean"), pred=("pred", "mean"), n=("demand", "size")).reset_index()
    ax[0].plot(g.selling_period, g.obs, color=TEAL, lw=2.5, label="observed: our seats sold per day")
    ax[0].plot(g.selling_period, g.pred, color=CORAL, lw=3, ls="--", label="forecast for the same days")
    ax[0].set_title("Observed: our sales per day, 56 matches"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Our seats sold per day (mean)")
    ax[0].legend(loc="upper left", fontsize=13); ax[0].set_ylim(0, g[["obs", "pred"]].values.max() * 1.45); ax[0].set_xlim(1, 100)
    days = np.arange(1, 101); tau = (days - 1) / 99
    Cc = np.array([np.exp(np.array(f["theta"])[0] + np.array(f["theta"])[3] * tau) for f in FITS.values()])
    lo, med, hi = np.percentile(Cc, [10, 50, 90], axis=0)
    ax[1].fill_between(days, lo, hi, color=BLUE, alpha=0.13, label="10%-90% of the 60 matches")
    ax[1].plot(days, med, color=BLUE, lw=3, ls=(0, (6, 3)), label="median match")
    for x_, y_, ha in [(1.5, med[0], "left"), (99, med[-1], "right"), (99, hi[-1], "right"), (1.5, hi[0], "left")]:
        ax[1].text(x_, y_ + 0.12, f"{y_:.1f}", color=BLUE, ha=ha, fontsize=13)
    ax[1].set_title("Inferred, not observed: all buyers per day"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Estimated buyers per day, all options")
    ax[1].legend(loc="upper left", fontsize=13); ax[1].set_xlim(1, 100); ax[1].set_ylim(0, hi.max() * 1.3)
    fig.tight_layout(); save(fig, "demand_visual.png")
    print("all matches obs day1-5", g.obs[:5].mean().round(3), "day96-100", g.obs[95:].mean().round(3), "pred", g.pred[:5].mean().round(3), g.pred[95:].mean().round(3), "max nek", Cc[:, -1].max().round(2))


def observed_only():
    T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos.csv.gz"))
    g = T.groupby("selling_period").agg(obs=("demand", "mean"), pred=("pred", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    ax.plot(g.selling_period, g.obs, color=TEAL, lw=2.5, label="observed: our seats sold per day")
    ax.plot(g.selling_period, g.pred, color=CORAL, lw=3, ls="--", label="our forecast for the same days")
    ax.set_title("Our sales, 56 matches, seasons the model never saw"); ax.set_xlabel("Day of the season"); ax.set_ylabel("Our seats sold per day (mean)")
    ax.legend(loc="upper left", fontsize=14); ax.set_ylim(0, g[["obs", "pred"]].values.max() * 1.35); ax.set_xlim(1, 100)
    fig.tight_layout(); save(fig, "observed_only.png")


def noise_band():
    T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos.csv.gz"))
    a = T[T.key.str.endswith("QJUrrM")]
    s = a[a.selling_season == 88]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].bar(s.selling_period, s.demand, color=TEAL, alpha=0.55, width=0.8, label="seats we sold that day")
    ax[0].plot(s.selling_period, s.pred, color=CORAL, lw=3, label="forecast")
    ax[0].set_title("One unseen season (88): single days are noisy"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Seats")
    ax[0].legend(loc="upper left"); ax[0].set_ylim(0, 5)
    g = a.groupby("selling_period").agg(o=("demand", "sum"), p=("pred", "sum"), n=("demand", "size")).reset_index()
    obs, pred, se = g.o / g.n, g.p / g.n, np.sqrt(g.p) / g.n
    ax[1].fill_between(g.selling_period, pred - 2 * se, pred + 2 * se, color=CORAL, alpha=0.15, label="range pure chance allows (±2 SE)")
    ax[1].plot(g.selling_period, pred, color=CORAL, lw=2.5, ls="--", label="forecast")
    ax[1].plot(g.selling_period, obs, color=TEAL, lw=2.2, label="observed")
    inside = np.mean(np.abs(obs - pred) <= 2 * se)
    ax[1].set_title(f"Mean of seasons 51-100: {inside:.0%} of days inside the chance range"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Seats per day")
    ax[1].legend(loc="upper left", fontsize=13); ax[1].set_ylim(0, (pred + 2 * se).max() * 1.35)
    fig.tight_layout(); save(fig, "randomness.png"); print("inside", inside)


def rival_B():
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_sim_B.npz"))
    C, FS = z["cap"], z["fc_share"]
    seasons = range(10, 100)
    out = np.array([int(np.argmin(C[s])) + 1 if not C[s][-1] else 101 for s in seasons])
    days = np.arange(30, 101)
    actual = np.array([(out > d).mean() for d in days])
    pred = np.array([np.mean([FS[s][d] for s in seasons]) for d in days])
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].hist(out[out <= 100], bins=np.arange(30, 75, 2), color=TEAL, alpha=0.8)
    ax[0].set_title("Market B: day the rival ran out of seats (observed)"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Seasons")
    ax[1].plot(days, actual, color=TEAL, lw=3, label="observed: share of seasons rival still selling")
    ax[1].plot(days, pred, color=CORAL, lw=3, ls="--", label="our estimate on day 30 (average)")
    ax[1].set_title("Our estimate vs what happened, seasons 11-100"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Probability rival still has seats")
    ax[1].legend(loc="upper right", fontsize=13); ax[1].set_ylim(0, 1.05); ax[1].set_xlim(30, 80)
    fig.tight_layout(); save(fig, "rival_B.png")
    print("rival B sellout day median", np.median(out), "range", out.min(), out.max(), "pred=0.5 at day", days[np.argmin(np.abs(pred - 0.5))], "actual 0.5 at", days[np.argmin(np.abs(actual - 0.5))])


def bellman_real():
    from scipy.stats import poisson as po
    V, P = D._dp_values(TH, 51.0, 1, floor=18.0)
    t, s = 90, 10; tau = (t - 1) / 99
    def val(p):
        lam = D._logit_rate(TH, p, 51.0, tau); rows = []
        for d in range(0, s + 1):
            pr = po.pmf(d, lam) if d < s else 1 - po.cdf(s - 1, lam)
            rows.append((d, pr, p * min(d, s) + V[t + 1][s - min(d, s)]))
        return sum(pr * v for _, pr, v in rows), lam, rows
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ev, lam, rows = val(50.0)
    a = ax[0]; a.set_xlim(0, 10); a.set_ylim(0, 5.6); a.axis("off")
    box(a, 0.1, 2.3, 2.4, 1.1, "Day 90, 10 seats\ntry $50", "#E3EDFB", BLUE, fs=15, bold=True)
    p3 = sum(pr for d, pr, _ in rows if d >= 3); v3 = sum(pr * v for d, pr, v in rows if d >= 3) / p3
    outs = [("sell 0", rows[0][1], f"V(91, 10) = ${rows[0][2]:.0f}"), ("sell 1", rows[1][1], f"$50 + V(91, 9) = ${rows[1][2]:.0f}"),
            ("sell 2", rows[2][1], f"$100 + V(91, 8) = ${rows[2][2]:.0f}"), ("sell 3+", p3, f"on average ${v3:.0f}")]
    for i, (lab, pr, txt) in enumerate(outs):
        y = 4.6 - i * 1.25
        arrow(a, (2.55, 2.85), (3.45, y + 0.35))
        box(a, 3.5, y, 6.4, 0.72, f"{lab} · chance {pr:.0%}  →  {txt}", "#F5F2EC", "#C9C3B8", fs=13)
    a.set_title(f"Expected value of $50 = ${ev:.0f}", fontsize=17, color=INK, fontweight="bold")
    prices = np.arange(30, 71, 1.0); vals = np.array([val(p)[0] for p in prices])
    b = ax[1]; b.plot(prices, vals, color=BLUE, lw=3); k = int(np.argmax(vals))
    b.scatter([prices[k]], [vals[k]], color=CORAL, s=120, zorder=4)
    b.annotate(f"best: ${prices[k]:.0f} → ${vals[k]:.0f}\n= V(90, 10)", xy=(prices[k], vals[k]), xytext=(prices[k] + 6, vals[k] - 20), fontsize=14, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    b.set_title("Same calculation for every price"); b.set_xlabel("Price tried today ($)"); b.set_ylabel("Expected revenue, day 90 to departure ($)")
    fig.tight_layout(); save(fig, "bellman_real.png"); print("bellman", ev, P[t][s], prices[k], vals[k], [(o[0], round(o[1], 3)) for o in outs])


def oracle_groups():
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v6.9.csv"))
    m = o.groupby("key").agg(actual=("actual", "sum"), o1=("o1", "sum")).reset_index()
    m["gap"] = (m.o1 - m.actual).clip(lower=0); m = m.sort_values("gap", ascending=False).reset_index(drop=True)
    grp = {"3pgwBd": 0, "3pkyDP": 0, "PC_8/3wMHES": 1, "AT_2/3wMHES": 1, "3gW9NM": 1, "hZbibw": 2, "3VYUGQ": 2, "N8Masp": 3, "4JwgSR": 4, "QJUrrM": 4}
    def g_of(k):
        for kk, v in grp.items():
            a_, b_ = (kk.split("/") + [None])[:2]
            if b_ is None and k.endswith(a_): return v
            if b_ and k.endswith(b_) and (("ProficientCivet_8" in k) if a_ == "PC_8" else ("AirborneTody_2" in k)): return v
        return 5
    m["g"] = [g_of(k) for k in m.key]
    tot = m.gap.sum(); share = m.groupby("g").gap.sum() / tot
    names = ["Rival sells out often", "Low-price market, at our $18 floor", "Old rules overrode the DP", "Near-dead market (oracle unreliable)", "No single clear cause", "Other 50 matches"]
    cols = [CORAL, GOLD, BLUE, "#8A94A6", "#4C5A70", "#D5D0C6"]
    fig, ax = plt.subplots(figsize=(15, 5.6)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(1, len(m) + 1)
    ax.bar(x, m.gap / 1000, color=[cols[g] for g in m.g], width=0.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cols[i], label=f"{names[i]}: {share.get(i, 0):.0%}") for i in range(6)], loc="upper right", fontsize=13, title="Share of the revenue missed", title_fontsize=13)
    ax.set_xlabel("Matches, sorted by revenue missed vs the oracle"); ax.set_ylabel("Revenue missed over 100 seasons ($k)")
    ax.set_title(f"Latest tournament: we earned {100 * m.actual.sum() / m.o1.sum():.1f}% of the oracle; where the rest went"); ax.set_xlim(0, len(m) + 1)
    fig.tight_layout(); save(fig, "oracle_groups.png"); print(share.round(3).to_dict(), "rest eff", (m[m.g == 5].actual.sum() / m[m.g == 5].o1.sum()).round(4))


def calibration_only():
    T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos.csv.gz"))
    T["bin"] = pd.qcut(T.pred.rank(method="first"), 10, labels=False)
    c = T.groupby("bin").agg(pred=("pred", "mean"), obs=("demand", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    mx = max(c.pred.max(), c.obs.max()) * 1.1
    ax.plot([0, mx], [0, mx], color="#94A3B8", lw=1.5, ls="--", label="perfect: forecast = reality")
    ax.plot(c.pred, c.obs, "o-", color=TEAL, lw=2.5, ms=10, label="our model, 10 groups of days")
    ax.set_xlabel("Forecast seats per day (group average)"); ax.set_ylabel("Seats actually sold per day (group average)")
    ax.set_title("Calibration on unseen seasons"); ax.legend(loc="upper left", fontsize=13); ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    fig.tight_layout(); save(fig, "calibration_only.png")


def oracle_groups_v7():
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.csv"))
    m = o.groupby("key").agg(actual=("actual", "sum"), o1=("o1", "sum")).reset_index()
    m["gap"] = (m.o1 - m.actual).clip(lower=0); m = m.sort_values("gap", ascending=False).reset_index(drop=True)
    def g_of(k):
        if "MqQ6B6" in k or "43FGLC" in k: return 0
        if any(c in k for c in ("3jGsU3", "4Wfx4d", "36yStM", "XC4TGx")): return 1
        if "3STMaq" in k: return 2
        if "ANEBrw" in k: return 3
        return 4
    m["g"] = [g_of(k) for k in m.key]
    share = m.groupby("g").gap.sum() / m.gap.sum()
    names = ["Our own accounts met each other", "Priced above the oracle", "Slow learning, low-price market", "No single clear cause", "Other 44 matches"]
    cols = [CORAL, BLUE, GOLD, "#4C5A70", "#D5D0C6"]
    fig, ax = plt.subplots(figsize=(15, 5.6)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(1, len(m) + 1)
    ax.bar(x, m.gap / 1000, color=[cols[g] for g in m.g], width=0.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cols[i], label=f"{names[i]}: {share.get(i, 0):.0%}") for i in range(5)], loc="upper right", fontsize=13,
              title="Share of the revenue missed", title_fontsize=13)
    ax.set_xlabel("Matches, sorted by revenue missed vs the oracle"); ax.set_ylabel("Revenue missed over 100 seasons ($k)")
    ax.set_title(f"Latest tournament (54 matches): we earned {100 * m.actual.sum() / m.o1.sum():.1f}% of the oracle; where the rest went"); ax.set_xlim(0, len(m) + 1)
    fig.tight_layout(); save(fig, "oracle_groups_v7.png"); print(share.round(3).to_dict())


def own_accounts_v7():
    d = pd.read_csv(os.path.join(ROOT, "data", "v7", "ProficientCivet_3.csv")); g = d[d.competition_id == "MqQ6B6"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    for s, c, ls in [(1, BLUE, "-"), (3, CORAL, "-")]:
        x = g[g.selling_season == s]
        ax[0].plot(x.selling_period, x.price, color=c, lw=3, ls=ls, label=f"season {s}: account 1")
        ax[0].plot(x.selling_period, x.price_competitor, color=c, lw=1.6, ls="--", label=f"season {s}: account 2")
    ax[0].axhline(18, color=SOFT, lw=1, ls=":"); ax[0].text(99, 19, "$18 floor", ha="right", color=SOFT, fontsize=13)
    ax[0].set_title("Match MqQ6B6: our two accounts against each other"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Price ($)")
    ax[0].legend(loc="upper right", fontsize=12); ax[0].set_ylim(0, 60)
    s = g.groupby("selling_season").price.apply(lambda p: ((p > 17.5) & (p < 18.5)).mean())
    ax[1].bar(s.index, 100 * s.values, color=CORAL, width=0.8)
    ax[1].set_title(f"Share of days at the $18 floor, per season (mean {100 * s.mean():.0f}%)"); ax[1].set_xlabel("Season"); ax[1].set_ylabel("% of days at $18")
    ax[1].set_ylim(0, 105); ax[1].set_axisbelow(True)
    fig.tight_layout(); save(fig, "own_accounts_v7.png")


def dd_figures():
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.csv")); o = o[o.key.str.contains("DeftDalmatian_2")]
    m = o.groupby("key").agg(actual=("actual", "sum"), o1=("o1", "sum")).reset_index()
    m["gap"] = (m.o1 - m.actual).clip(lower=0); m = m.sort_values("gap", ascending=False).reset_index(drop=True)
    m["cid"] = m.key.str.split("/").str[-1]
    own = {"MqQ6B6", "43FGLC"}
    share_own = m[m.cid.isin(own)].gap.sum() / m.gap.sum()
    fig, ax = plt.subplots(figsize=(15, 5.4)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(1, len(m) + 1)
    ax.bar(x, m.gap / 1000, color=[CORAL if c in own else "#B8C2CC" for c in m.cid], width=0.75)
    for i, c in enumerate(m.cid[:2]): ax.text(i + 1, m.gap[i] / 1000 + 2, c, ha="center", fontsize=13, color=INK)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CORAL, label=f"met our own other account and got stuck low: {share_own:.0%} of lost revenue"), Patch(color="#B8C2CC", label=f"other 16 matches: {1 - share_own:.0%}")], loc="upper right", fontsize=14)
    ax.set_xticks(x); ax.set_xlabel("DeftDalmatian_2's 18 matches, sorted by revenue lost vs the oracle"); ax.set_ylabel("Revenue lost over 100 seasons ($k)")
    ax.set_title(f"Competition run, DeftDalmatian_2: {100 * m.actual.sum() / m.o1.sum():.1f}% of the oracle overall"); ax.set_xlim(0.3, len(m) + 0.7)
    fig.tight_layout(); save(fig, "dd_gap.png")
    d = pd.read_csv(os.path.join(ROOT, "data", "v7", "DeftDalmatian_2.csv")); g = d[d.competition_id == "MqQ6B6"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    for s, c in [(1, BLUE), (3, CORAL)]:
        x_ = g[g.selling_season == s]
        ax[0].plot(x_.selling_period, x_.price, color=c, lw=3, label=f"season {s}: DeftDalmatian_2 (us)")
        ax[0].plot(x_.selling_period, x_.price_competitor, color=c, lw=1.6, ls="--", label=f"season {s}: ProficientCivet (also us)")
    ax[0].axhline(18, color=SOFT, lw=1, ls=":"); ax[0].text(3, 19.5, "$18 floor", color=SOFT, fontsize=13)
    ax[0].set_title("Match MqQ6B6: two copies of our algorithm"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Price ($)")
    ax[0].legend(loc="upper right", fontsize=11); ax[0].set_ylim(0, 62)
    s = g.groupby("selling_season").price.apply(lambda p: ((p > 17.5) & (p < 18.5)).mean())
    ax[1].bar(s.index, 100 * s.values, color=CORAL, width=0.8); ax[1].set_axisbelow(True)
    ax[1].set_title(f"Days at the $18 floor, per season (mean {100 * s.mean():.0f}%)"); ax[1].set_xlabel("Season"); ax[1].set_ylabel("% of days at $18"); ax[1].set_ylim(0, 105)
    fig.tight_layout(); save(fig, "dd_own.png"); print("share own", share_own)


def fix_figure():
    rd = lambda a, b: pd.concat([pd.read_csv(os.path.join(ROOT, "work", a)).query("not pair.str.startswith('duopoly.py')", engine="python"),
                                 pd.read_csv(os.path.join(ROOT, "work", "e71", b))])
    m = rd("sp_mirror_v70.csv", "sp_mirror.csv"); f = rd("sp_follow_v70.csv", "sp_follow.csv")
    m["rev"] = (m.rev_a + m.rev_b) / 2; f["rev"] = f.rev_a
    m["mk"] = m.market.str.split("/").str[-1]; f["mk"] = f.market.str.split("/").str[-1]
    after = lambda d: d.pair.str.startswith("duopoly.py")
    rows = []
    for mk in ["MqQ6B6", "43FGLC", "4EFnAM", "swD6LR", "3Jikgy"]:
        g = m[m.mk == mk]; rows.append((f"Copy of us\n{mk}", g[~after(g)].rev.mean(), g[after(g)].rev.mean()))
    for mk in ["35T2ke", "4EFnAM", "MqQ6B6", "swD6LR"]:
        g = f[f.mk == mk]; rows.append((f"Undercutter\n{mk}", g[~after(g)].rev.mean(), g[after(g)].rev.mean()))
    fig, ax = plt.subplots(figsize=(15, 5.4)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(rows)); w = 0.38
    ax.bar(x - w / 2 - 0.01, [r[1] for r in rows], w, color="#B8C2CC", label="before the fix")
    ax.bar(x + w / 2 + 0.01, [r[2] for r in rows], w, color=BLUE, label="after the fix")
    for i, r in enumerate(rows):
        ax.text(i + w / 2, r[2] + 60, (f"{100 * (r[2] / r[1] - 1):+.0f}%").replace("-0%", "0%"), ha="center", fontsize=14, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=13)
    ax.set_ylabel("Our revenue per season ($)"); ax.legend(loc="upper left", fontsize=14)
    ax.set_title("Simulator with rivals that react: same markets and buyers, before vs after the fix")
    fig.tight_layout(); save(fig, "fix_selfplay.png")
    for r in rows: print(r)


def deck15_figures():
    # 1) single-day optimal price, market A, day 90, rival $51
    t, r = 90, 51.0; tau = (t - 1) / 99; P = np.arange(5, 101, 0.5)
    lam = np.array([D._logit_rate(TH, p, r, tau) for p in P]); rev = P * lam
    i = int(np.argmax(rev))
    V, POL = D._dp_values(TH, r, 1, floor=18.0)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
    ax[0].plot(P, lam, color=BLUE, lw=3); ax[0].set_title("Step 1: expected seats sold today, λ(p)")
    ax[0].set_xlabel("Our price p ($)"); ax[0].set_ylabel("Expected seats today")
    ax[0].axvline(r, color=SOFT, ls=":", lw=1.5); ax[0].text(r + 1, lam.max() * 0.92, f"rival ${r:.0f}", color=SOFT, fontsize=13)
    ax[1].plot(P, rev, color=TEAL, lw=3); ax[1].set_title("Step 2: expected revenue today, p × λ(p)")
    ax[1].set_xlabel("Our price p ($)"); ax[1].set_ylabel("Expected revenue today ($)")
    ax[1].plot(P[i], rev[i], "o", color=INK, ms=10); ax[1].annotate(f"best single-day price ${P[i]:.2f}", (P[i], rev[i]), xytext=(P[i] + 6, rev[i] * 1.02), fontsize=14, color=INK)
    ax[1].set_ylim(0, rev.max() * 1.12)
    fig.tight_layout(); save(fig, "single_day.png")
    print("single-day best", P[i], "DP day90 10 seats", POL[t][10], "70 seats", POL[t][70], "day20 70", POL[20][70], "day20 10", POL[20][10])
    # 2) R2: integers vs decimals
    T = pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v7dd.csv.gz"))
    y, mu = T.demand.values, T.pred.values
    r2 = lambda a, m: 1 - ((a - m) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    perf_d = np.mean([r2(rng.poisson(mu), mu) for _ in range(20)])
    S = T.groupby(["key", "selling_season"]).agg(y=("demand", "sum"), m=("pred", "sum")).reset_index()
    perf_s = []
    for _ in range(20):
        T["sim"] = rng.poisson(mu); perf_s.append(r2(T.groupby(["key", "selling_season"]).sim.sum().values, S.m.values))
    ours_d, ours_s, perf_s = r2(y, mu), r2(S.y.values, S.m.values), np.mean(perf_s)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    j = rng.choice(len(T), 3000, replace=False)
    ax[0].scatter(mu[j], y[j] + rng.uniform(-0.12, 0.12, 3000), s=8, alpha=0.35, color=BLUE)
    ax[0].plot([0, 3], [0, 3], color=CORAL, lw=2); ax[0].set_xlim(0, 3); ax[0].set_ylim(-0.4, 5)
    ax[0].set_title("Sales are whole seats, forecasts are not"); ax[0].set_xlabel("Forecast for the day (seats)"); ax[0].set_ylabel("Seats actually sold")
    ax[0].text(1.55, 0.25, f"{100 * (y == 0).mean():.0f}% of days: 0 seats", fontsize=13, color=INK)
    for k, (title, o, pf) in enumerate([("R² per day", ours_d, perf_d), ("R² per season (sum of 100 days)", ours_s, perf_s)]):
        a = ax[k + 1]; a.set_axisbelow(True); a.grid(axis="x", visible=False)
        a.bar([0, 1], [o, pf], color=[TEAL, "#B8C2CC"], width=0.6)
        for x, v in zip([0, 1], [o, pf]): a.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=16, color=INK)
        a.set_xticks([0, 1]); a.set_xticklabels(["our model", "perfect model*"]); a.set_ylim(0, 1.05); a.set_title(title)
    fig.tight_layout(); save(fig, "r2.png")
    print("R2 day", ours_d, perf_d, "season", ours_s, perf_s)
    # 3) with vs without DP, test bed, DeftDalmatian_2 matches
    d = pd.read_csv(os.path.join(ROOT, "work", "tb_nodp.csv"))
    d["gain"] = 100 * (d["duopoly.py"] / d["nodp.py"] - 1); d["k"] = d.key.str.split("/").str[-1]; d = d.sort_values("gain")
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(d)); ax.bar(x, d.gain, color=[TEAL if g > 0.5 else "#B8C2CC" for g in d.gain], width=0.75)
    for xi, g in zip(x, d.gain):
        if g > 0.5: ax.text(xi, g + 1.2, f"+{g:.0f}%", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(d.k, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel("Revenue with DP vs without (%)"); ax.set_ylim(0, d.gain.max() * 1.15)
    nz = int((d.gain <= 0.5).sum())
    ax.text((nz - 1) / 2, 8, f"{nz} matches: within 0.5%\n(with and without DP\nearn the same there)", ha="center", fontsize=14, color=SOFT)
    tot = 100 * (d["duopoly.py"].sum() / d["nodp.py"].sum() - 1)
    ax.set_title(f"Test bed, DeftDalmatian_2's 18 matches, same buyers and rival prices: +{tot:.1f}% with DP")
    fig.tight_layout(); save(fig, "with_without_dp.png")


def deck15b_figures():
    from matplotlib.patches import Patch
    # A) before data: one real season 1 (v7.1, DeftDalmatian_4, match UbkncK), replayed through the algorithm
    d = pd.read_csv(os.path.join(ROOT, "work", "s1_UbkncK.csv")); s = d[d.season == 1]
    f0 = int(s[s.fitted].day.min()); dp0 = int(s[s.dp].day.min())
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    for a in ax:
        a.axvspan(0.5, f0 - 0.5, color="#EEF2F7", zorder=0); a.axvspan(f0 - 0.5, dp0 - 0.5, color="#F6F1E4", zorder=0)
        a.axvspan(dp0 - 0.5, 100.5, color="#E3F2EF", zorder=0)
    r = s.rival.where(s.rival < 200)
    ax[0].plot(s.day, s.logged, color=BLUE, lw=2.6, label="our price"); ax[0].plot(s.day, r, color=SOFT, lw=1.4, ls="--", label="rival's price")
    ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower left", fontsize=13, ncol=2, framealpha=0.9); ax[0].set_ylim(0, 95)
    for x0, x1, txt in [(1, f0, "no demand model yet:\nbooking curve + rules"), (f0, dp0, "model fitted,\nseats not scarce:\nbest single-day price"), (dp0, 100, "seats scarce:\ndynamic programming")]:
        ax[0].text((x0 + x1) / 2, 88, txt, ha="center", va="top", fontsize=13, color=INK)
    ax[1].plot(s.day, s.left, color=TEAL, lw=2.6); ax[1].set_ylabel("Seats left"); ax[1].set_xlabel("Day of season 1")
    ax[1].set_ylim(0, 85); ax[0].set_xlim(0.5, 100.5)
    ax[0].set_title("Competition run v7.1, DeftDalmatian_4, match UbkncK, season 1 (logged prices; phases from replaying the algorithm)", fontsize=15)
    fig.tight_layout(); save(fig, "season1.png"); print("fitted", f0, "dp", dp0)
    # B) with data: share of the oracle per season, both runs
    o = pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7_DeftDalmatian_2.csv")),
                   pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.1_DeftDalmatian_4.csv"))])
    e = o.groupby("season").apply(lambda g: g.actual.sum() / g.o1_floor1.sum())
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True)
    ax.plot(e.index, 100 * e.values, color="#B8C2CC", lw=1.2, label="each season")
    ax.plot(e.index, 100 * e.rolling(5, min_periods=1).mean().values, color=TEAL, lw=3, label="5-season average")
    ax.plot([1], [100 * e.iloc[0]], "o", color=CORAL, ms=10); ax.annotate(f"season 1: {100 * e.iloc[0]:.0f}%", (1, 100 * e.iloc[0]), xytext=(6, 100 * e.iloc[0] - 4), fontsize=14, color=INK)
    late = o[o.season > 1]; lv = 100 * late.actual.sum() / late.o1_floor1.sum()
    ax.axhline(lv, color=INK, lw=1, ls=":"); ax.text(99, lv + 1.2, f"seasons 2-100: {lv:.0f}%", ha="right", fontsize=14, color=INK)
    ax.set_xlabel("Season"); ax.set_ylabel("Our revenue / oracle (%)"); ax.set_ylim(50, 105); ax.set_xlim(0, 101)
    ax.legend(loc="lower right", fontsize=13)
    ax.set_title("DeftDalmatian, both competition runs (25 matches): learning from our own sales", fontsize=16)
    fig.tight_layout(); save(fig, "learning.png"); print("season1", e.iloc[0], "late", lv)
    # C) R2, simplified: one unseen season + bars
    T = pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v7dd.csv.gz")),
                   pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v71dd.csv.gz"))])
    y, mu = T.demand.values, T.pred.values
    r2 = lambda a, m: 1 - ((a - m) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    best_d = np.mean([r2(rng.poisson(mu), mu) for _ in range(20)])
    S = T.groupby(["key", "selling_season"]).agg(y=("demand", "sum"), m=("pred", "sum"))
    bs = []
    for _ in range(20):
        bs.append(r2(T.assign(sim=rng.poisson(mu)).groupby(["key", "selling_season"]).sim.sum().values, S.m.values))
    ours_d, ours_s, best_s = r2(y, mu), r2(S.y.values, S.m.values), np.mean(bs)
    ex = T[(T.key.str.endswith("UbkncK")) & (T.selling_season == 60)]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})
    ax[0].bar(ex.selling_period, ex.demand, color="#B8C2CC", width=0.8, label="seats sold (whole numbers)")
    ax[0].plot(ex.selling_period, ex.pred, color=TEAL, lw=3, label="model forecast (average)")
    ax[0].set_title("One season the model never saw (UbkncK, season 60)"); ax[0].set_xlabel("Day"); ax[0].set_ylabel("Seats")
    ax[0].legend(loc="upper left", fontsize=13); ax[0].set_ylim(0, max(4, ex.demand.max()) + 1.5)
    a = ax[1]; a.set_axisbelow(True); a.grid(axis="x", visible=False); w = 0.36; x = np.array([0, 1])
    a.bar(x - w / 2 - 0.01, [ours_d, ours_s], w, color=TEAL, label="our model")
    a.bar(x + w / 2 + 0.01, [best_d, best_s], w, color="#B8C2CC", label="best possible")
    for xi, v in zip(list(x - w / 2) + list(x + w / 2), [ours_d, ours_s, best_d, best_s]): a.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=15, color=INK)
    a.set_xticks(x); a.set_xticklabels(["per day", "per season\n(sum of 100 days)"]); a.set_ylim(0, 1.08); a.set_title("R² on unseen seasons, 25 matches")
    a.legend(loc="upper left", fontsize=13)
    fig.tight_layout(); save(fig, "r2b.png"); print("R2", ours_d, best_d, ours_s, best_s, "zero", (y == 0).mean(), "bias", mu.sum() / y.sum() - 1)


def deck15c_figures():
    runs = [("Run v7 · DeftDalmatian_2 · 18 matches", "oracle_v7_DeftDalmatian_2.csv", {"MqQ6B6": "copy of us", "43FGLC": "copy of us"}),
            ("Run v7.1 · DeftDalmatian_4 · 7 matches", "oracle_v7.1_DeftDalmatian_4.csv", {"3FJLpg": "copier,\n$25 clamp"})]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [18, 9]})
    for a, (title, f, mark) in zip(ax, runs):
        o = pd.read_csv(os.path.join(ROOT, "analytics", f)); m = o.groupby("key")[["actual", "o1_floor1"]].sum()
        m.index = m.index.str.split("/").str[-1]; m["gap"] = (m.o1_floor1 - m.actual).clip(lower=0) / 1000; m = m.sort_values("gap", ascending=False)
        x = np.arange(len(m)); a.set_axisbelow(True); a.grid(axis="x", visible=False)
        a.bar(x, m.gap, color=[CORAL if k in mark else "#B8C2CC" for k in m.index], width=0.75)
        for i, k in enumerate(m.index):
            if k in mark: a.text(i + (0.9 if len(m) < 10 else 0), m.gap.iloc[i] + 2, f"{k}\n{mark[k]}", ha="center", fontsize=12, color=INK)
        a.set_xticks(x); a.set_xticklabels([""] * len(m)); a.set_title(f"{title}: {100 * m.actual.sum() / m.o1_floor1.sum():.1f}%", fontsize=15)
        a.set_ylim(0, 150); a.set_xlabel("matches, sorted by revenue lost")
    ax[0].set_ylabel("Revenue lost vs oracle,\n100 seasons ($k)")
    fig.tight_layout(); save(fig, "gap_runs.png")
    # failures
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    d = pd.read_csv(os.path.join(ROOT, "data", "v7", "DeftDalmatian_2.csv")); g = d[d.competition_id == "MqQ6B6"]
    s = g.groupby("selling_season").price.apply(lambda p: ((p > 17.5) & (p < 18.5)).mean())
    ax[0].bar(s.index, 100 * s.values, color=CORAL, width=0.8); ax[0].set_axisbelow(True)
    ax[0].set_title(f"Run v7, MqQ6B6 (a copy of us): days at $18, mean {100 * s.mean():.0f}%", fontsize=15)
    ax[0].set_xlabel("Season"); ax[0].set_ylabel("% of days at $18"); ax[0].set_ylim(0, 105)
    d = pd.read_csv(os.path.join(ROOT, "data", "v7.1", "DeftDalmatian_4.csv")); g = d[d.competition_id == "3FJLpg"]
    b = g.groupby(pd.cut(g.price, [0, 18.5, 26], labels=["$18", "$25"]), observed=True).agg(sold=("demand", "mean"), n=("demand", "size"))
    a = ax[1]; a.set_axisbelow(True); a.grid(axis="x", visible=False)
    a.bar([0, 1], b.sold.values, color=[TEAL, CORAL], width=0.55)
    for i, (v, n) in enumerate(zip(b.sold.values, b.n.values)): a.text(i, v + 0.02, f"{v:.2f} seats/day\non {100 * n / len(g):.0f}% of days", ha="center", fontsize=14, color=INK)
    a.set_xticks([0, 1]); a.set_xticklabels(["our price $18", "our price $25"]); a.set_ylim(0, 0.85); a.set_ylabel("Seats sold per day")
    a.set_title("Run v7.1, 3FJLpg (a copier; fitted willingness to pay $17)", fontsize=15)
    fig.tight_layout(); save(fig, "failures.png"); print(b)


def withwithout_both():
    d = pd.concat([pd.read_csv(os.path.join(ROOT, "work", "tb_nodp7.csv")), pd.read_csv(os.path.join(ROOT, "work", "tb_nodp71.csv"))])
    d["gain"] = 100 * (d["duopoly.py"] / d["nodp72.py"] - 1); d["k"] = d.key.str.split("/").str[-1]; d = d.sort_values("gain")
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(d)); ax.bar(x, d.gain, color=[TEAL if g > 0.5 else "#B8C2CC" for g in d.gain], width=0.75)
    for xi, g in zip(x, d.gain):
        if g > 0.5: ax.text(xi, g + 1.2, f"+{g:.0f}%", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(d.k, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel("Revenue with DP vs without (%)"); ax.set_ylim(0, d.gain.max() * 1.15)
    nz = int((d.gain <= 0.5).sum())
    ax.text((nz - 1) / 2, 10, f"{nz} matches: within 0.5%\n(with and without DP\nearn the same there)", ha="center", fontsize=14, color=SOFT)
    tot = 100 * (d["duopoly.py"].sum() / d["nodp72.py"].sum() - 1)
    ax.set_title(f"Test bed, DeftDalmatian's 25 matches of both runs, same buyers and rival prices: +{tot:.1f}% with DP")
    fig.tight_layout(); save(fig, "with_without_dp2.png"); print(tot, (d.gain < -0.5).sum(), d.gain.min(), nz)


OWN_MATCHES = {"3Vmrhx", "43FGLC", "MqQ6B6", "vaBm78"}      # DeftDalmatian vs our own accounts (ProficientCivet, AirborneTody)


def _no_own(df, col="key"):
    return df[~df[col].astype(str).str.split("/").str[-1].isin(OWN_MATCHES)]


def deck16_figures():
    """v7 deck (Dec 2026): run 1 = data/v7, run 2 = data/v7.1; matches against our own accounts left out."""
    from scipy.stats import poisson
    # season 1 (same data, new title)
    d = pd.read_csv(os.path.join(PRES, "s1_UbkncK.csv")); s = d[d.season == 1]
    od = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_days_v7.1_DeftDalmatian_4.csv.gz"))
    od = od[od.key.str.endswith("UbkncK") & (od.season == 1)]
    f0 = int(s[s.fitted].day.min()); dp0 = int(s[s.dp].day.min())
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    for a in ax:
        a.axvspan(0.5, f0 - 0.5, color="#EEF2F7", zorder=0); a.axvspan(f0 - 0.5, dp0 - 0.5, color="#F6F1E4", zorder=0)
        a.axvspan(dp0 - 0.5, 100.5, color="#E3F2EF", zorder=0)
    r = s.rival.where(s.rival < 200)
    ax[0].plot(s.day, s.logged, color=BLUE, lw=2.6, label="our price")
    ax[0].plot(s.day, r, color=SOFT, lw=1.4, ls="--", label="rival's price")
    ax[0].plot(od.day, od.o1_price, color=GOLD, lw=2.4, ls=(0, (1, 1.2)), label="oracle's price (same seats left)")
    ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower left", fontsize=13, ncol=3, framealpha=0.9); ax[0].set_ylim(0, 95)
    for x0, x1, txt in [(1, f0, "choice model not fitted yet:\nstarting values + booking curve + rules"), (f0, dp0, "model fitted,\nseats not scarce:\nbest single-day price"), (dp0, 100, "seats scarce:\ndynamic programming")]:
        ax[0].text((x0 + x1) / 2, 88, txt, ha="center", va="top", fontsize=13, color=INK)
    ax[1].plot(s.day, s.left, color=TEAL, lw=2.6); ax[1].set_ylabel("Seats left"); ax[1].set_xlabel("Day of season 1")
    ax[1].text(99, 40, f"{80 - int(s.sold.sum())} seats unsold\n(oracle: about 2)", ha="right", fontsize=13, color=INK)
    ax[1].set_ylim(0, 85); ax[0].set_xlim(0.5, 100.5)
    ax[0].set_title("Run 2, match UbkncK, season 1 (logged prices; phases from replaying the algorithm)", fontsize=15)
    fig.tight_layout(); save(fig, "season1_v7.png")
    # learning curve without own accounts
    o = _no_own(pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7_DeftDalmatian_2.csv")),
                           pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.1_DeftDalmatian_4.csv"))]))
    nm = o.key.nunique()
    e = o.groupby("season").apply(lambda g: g.actual.sum() / g.o1_floor1.sum())
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True)
    ax.plot(e.index, 100 * e.values, color="#B8C2CC", lw=1.2, label="each season")
    ax.plot(e.index, 100 * e.rolling(5, min_periods=1).mean().values, color=TEAL, lw=3, label="5-season average")
    ax.plot([1], [100 * e.iloc[0]], "o", color=CORAL, ms=10)
    ax.annotate(f"season 1: {100 * e.iloc[0]:.0f}%", (1, 100 * e.iloc[0]), xytext=(6, 100 * e.iloc[0] - 4), fontsize=14, color=INK)
    late = o[o.season > 1]; lv = 100 * late.actual.sum() / late.o1_floor1.sum()
    ax.axhline(lv, color=INK, lw=1, ls=":"); ax.text(99, lv + 1.2, f"seasons 2-100: {lv:.0f}%", ha="right", fontsize=14, color=INK)
    ax.set_xlabel("Season"); ax.set_ylabel("Our revenue ÷ oracle revenue (%)"); ax.set_ylim(50, 108); ax.set_xlim(0, 101)
    ax.legend(loc="lower right", fontsize=13)
    ax.set_title(f"Share of the best possible revenue we earned in each season (DeftDalmatian, both runs, {nm} matches)", fontsize=16)
    fig.tight_layout(); save(fig, "learning_v7.png"); print("season1", e.iloc[0], "late", lv, "matches", nm)
    # R2: one season with its 90% range, calibration, R2 bars
    T = _no_own(pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v7dd.csv.gz")),
                           pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v71dd.csv.gz"))]))
    y, mu = T.demand.values, T.pred.values
    r2 = lambda a, m: 1 - ((a - m) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    best_d = np.mean([r2(rng.poisson(mu), mu) for _ in range(20)])
    S = T.groupby(["key", "selling_season"]).agg(y=("demand", "sum"), m=("pred", "sum"))
    bs = [r2(T.assign(sim=rng.poisson(mu)).groupby(["key", "selling_season"]).sim.sum().values, S.m.values) for _ in range(20)]
    ours_d, ours_s, best_s = r2(y, mu), r2(S.y.values, S.m.values), np.mean(bs)
    lo, hi = poisson.ppf(0.05, mu), poisson.ppf(0.95, mu); cover = ((y >= lo) & (y <= hi)).mean()
    ex = T[(T.key.str.endswith("UbkncK")) & (T.selling_season == 60)]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1.35, 0.9, 0.9]})
    a = ax[0]
    a.fill_between(ex.selling_period, poisson.ppf(0.05, ex.pred), poisson.ppf(0.95, ex.pred), step="mid", color="#D8EFEA", label="90% range of the model")
    a.bar(ex.selling_period, ex.demand, color="#8C96A3", width=0.7, label="seats sold")
    a.plot(ex.selling_period, ex.pred, color=TEAL, lw=3, label="forecast (average)")
    a.set_title("One unseen season (UbkncK, season 60)"); a.set_xlabel("Day"); a.set_ylabel("Seats")
    a.legend(loc="upper left", fontsize=12, ncol=1); a.set_ylim(0, max(4, ex.demand.max()) + 2.2)
    b = ax[1]; bins = np.r_[0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 10]
    c = pd.DataFrame({"mu": mu, "y": y}).groupby(pd.cut(mu, bins), observed=True).agg(f=("mu", "mean"), s=("y", "mean"), n=("y", "size"))
    c = c[c.n > 200]
    b.plot([0, 3], [0, 3], color="#B8C2CC", lw=2, ls="--"); b.plot(c.f, c.s, "o-", color=TEAL, lw=2.5, ms=8)
    b.set_xlim(0, 3); b.set_ylim(0, 3); b.set_xlabel("Forecast (seats/day)"); b.set_ylabel("Actually sold, average")
    b.set_title("Right on average"); b.text(1.55, 0.35, "dashed: forecast = sold", fontsize=12, color=SOFT)
    a = ax[2]; a.set_axisbelow(True); a.grid(axis="x", visible=False); w = 0.36; x = np.array([0, 1])
    a.bar(x - w / 2 - 0.01, [ours_d, ours_s], w, color=TEAL, label="our model")
    a.bar(x + w / 2 + 0.01, [best_d, best_s], w, color="#B8C2CC", label="best possible")
    for xi, v in zip(list(x - w / 2) + list(x + w / 2), [ours_d, ours_s, best_d, best_s]): a.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=14, color=INK)
    a.set_xticks(x); a.set_xticklabels(["per day", "per season"]); a.set_ylim(0, 1.12); a.set_title(f"R², unseen seasons")
    a.legend(loc="upper left", fontsize=12)
    fig.tight_layout(); save(fig, "r2_v7.png")
    print("R2", ours_d, best_d, ours_s, best_s, "zero", (y == 0).mean(), "bias", mu.sum() / y.sum() - 1, "cover90", cover, "matches", T.key.nunique())
    print(c)
    # gap per match
    runs = [("Run 1", "oracle_v7_DeftDalmatian_2.csv"), ("Run 2", "oracle_v7.1_DeftDalmatian_4.csv")]
    mark = {"3FJLpg": "copier", "3anhei": "rival below\nour $18 floor"}
    sizes = []
    for title, f in runs:
        o = _no_own(pd.read_csv(os.path.join(ROOT, "analytics", f))); sizes.append(o.key.nunique())
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": sizes})
    for a, (title, f) in zip(ax, runs):
        o = _no_own(pd.read_csv(os.path.join(ROOT, "analytics", f))); m = o.groupby("key")[["actual", "o1_floor1"]].sum()
        m.index = m.index.str.split("/").str[-1]; m["gap"] = (m.o1_floor1 - m.actual).clip(lower=0) / 1000; m = m.sort_values("gap", ascending=False)
        x = np.arange(len(m)); a.set_axisbelow(True); a.grid(axis="x", visible=False)
        a.bar(x, m.gap, color=[CORAL if k in mark else "#B8C2CC" for k in m.index], width=0.75)
        for i, k in enumerate(m.index):
            if k in mark: a.text(i + (0.9 if len(m) < 10 else 0.6), m.gap.iloc[i] - 6, f"{k}\n{mark[k]}", ha="left" if len(m) >= 10 else "center", fontsize=12, color=INK)
        a.set_xticks(x); a.set_xticklabels([""] * len(m))
        a.set_title(f"{title} · {len(m)} matches: {100 * m.actual.sum() / m.o1_floor1.sum():.1f}% of the oracle", fontsize=15)
        a.set_ylim(0, 90); a.set_xlabel("matches, sorted by revenue lost")
    ax[0].set_ylabel("Revenue lost vs oracle,\n100 seasons ($k)")
    fig.tight_layout(); save(fig, "gap_runs_v7.png")
    # failures: copier (run 2) and rival below our floor (run 1)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    d = pd.read_csv(os.path.join(ROOT, "data", "v7.1", "DeftDalmatian_4.csv")); g = d[d.competition_id == "3FJLpg"]
    b = g.groupby(pd.cut(g.price, [0, 18.5, 26], labels=["$18", "$25"]), observed=True).agg(sold=("demand", "mean"), n=("demand", "size"))
    a = ax[0]; a.set_axisbelow(True); a.grid(axis="x", visible=False)
    a.bar([0, 1], b.sold.values, color=[TEAL, CORAL], width=0.55)
    for i, (v, n) in enumerate(zip(b.sold.values, b.n.values)): a.text(i, v + 0.02, f"{v:.2f} seats/day\non {100 * n / len(g):.0f}% of days", ha="center", fontsize=14, color=INK)
    a.set_xticks([0, 1]); a.set_xticklabels(["our price $18", "our price $25"]); a.set_ylim(0, 0.85); a.set_ylabel("Seats sold per day")
    a.set_title("Run 2, 3FJLpg: a copier, buyers pay about $17", fontsize=15)
    d = pd.read_csv(os.path.join(ROOT, "data", "v7", "DeftDalmatian_2.csv")); g = d[d.competition_id == "3anhei"]
    q = g.groupby("selling_season").agg(us=("price", lambda p: p[p < 120].median()), rv=("price_competitor", lambda p: p[p < 200].median()))
    a = ax[1]; a.plot(q.index, q.rv, color=SOFT, lw=1.6, ls="--", label="rival (median per season)"); a.plot(q.index, q.us, color=BLUE, lw=2.6, label="us")
    a.axhline(18, color=CORAL, lw=1, ls=":"); a.text(100, 18.6, "our floor $18", ha="right", fontsize=13, color=CORAL)
    a.set_ylim(0, 35); a.set_xlabel("Season"); a.set_ylabel("Price ($)"); a.legend(loc="upper right", fontsize=13)
    a.set_title("Run 1, 3anhei: the rival prices $10–$15, below our floor", fontsize=15)
    fig.tight_layout(); save(fig, "failures_v7.png"); print(b, q.us.eq(18).mean())
    # offline DP: with vs without, same model
    o = pd.read_csv(os.path.join(PRES, "dp_offline.csv"))
    m = o.groupby("match")[["dp", "sd"]].sum(); m["gain"] = 100 * (m.dp / m.sd - 1); m = m.sort_values("gain")
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(m)); ax.bar(x, m.gain, color=[TEAL if g > 0.5 else "#B8C2CC" for g in m.gain], width=0.75)
    for xi, g in zip(x, m.gain):
        if g > 0.5: ax.text(xi, g + 0.6, f"+{g:.0f}%", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(m.index, rotation=45, ha="right", fontsize=11)
    nz = int((m.gain <= 0.5).sum())
    ax.text((nz - 1) / 2, 8, f"{nz} matches: the single-day price never runs\nout of seats, so the DP picks the same price", ha="center", fontsize=14, color=SOFT)
    tot = 100 * (o.dp.sum() / o.sd.sum() - 1)
    ax.set_ylabel("Revenue with DP vs without (%)"); ax.set_ylim(0, m.gain.max() * 1.18)
    ax.set_title(f"Offline, each match's fitted demand model, same rival forecast: +{tot:.1f}% with DP", fontsize=16)
    fig.tight_layout(); save(fig, "dp_offline.png")
    print("dp offline", tot, "better", (o.dp > o.sd + 0.5).mean(), "worse", (o.dp < o.sd - 0.5).mean(), "nz", nz)


def withwithout_v7():
    d = pd.concat([pd.read_csv(os.path.join(PRES, "tb_nodp73_v7.csv")), pd.read_csv(os.path.join(PRES, "tb_nodp73_v71.csv"))])
    d["gain"] = 100 * (d["duopoly.py"] / d["nodp73.py"] - 1); d["k"] = d.key.str.split("/").str[-1]; d = d.sort_values("gain")
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(d)); ax.bar(x, d.gain, color=[TEAL if g > 0.5 else "#B8C2CC" for g in d.gain], width=0.75)
    for xi, g in zip(x, d.gain):
        if g > 0.5: ax.text(xi, g + 1.2, f"+{g:.0f}%", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(d.k, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel("Revenue with DP vs without (%)"); ax.set_ylim(0, d.gain.max() * 1.15)
    nz = int((d.gain <= 0.5).sum())
    ax.text((nz - 1) / 2, 12, f"{nz} matches: within 0.5%", ha="center", fontsize=14, color=SOFT)
    tot = 100 * (d["duopoly.py"].sum() / d["nodp73.py"].sum() - 1)
    ax.set_title(f"Test bed, {len(d)} matches of both runs, same buyers and logged rival prices: +{tot:.1f}% with DP", fontsize=16)
    fig.tight_layout(); save(fig, "with_without_v7.png"); print("ww", tot, (d.gain < -0.5).sum(), nz, d["duopoly.py"].sum(), d.actual.sum())


if __name__ == "__main__" and "deck16" in sys.argv:
    withwithout_v7()
    deck16_figures()


def deck17_figures():
    """Dec 2026 restructure: phases overview, days 1-49 rules, plain demand, swapped single-day, DP with/without."""
    import oracle as O
    # 1) season 1 overview (no oracle line)
    d = pd.read_csv(os.path.join(PRES, "s1_UbkncK.csv")); s = d[d.season == 1]
    f0 = int(s[s.fitted].day.min()); dp0 = int(s[s.dp].day.min())
    fig, ax = plt.subplots(figsize=(15, 5.2))
    for x0, x1, c in [(0.5, f0 - 0.5, "#EEF2F7"), (f0 - 0.5, dp0 - 0.5, "#F6F1E4"), (dp0 - 0.5, 100.5, "#E3F2EF")]:
        ax.axvspan(x0, x1, color=c, zorder=0)
    ax.plot(s.day, s.logged, color=BLUE, lw=2.6, label="our price"); ax.plot(s.day, s.rival.where(s.rival < 200), color=SOFT, lw=1.4, ls="--", label="rival's price")
    for x0, x1, txt in [(1, f0, "① days 1–49\nno fitted demand model:\nbooking curve + rules"), (f0, dp0, "② fitted demand model,\nseats plentiful:\nbest price for today"), (dp0, 100, "③ seats scarce:\ndynamic programming")]:
        ax.text((x0 + x1) / 2, 92, txt, ha="center", va="top", fontsize=14, color=INK)
    ax.set_ylim(0, 96); ax.set_xlim(0.5, 100.5); ax.set_xlabel("Day of season 1"); ax.set_ylabel("Price ($)"); ax.legend(loc="lower left", fontsize=13)
    ax.set_title("Run 2, match UbkncK, season 1: our logged prices", fontsize=15)
    fig.tight_layout(); save(fig, "phases.png")
    # 2) days 1-49: price vs rival, seats sold vs booking curve
    z = s[s.day < f0]; sold = 80 - z.left.values  # seats sold before that day
    tau = (z.day.values - 1) / 99.0; plan = 80 * (0.85 * tau + 0.15 * tau ** 2)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.9))
    a = ax[0]; a.plot(z.day, z.logged, color=BLUE, lw=2.6, label="our price"); a.plot(z.day, z.rival.where(z.rival < 200), color=SOFT, lw=1.4, ls="--", label="rival's price")
    a.annotate("rival’s 5-day average ≥ $58: at most\n$46, −$1.50 per seat behind plan", (9, 40), xytext=(2, 90), fontsize=13, color=INK, arrowprops=dict(arrowstyle="->", color=INK))
    a.annotate("otherwise: stay in a band\naround yesterday’s rival price", (23, 65), xytext=(30, 90), fontsize=13, color=INK, arrowprops=dict(arrowstyle="->", color=INK))
    a.set_ylim(0, 108); a.set_xlim(1, f0 - 1); a.set_xlabel("Day"); a.set_ylabel("Price ($)"); a.legend(loc="lower right", fontsize=12); a.set_title("Prices, days 1–49")
    b = ax[1]; b.plot(z.day, plan, color=GOLD, lw=2.6, ls="--", label="booking curve (plan)"); b.plot(z.day, sold, color=TEAL, lw=2.8, label="seats actually sold")
    b.fill_between(z.day, sold, plan, color=CORAL, alpha=0.12)
    b.text(36, (plan[34] + sold[34]) / 2, "behind plan\n→ lower price", fontsize=13, color=INK, ha="center")
    b.set_xlim(1, f0 - 1); b.set_ylim(0, 45); b.set_xlabel("Day"); b.set_ylabel("Seats sold so far"); b.legend(loc="upper left", fontsize=12); b.set_title("Seats sold vs the plan")
    fig.tight_layout(); save(fig, "days1_49.png"); print("plan day49", plan[-1], "sold", sold[-1])
    # 3) demand in plain words: market A, rival at $51, day 90
    t = 90; tau = (t - 1) / 99; n, m, b_, k = np.exp(TH[0]), np.exp(TH[1]), np.exp(TH[2]), TH[3]
    P = np.arange(10, 100.5, 0.5); wu = np.exp(b_ * (m - P)); wr = np.exp(b_ * (m - 51.0)); tot = 1 + wu + wr
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1, 1.25]})
    days = np.arange(1, 101); arr = n * np.exp(k * (days - 1) / 99)
    ax[0].plot(days, arr, color=TEAL, lw=3); ax[0].set_ylim(0, arr.max() * 1.3); ax[0].set_xlim(1, 100)
    ax[0].text(3, arr[0] + 0.12, f"{arr[0]:.1f} a day", fontsize=14, color=INK); ax[0].text(98, arr[-1] + 0.12, f"{arr[-1]:.1f} a day", fontsize=14, color=INK, ha="right")
    ax[0].set_title("① How many buyers come each day"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Buyers per day (all choices)")
    ax[1].stackplot(P, wu / tot, wr / tot, 1 / tot, colors=[BLUE, "#F2B38F", "#E5E7EB"], labels=["buy from us", "buy from the rival", "buy nothing"])
    ax[1].axvline(51, color=INK, ls=":", lw=1.5); ax[1].text(52, 0.04, "rival’s price $51", fontsize=13, color=INK)
    ax[1].set_xlim(10, 100); ax[1].set_ylim(0, 1); ax[1].set_xlabel("Our price ($)"); ax[1].set_ylabel("Share of today’s buyers")
    ax[1].set_title("② What they choose, by our price"); ax[1].legend(loc="upper right", fontsize=12, framealpha=0.95)
    fig.tight_layout(); save(fig, "demand_plain.png"); print("arrivals", arr[0], arr[-1], "m", m, "b", b_)
    # 4) single-day price with price on the y axis
    P2 = np.arange(5, 101, 0.5); lam = np.array([D._logit_rate(TH, p, 51.0, tau) for p in P2]); rev = P2 * lam; i = int(np.argmax(rev))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
    ax[0].plot(lam, P2, color=BLUE, lw=3); ax[0].set_title("Step 1: demand curve, seats we expect to sell today")
    ax[0].set_ylabel("Our price ($)"); ax[0].set_xlabel("Expected seats sold today"); ax[0].axhline(51, color=SOFT, ls=":", lw=1.5)
    ax[0].text(lam.max() * 0.62, 53, "rival $51", color=SOFT, fontsize=13); ax[0].set_ylim(0, 100)
    ax[1].plot(P2, rev, color=TEAL, lw=3); ax[1].set_title("Step 2: expected revenue today = price × seats")
    ax[1].set_xlabel("Our price ($)"); ax[1].set_ylabel("Expected revenue today ($)")
    ax[1].plot(P2[i], rev[i], "o", color=INK, ms=10); ax[1].annotate(f"best price for today: ${P2[i]:.2f}", (P2[i], rev[i]), xytext=(P2[i] + 6, rev[i] * 1.02), fontsize=14, color=INK)
    ax[1].set_ylim(0, rev.max() * 1.12)
    fig.tight_layout(); save(fig, "single_day_v2.png"); print("sd", P2[i], rev[i], lam[i])
    # 5) DP with vs without: example season + why
    import testbed as tb
    tb.set_data("v7"); Dd = tb.load(); fits = json.load(open(tb.FITS)); key = "v7/DeftDalmatian_2.csv/swD6LR"
    th = np.array(fits[key]["theta"]); g = np.arange(18.0, 100.01, 1.0)
    R = Dd[Dd.key == key].rival_eff.values.reshape(-1, 100)
    typ = pd.Series(np.nanmedian(np.where(R < 200, R, np.nan), axis=0)).ffill().bfill().values
    _, Pdp = O.dp_solve(th, typ, g, False)
    path = {}
    for name in ["with", "without"]:
        sl, pr, left = 80.0, [], []
        for t in range(1, 101):
            si = int(round(sl))
            if si <= 0: pr.append(np.nan); left.append(0); continue
            p = Pdp[t][si] if name == "with" else g[int(np.argmax(g * tb.rate(th, g, typ[t - 1], (t - 1) / 99)))]
            lam = float(tb.rate(th, p, typ[t - 1], (t - 1) / 99)); sl = max(0.0, sl - lam); pr.append(p); left.append(sl)
        path[name] = (np.array(pr), np.array(left))
    x = pd.read_csv(os.path.join(PRES, "scarcity.csv")); o = pd.read_csv(os.path.join(PRES, "dp_offline.csv")).groupby("match")[["dp", "sd"]].sum()
    o["gain"] = 100 * (o.dp / o.sd - 1); x = x.merge(o.gain.reset_index(), on="match")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    days = np.arange(1, 101)
    ax[0].plot(days, path["without"][0], color=CORAL, lw=2.6, label="without DP"); ax[0].plot(days, path["with"][0], color=TEAL, lw=2.6, label="with DP")
    ax[0].set_title("Example (swD6LR): our price"); ax[0].set_xlabel("Day"); ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower right", fontsize=12); ax[0].set_ylim(0, 100)
    ax[1].plot(days, path["without"][1], color=CORAL, lw=2.6); ax[1].plot(days, path["with"][1], color=TEAL, lw=2.6)
    so = int(np.argmax(path["without"][1] < 0.5)) + 1
    ax[1].text(so + 2, 6, f"sold out on day {so}", fontsize=13, color=CORAL); ax[1].set_title("Seats left (expected)"); ax[1].set_xlabel("Day"); ax[1].set_ylabel("Seats left"); ax[1].set_ylim(0, 85)
    c = [TEAL if gg > 0.5 else "#B8C2CC" for gg in x.gain]
    ax[2].scatter(x.ratio, x.gain, s=90, color=c, zorder=3); ax[2].set_xscale("log")
    ax[2].axvline(1, color=INK, ls=":", lw=1.4); ax[2].text(1.05, x.gain.max() * 0.45, "more buyers\nthan seats →", fontsize=13, color=INK)
    ax[2].text(0.06, x.gain.max() * 0.5, "← seats never\n   run short:\n   same price", fontsize=13, color=SOFT)
    ax[2].set_xlabel("Seats the best single-day price would sell ÷ 80"); ax[2].set_ylabel("Revenue with DP vs without (%)")
    ax[2].set_xticks([0.1, 0.3, 1, 3]); ax[2].set_xticklabels(["0.1", "0.3", "1", "3"]); ax[2].set_title("21 matches: when does DP help?")
    fig.tight_layout(); save(fig, "dp_why.png")
    ex = o.loc["swD6LR"]; print("swD6LR", ex.gain, "soldout", so, "with left", path["with"][1][-1], np.nanmedian(path["with"][0]), np.nanmedian(path["without"][0]))
    # 6) test bed: same x axis
    t2 = pd.concat([pd.read_csv(os.path.join(PRES, f"tb_nodp73_{v}.csv")) for v in ["v7", "v71"]])
    t2["match"] = t2.key.str.split("/").str[-1]; t2["gain"] = 100 * (t2["duopoly.py"] / t2["nodp73.py"] - 1)
    y = pd.read_csv(os.path.join(PRES, "scarcity.csv")).merge(t2[["match", "gain"]], on="match")
    fig, ax = plt.subplots(figsize=(15, 5.0))
    ax.scatter(y.ratio, y.gain, s=110, color=[TEAL if gg > 0.5 else "#B8C2CC" for gg in y.gain], zorder=3); ax.set_xscale("log")
    for _, r_ in y[y.gain > 0.5].iterrows(): ax.annotate(f"{r_.match} +{r_.gain:.0f}%", (r_.ratio, r_.gain), xytext=(8, 4), textcoords="offset points", fontsize=12, color=INK)
    ax.axvline(1, color=INK, ls=":", lw=1.4); ax.set_xticks([0.1, 0.3, 1, 3]); ax.set_xticklabels(["0.1", "0.3", "1", "3"])
    ax.set_xlabel("Seats the best single-day price would sell ÷ 80 (above 1: more buyers than seats)"); ax.set_ylabel("Revenue with DP vs without (%)")
    tot = 100 * (t2["duopoly.py"].sum() / t2["nodp73.py"].sum() - 1)
    ax.set_title(f"Test bed, 21 matches: v7 with DP vs v7 with the DP switched off: +{tot:.1f}%", fontsize=16)
    fig.tight_layout(); save(fig, "tb_why.png")


if __name__ == "__main__" and "deck17" in sys.argv:
    deck17_figures()


def deck18_figures():
    """Dec 4 2026 version: calm palette (validated: #00908A, #C8703E, #3F6FB5), direct labels, no forward references."""
    import oracle as O
    from scipy.stats import poisson
    US, ALT, BL, GREY, LIGHT = "#00908A", "#C8703E", "#3F6FB5", "#A7B0BA", "#EEF3F3"
    plt.rcParams.update({"grid.color": "#ECEEF0", "axes.edgecolor": "#C9CED4", "axes.titlesize": 17})
    def eq(tex, name, size=30, w=12, h=1.2):
        fig = plt.figure(figsize=(w, h)); plt.rcParams["text.parse_math"] = True
        fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=size, color=INK)
        fig.savefig(os.path.join(OUT, name), transparent=True); plt.close(fig); plt.rcParams["text.parse_math"] = False; print(name)
    # 1) days 1-49 rules + booking curve over the whole season
    d = pd.read_csv(os.path.join(PRES, "s1_UbkncK.csv")); s = d[d.season == 1]; f0 = int(s[s.fitted].day.min())
    z = s[s.day < f0]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.0))
    a = ax[0]; a.plot(z.day, z.rival.where(z.rival < 200), color=GREY, lw=1.6, ls="--"); a.plot(z.day, z.logged, color=US, lw=2.8)
    a.text(49.5, 72, "rival", color=SOFT, fontsize=14, va="center"); a.text(49.5, z.logged.iloc[-1], "us", color=US, fontsize=14, va="center", fontweight="bold")
    a.annotate("Rule 1", (9, 39), xytext=(6, 92), fontsize=13, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    a.annotate("Rule 2", (23, 66), xytext=(27, 92), fontsize=13, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    a.set_ylim(0, 110); a.set_xlim(1, 49); a.set_xlabel("Day"); a.set_ylabel("Price ($)"); a.set_title("Prices, days 1–49", loc="left")
    days = s.day.values; tau = (days - 1) / 99.0; plan = 80 * (0.85 * tau + 0.15 * tau ** 2); sold = 80 - s.left.values
    b = ax[1]; b.axvspan(1, f0 - 0.5, color=LIGHT, zorder=0); b.text(25, 74, "days 1–49", ha="center", fontsize=13, color=SOFT)
    b.plot(days, plan, color=BL, lw=2.6, ls="--"); b.plot(days, sold, color=US, lw=2.8)
    b.text(70, plan[69] + 3, "plan (target curve)", color=BL, fontsize=14, ha="right"); b.text(99, sold[-1] - 16, "seats sold", color=US, fontsize=14, ha="right", fontweight="bold")
    b.annotate(f"day 49: {int(sold[f0 - 2])} sold,\nplan {plan[f0 - 2]:.0f}", (f0 - 1, sold[f0 - 2]), xytext=(55, 8), fontsize=13, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    b.set_xlim(1, 100); b.set_ylim(0, 82); b.set_xlabel("Day"); b.set_ylabel("Seats sold so far"); b.set_title("Seats sold vs the plan, whole season 1", loc="left")
    fig.tight_layout(); save(fig, "v8_before50.png"); print("day49", sold[f0 - 2], plan[f0 - 2])
    # 2) demand model: arrivals and choice shares (market A, rival $51)
    n, m, b_, k = np.exp(TH[0]), np.exp(TH[1]), np.exp(TH[2]), TH[3]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1, 1.25]})
    dd = np.arange(1, 101); arr = n * np.exp(k * (dd - 1) / 99)
    ax[0].plot(dd, arr, color=US, lw=3); ax[0].set_ylim(0, 2.6); ax[0].set_xlim(1, 100)
    ax[0].plot([1, 100], [arr[0], arr[-1]], "o", color=US, ms=8)
    ax[0].text(4, arr[0] - 0.22, f"day 1: {arr[0]:.1f}", fontsize=14, color=INK); ax[0].text(97, arr[-1] + 0.12, f"day 100: {arr[-1]:.1f}", fontsize=14, color=INK, ha="right")
    ax[0].set_title("Buyers per day (expected)", loc="left"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Buyers per day")
    P = np.arange(10, 100.5, 0.5); wu = np.exp(b_ * (m - P)); wr = np.exp(b_ * (m - 51.0)); tot = 1 + wu + wr
    a = ax[1]; a.plot(P, 100 * wu / tot, color=US, lw=3); a.plot(P, 100 * wr / tot, color=ALT, lw=3);     a.text(22, 92, "buy from us", color=US, fontsize=14, fontweight="bold"); a.text(70, 92, "buy from the rival", color=ALT, fontsize=14, fontweight="bold")
    a.axvline(51, color=SOFT, ls=":", lw=1.2); a.text(52, 50, "rival’s price $51", fontsize=13, color=SOFT)
    a.set_xlim(10, 100); a.set_ylim(0, 102); a.set_xlabel("Our price ($)"); a.set_ylabel("Share of buyers (%)"); a.set_title("What a buyer chooses, by our price", loc="left")
    fig.tight_layout(); save(fig, "v8_demand.png"); print("nothing max share", (1 / tot).max())
    # 3) R2: equation, one season with range, average per day, bars
    eq(r"$R^2 \;=\; 1 \;-\; \frac{\sum\,(\mathrm{sold} - \mathrm{forecast})^2}{\sum\,(\mathrm{sold} - \mathrm{average\ sold})^2}$", "v8_r2eq.png", size=30, w=11, h=1.5)
    T = _no_own(pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v7dd.csv.gz")),
                           pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v71dd.csv.gz"))]))
    y, mu = T.demand.values, T.pred.values
    r2 = lambda a_, m_: 1 - ((a_ - m_) ** 2).sum() / ((a_ - a_.mean()) ** 2).sum()
    def r2w(a_, m_, key):
        dm = a_ - pd.Series(a_).groupby(key.values).transform("mean").values; return 1 - ((a_ - m_) ** 2).sum() / (dm ** 2).sum()
    rng = np.random.default_rng(0)
    S = T.groupby(["key", "selling_season"]).agg(y=("demand", "sum"), m=("pred", "sum")).reset_index()
    vals = {"day": (r2(y, mu), np.mean([r2(rng.poisson(mu), mu) for _ in range(20)]))}
    sims = []
    for _ in range(20):
        Ss = T.assign(sim=rng.poisson(mu)).groupby(["key", "selling_season"]).agg(y=("sim", "sum"), m=("pred", "sum")).reset_index(); sims.append((r2(Ss.y.values, Ss.m.values), r2w(Ss.y.values, Ss.m.values, Ss.key)))
    vals["season"] = (r2(S.y.values, S.m.values), np.mean([s_[0] for s_ in sims]))
    vals["within"] = (r2w(S.y.values, S.m.values, S.key), np.mean([s_[1] for s_ in sims]))
    ex = T[(T.key.str.endswith("UbkncK")) & (T.selling_season == 60)]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1.25, 1, 1.05]})
    a = ax[0]
    a.fill_between(ex.selling_period, poisson.ppf(0.05, ex.pred), poisson.ppf(0.95, ex.pred), step="mid", color="#DCEFEE")
    a.bar(ex.selling_period, ex.demand, color="#7D8794", width=0.7); a.plot(ex.selling_period, ex.pred, color=US, lw=3)
    a.text(2, 5.45, "▮ seats sold", fontsize=13, color="#59636F"); a.text(28, 5.45, "— forecast", fontsize=13, color=US, fontweight="bold"); a.text(55, 5.45, "▒ 90% range", fontsize=13, color="#6FB7B1")
    a.set_title("One unseen season (UbkncK, season 60)", loc="left"); a.set_xlabel("Day"); a.set_ylabel("Seats"); a.set_ylim(0, 6)
    pdays = T.groupby("selling_period").agg(s=("demand", "mean"), f=("pred", "mean"))
    a = ax[1]; a.plot(pdays.index, pdays.s, color="#7D8794", lw=1.8); a.plot(pdays.index, pdays.f, color=US, lw=3)
    a.text(98, pdays.f.iloc[-1] + 0.05, "forecast", color=US, fontsize=14, ha="right", fontweight="bold"); a.text(60, pdays.s.iloc[59] - 0.13, "sold", color="#59636F", fontsize=14)
    a.set_ylim(0, 0.9); a.set_xlim(1, 100); a.set_title("Average per day, all unseen seasons", loc="left"); a.set_xlabel("Day of the season"); a.set_ylabel("Seats per day")
    a = ax[2]; a.grid(axis="x", visible=False); x = np.arange(3); w = 0.36
    ours = [vals[k_][0] for k_ in ["day", "season", "within"]]; best = [vals[k_][1] for k_ in ["day", "season", "within"]]
    a.bar(x - w / 2 - 0.01, ours, w, color=US); a.bar(x + w / 2 + 0.01, best, w, color="#C9CED4")
    for xi, v in zip(list(x - w / 2) + list(x + w / 2), ours + best): a.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=13, color=INK)
    a.set_xticks(x); a.set_xticklabels(["per day", "per season", "per season,\nwithin a match"]); a.set_ylim(0, 1.15)
    a.text(1.55, 1.07, "■ our model", color=US, fontsize=13); a.text(1.55, 0.99, "■ best possible forecast", color="#8A939D", fontsize=13)
    a.set_title("R², unseen seasons", loc="left")
    fig.tight_layout(); save(fig, "v8_r2.png")
    T2 = T.sort_values(["key", "selling_season", "selling_period"]).copy(); T2["r"] = T2.demand - T2.pred; T2["r1"] = T2.groupby(["key", "selling_season"]).r.shift(1)
    ok = T2.r1.notna(); print("R2", vals, "lag1", np.corrcoef(T2.r[ok], T2.r1[ok])[0, 1], "disp", (T2.r ** 2).sum() / T2.pred.sum(), "bias", mu.sum() / y.sum() - 1, "day100", pdays.iloc[-1].tolist())
    # 4) single-day price (market A, day 90, rival $51), price on y
    tau90 = 89 / 99; P2 = np.arange(5, 101, 0.5); lam = np.array([D._logit_rate(TH, p, 51.0, tau90) for p in P2]); rev = P2 * lam; i = int(np.argmax(rev))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.0))
    arr90 = np.exp(TH[0] + TH[3] * tau90)
    ax[0].plot(P2, lam, color=US, lw=3); ax[0].axhline(arr90, color=SOFT, ls=":", lw=1.2)
    ax[0].text(98, arr90 + 0.05, f"all {arr90:.1f} buyers of the day choose us", color=SOFT, fontsize=13, ha="right")
    ax[0].axvline(51, color=SOFT, ls=":", lw=1.2); ax[0].text(52, 1.25, "rival’s price $51", color=SOFT, fontsize=13)
    ax[0].plot(P2[i], lam[i], "o", color=INK, ms=8); ax[0].annotate(f"${P2[i]:.2f} → {lam[i]:.1f} seats", (P2[i], lam[i]), xytext=(60, 1.55), fontsize=14, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    ax[0].set_ylim(0, 2.2); ax[0].set_xlim(5, 100)
    ax[0].set_title("Step 1: seats we expect to sell at each price", loc="left"); ax[0].set_xlabel("Our price ($)"); ax[0].set_ylabel("Expected seats sold today")
    ax[1].plot(P2, rev, color=US, lw=3); ax[1].plot(P2[i], rev[i], "o", color=INK, ms=9)
    ax[1].annotate(f"best price for today: ${P2[i]:.2f}", (P2[i], rev[i]), xytext=(P2[i] + 8, rev[i] * 0.98), fontsize=14, color=INK)
    ax[1].set_ylim(0, rev.max() * 1.15); ax[1].set_title("Step 2: expected revenue = price × seats", loc="left"); ax[1].set_xlabel("Our price ($)"); ax[1].set_ylabel("Expected revenue today ($)")
    fig.tight_layout(); save(fig, "v8_singleday.png"); print("sd", P2[i], lam[i], rev[i])
    # 5) Bellman equation
    eq(r"$V_t(x) \;=\; \max_{p}\; \sum_{d}\; P(d \mid p)\;\cdot\;\left[\; p \cdot d \;+\; V_{t+1}(x - d)\;\right]$", "v8_bellman.png", size=34, w=13, h=1.4)
    # 6) share of the oracle per match: v6 vs v7 in the test bed (same buyers, same logged rival prices)
    t = pd.read_csv(os.path.join(PRES, "share_of_oracle.csv")); t["v6p"] = 100 * t.v6 / t.o1_floor1; t["v7p"] = 100 * t["duopoly.py"] / t.o1_floor1
    t["ndp"] = 100 * t["nodp73.py"] / t.o1_floor1; t = t.sort_values("v7p")
    fig, ax = plt.subplots(figsize=(16, 5.2)); ax.grid(axis="x", visible=False); x = np.arange(len(t)); w = 0.38
    for xi, a6, a7 in zip(x, t.v6p, t.v7p): ax.plot([xi, xi], [a6, a7], color="#C9CED4", lw=3, zorder=1)
    ax.scatter(x, t.v6p, s=110, color="#9AA2AB", zorder=2, edgecolor="white", linewidth=1.2)
    ax.scatter(x, t.v7p, s=110, color=US, zorder=3, edgecolor="white", linewidth=1.2)
    ax.set_xticks(x); ax.set_xticklabels(t.m, rotation=45, ha="right", fontsize=12); ax.set_ylim(30, 105); ax.set_ylabel("Revenue ÷ oracle revenue (%)")
    v6t, v7t = 100 * t.v6.sum() / t.o1_floor1.sum(), 100 * t["duopoly.py"].sum() / t.o1_floor1.sum()
    fig.text(0.66, 0.955, f"● v6: {v6t:.1f}%", color="#8A939D", fontsize=15, fontweight="bold"); fig.text(0.80, 0.955, f"● v7: {v7t:.1f}%", color=US, fontsize=15, fontweight="bold")
    j = list(t.m).index("3FJLpg"); ax.annotate("copier: +37 points", (j, (t.v6p.iloc[j] + t.v7p.iloc[j]) / 2), xytext=(j + 1.3, 50), fontsize=13, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    ax.set_title("Test bed, 21 matches: share of the oracle’s revenue", loc="left")
    fig.tight_layout(); save(fig, "v8_oracle.png"); print("v6", v6t, "v7", v7t)
    # 7) with vs without DP per match (same chart type)
    t2 = t.assign(g=t.v7p - t.ndp).sort_values("v7p")
    fig, ax = plt.subplots(figsize=(16, 5.2)); ax.grid(axis="x", visible=False)
    gain = (t2.v7p - t2.ndp).clip(lower=0)
    ax.bar(x, t2.ndp, 0.62, color="#C9CED4"); ax.bar(x, gain, 0.62, bottom=t2.ndp, color=US)
    for xi, g_, v_ in zip(x, t2.g, t2.v7p):
        if g_ > 1: ax.text(xi, v_ + 1.2, f"+{g_:.0f}", ha="center", fontsize=12, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(t2.m, rotation=45, ha="right", fontsize=12); ax.set_ylim(0, 105); ax.set_ylabel("Revenue ÷ oracle revenue (%)")
    nd, wd = 100 * t2["nodp73.py"].sum() / t2.o1_floor1.sum(), v7t
    fig.text(0.50, 0.955, f"▮ without DP: {nd:.1f}%", color="#8A939D", fontsize=15, fontweight="bold"); fig.text(0.70, 0.955, f"▮ added by DP → with DP: {wd:.1f}%", color=US, fontsize=15, fontweight="bold")
    ax.set_title("Test bed, 21 matches: v7 without and with DP", loc="left")
    fig.tight_layout(); save(fig, "v8_ww.png"); print("ww", nd, wd, 100 * (t2["duopoly.py"].sum() / t2["nodp73.py"].sum() - 1))
    # 8) offline DP: seats left and revenue so far (swD6LR), and why
    import testbed as tbm
    tbm.set_data("v7"); Dd = tbm.load(); fits = json.load(open(tbm.FITS)); key = "v7/DeftDalmatian_2.csv/swD6LR"
    th = np.array(fits[key]["theta"]); g = np.arange(18.0, 100.01, 1.0)
    R = Dd[Dd.key == key].rival_eff.values.reshape(-1, 100)
    typ = pd.Series(np.nanmedian(np.where(R < 200, R, np.nan), axis=0)).ffill().bfill().values
    _, Pdp = O.dp_solve(th, typ, g, False); path = {}
    for name in ["with", "without"]:
        sl, left, rv, cum = 80.0, [], 0.0, []
        for t_ in range(1, 101):
            si = int(round(sl))
            if si > 0:
                p = Pdp[t_][si] if name == "with" else g[int(np.argmax(g * tbm.rate(th, g, typ[t_ - 1], (t_ - 1) / 99)))]
                q = min(sl, float(tbm.rate(th, p, typ[t_ - 1], (t_ - 1) / 99))); sl -= q; rv += p * q
            left.append(sl); cum.append(rv)
        path[name] = (np.array(left), np.array(cum))
    xx = pd.read_csv(os.path.join(PRES, "scarcity.csv")); oo = pd.read_csv(os.path.join(PRES, "dp_offline.csv")).groupby("match")[["dp", "sd"]].sum()
    oo["gain"] = 100 * (oo.dp / oo.sd - 1); xx = xx.merge(oo.gain.reset_index(), on="match")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    dd = np.arange(1, 101)
    ax[0].plot(dd, path["without"][0], color=ALT, lw=2.8); ax[0].plot(dd, path["with"][0], color=US, lw=2.8)
    so = int(np.argmax(path["without"][0] < 0.5)) + 1
    ax[0].text(so + 3, 9, f"without DP:\nsold out on day {so}", fontsize=13, color=ALT); ax[0].text(45, 52, "with DP", fontsize=14, color=US, fontweight="bold")
    ax[0].set_title("Seats left (expected)", loc="left"); ax[0].set_xlabel("Day"); ax[0].set_ylabel("Seats left"); ax[0].set_ylim(0, 85); ax[0].set_xlim(1, 100)
    ax[1].plot(dd, path["without"][1] / 1000, color=ALT, lw=2.8); ax[1].plot(dd, path["with"][1] / 1000, color=US, lw=2.8)
    ax[1].text(98, path["with"][1][-1] / 1000 + 0.15, f"${path['with'][1][-1]:,.0f}", ha="right", fontsize=13, color=US, fontweight="bold")
    ax[1].text(98, path["without"][1][-1] / 1000 - 0.45, f"${path['without'][1][-1]:,.0f}", ha="right", fontsize=13, color=ALT, fontweight="bold")
    ax[1].set_title("Revenue so far (expected)", loc="left"); ax[1].set_xlabel("Day"); ax[1].set_ylabel("$ thousand"); ax[1].set_xlim(1, 100)
    ax[1].set_ylim(0, path["with"][1][-1] / 1000 * 1.15)
    a = ax[2]; a.set_xscale("log"); a.axvspan(1, 5, color=LIGHT, zorder=0)
    a.scatter(xx.ratio, xx.gain, s=80, color=[US if g_ > 0.5 else GREY for g_ in xx.gain], zorder=3, edgecolor="white", linewidth=1)
    a.text(0.055, 24, "fewer buyers than seats:\nDP = best price for today", fontsize=12.5, color=SOFT)
    a.text(1.1, 3.5, "more buyers\nthan seats", fontsize=12.5, color=INK)
    a.set_xlim(0.04, 4.5); a.set_ylim(-1.5, 30); a.set_xticks([0.1, 0.3, 1, 3]); a.set_xticklabels(["0.1", "0.3", "1", "3"])
    a.set_xlabel("Seats the best price for today would sell ÷ 80"); a.set_ylabel("Revenue with DP vs without (%)"); a.set_title("All 21 matches", loc="left")
    fig.tight_layout(); save(fig, "v8_dp.png"); print("swD6LR", path["with"][1][-1], path["without"][1][-1], so)
    # 9) failures, same palette
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    dfc = pd.read_csv(os.path.join(ROOT, "data", "v7.1", "DeftDalmatian_4.csv")); gq = dfc[dfc.competition_id == "3FJLpg"]
    bq = gq.groupby(pd.cut(gq.price, [0, 18.5, 26], labels=["$18", "$25"]), observed=True).agg(sold=("demand", "mean"), n=("demand", "size"))
    a = ax[0]; a.grid(axis="x", visible=False); a.bar([0, 1], bq.sold.values, color=[US, ALT], width=0.5)
    for i_, (v_, n_) in enumerate(zip(bq.sold.values, bq.n.values)): a.text(i_, v_ + 0.02, f"{v_:.2f} seats a day\n({100 * n_ / len(gq):.0f}% of days)", ha="center", fontsize=13, color=INK)
    a.set_xticks([0, 1]); a.set_xticklabels(["our price $18", "our price $25"]); a.set_ylim(0, 0.85); a.set_ylabel("Seats sold per day")
    a.set_title("Run 2, 3FJLpg: a copier, buyers pay about $17", loc="left")
    dfa = pd.read_csv(os.path.join(ROOT, "data", "v7", "DeftDalmatian_2.csv")); ga = dfa[dfa.competition_id == "3anhei"]
    q = ga.groupby("selling_season").agg(us=("price", lambda p_: p_[p_ < 120].median()), rv=("price_competitor", lambda p_: p_[p_ < 200].median()))
    a = ax[1]; a.plot(q.index, q.rv, color=GREY, lw=1.6, ls="--"); a.plot(q.index, q.us, color=US, lw=2.8)
    a.text(101, 18, "us ($18 floor)", color=US, fontsize=13, va="center", fontweight="bold"); a.text(101, q.rv.iloc[-5:].mean(), "rival", color=SOFT, fontsize=13, va="center")
    a.set_ylim(0, 35); a.set_xlim(1, 100); a.set_xlabel("Season"); a.set_ylabel("Median price ($)")
    a.set_title("Run 1, 3anhei: the rival prices $10–$15, below our floor", loc="left")
    fig.tight_layout(); save(fig, "v8_failures.png")


if __name__ == "__main__" and "deck18" in sys.argv:
    deck18_figures()


def live_run3():
    """Run 3 (data/v7.3, played by v7 = duopoly v7.3): share of the oracle, DeftDalmatian, own-account matches left out."""
    US, GREY = "#00908A", "#9AA2AB"
    OWN3 = {"32QMQ4", "3KJYU8"}
    o3 = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.3.csv")); o3["m"] = o3.key.str.split("/").str[-1]
    o3 = o3[o3.key.str.contains("DeftDalmatian") & ~o3.m.isin(OWN3)]
    o6 = _no_own(pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7_DeftDalmatian_2.csv")),
                            pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.1_DeftDalmatian_4.csv"))]))
    m3 = o3.groupby("m")[["actual", "o1_floor1"]].sum(); m3["p"] = 100 * m3.actual / m3.o1_floor1; m3 = m3.sort_values("p")
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1, 1.15]})
    a = ax[0]; a.grid(axis="x", visible=False); x = np.arange(len(m3))
    a.bar(x, m3.p, 0.62, color=[("#C8703E" if k in ("3DW6rt", "EJ6jeo", "494U5Y") else US) for k in m3.index])
    for xi, v in zip(x, m3.p): a.text(xi, max(v, 0) + 1.5, f"{v:.0f}", ha="center", fontsize=12, color=INK)
    a.set_xticks(x); a.set_xticklabels(m3.index, rotation=45, ha="right", fontsize=12); a.set_ylim(0, 112); a.set_ylabel("Revenue ÷ oracle revenue (%)")
    a.set_title("Run 3, v7 live: 10 matches", loc="left")
    a.text(0.0, 104, "orange: rival below our $18 floor", fontsize=12.5, color="#B45F2E")
    def curve(o):
        e = o.groupby("season").apply(lambda g: g.actual.sum() / g.o1_floor1.sum()); return 100 * e.rolling(5, min_periods=1).mean()
    c6, c3 = curve(o6), curve(o3)
    b = ax[1]; b.plot(c6.index, c6.values, color=GREY, lw=2.6); b.plot(c3.index, c3.values, color=US, lw=3)
    e6 = 100 * o6[o6.season == 1].actual.sum() / o6[o6.season == 1].o1_floor1.sum(); e3 = 100 * o3[o3.season == 1].actual.sum() / o3[o3.season == 1].o1_floor1.sum()
    b.plot([1], [e6], "o", color=GREY, ms=8); b.plot([1], [e3], "o", color=US, ms=8)
    b.text(3, e6 - 4, f"season 1: {e6:.0f}%", color="#7D8794", fontsize=13); b.text(3, e3 + 2, f"season 1: {e3:.0f}%", color=US, fontsize=13, fontweight="bold")
    b.text(60, 70, "— run 3 (v7)", color=US, fontsize=14, fontweight="bold"); b.text(60, 66, "— runs 1–2 (v6)", color="#7D8794", fontsize=14)
    b.set_ylim(60, 102); b.set_xlim(1, 100); b.set_xlabel("Season"); b.set_ylabel("% of oracle, 5-season average")
    b.set_title("Each season, live", loc="left")
    fig.tight_layout(); save(fig, "v8_live.png")
    t3 = 100 * o3.actual.sum() / o3.o1_floor1.sum(); t6 = 100 * o6.actual.sum() / o6.o1_floor1.sum()
    print("run3", t3, "v6 runs", t6, "s1", e3, e6, "late3", 100 * o3[o3.season > 1].actual.sum() / o3[o3.season > 1].o1_floor1.sum())


if __name__ == "__main__" and "live3" in sys.argv:
    live_run3()


def live_run34():
    """Runs 3 and 4 live, DeftDalmatian, own-account matches left out.
    Run 3 = data/v7.3 (v7), run 4 = data/v7.4 (v7 + lower floor against a cheap rival that keeps selling)."""
    US, R4, GREY, ORG = "#00908A", "#3F6FB5", "#9AA2AB", "#C8703E"
    def load(v, own):
        o = pd.read_csv(os.path.join(ROOT, "analytics", f"oracle_{v}.csv")); o["m"] = o.key.str.split("/").str[-1]
        return o[o.key.str.contains("DeftDalmatian") & ~o.m.isin(own)]
    o3 = load("v7.3", {"32QMQ4", "3KJYU8"}); o4 = load("v7.4", {"3uyjPe", "86BbMV"})
    o6 = _no_own(pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7_DeftDalmatian_2.csv")),
                            pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.1_DeftDalmatian_4.csv"))]))
    CHEAP = {"3DW6rt", "EJ6jeo", "494U5Y", "3p9F8x", "i6mPKf"}
    def per(o):
        m = o.groupby("m")[["actual", "o1_floor1"]].sum(); m["p"] = 100 * m.actual / m.o1_floor1; return m.sort_values("p")
    m3, m4 = per(o3), per(o4)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1.3, 1]})
    a = ax[0]; a.grid(axis="x", visible=False)
    x3 = np.arange(len(m3)); x4 = np.arange(len(m4)) + len(m3) + 1.2
    for xs, m, base in ((x3, m3, US), (x4, m4, R4)):
        a.bar(xs, m.p, 0.62, color=[(ORG if k in CHEAP else base) for k in m.index])
        for xi, v in zip(xs, m.p): a.text(xi, max(v, 0) + 1.5, f"{v:.0f}", ha="center", fontsize=11.5, color=INK)
    a.set_xticks(np.r_[x3, x4]); a.set_xticklabels(list(m3.index) + list(m4.index), rotation=45, ha="right", fontsize=11.5)
    a.axvline(len(m3) + 0.1, color="#D5D9DE", lw=1.2)
    a.set_ylim(0, 118); a.set_ylabel("Revenue ÷ oracle revenue (%)")
    a.text(-0.4, 110, "Run 3 · v7", color=US, fontsize=14, fontweight="bold")
    a.text(x4[0] - 0.4, 110, "Run 4 · v7 + lower floor", color=R4, fontsize=14, fontweight="bold")
    a.set_title("Per match, live   (orange: rival below our $18 floor)", loc="left", fontsize=15)
    def curve(o):
        e = o.groupby("season").apply(lambda g: g.actual.sum() / g.o1_floor1.sum()); return 100 * e.rolling(5, min_periods=1).mean()
    b = ax[1]
    for o, c, lw, lab in ((o6, GREY, 2.4, "runs 1–2 · v6"), (o3, US, 2.8, "run 3 · v7"), (o4, R4, 2.8, "run 4 · v7 + lower floor")):
        cc = curve(o); b.plot(cc.index, cc.values, color=c, lw=lw, label=lab)
    b.legend(loc="lower right", frameon=False, fontsize=13)
    b.set_ylim(60, 102); b.set_xlim(1, 100); b.set_xlabel("Season"); b.set_ylabel("% of oracle, 5-season average")
    b.set_title("Each season, live", loc="left")
    fig.tight_layout(); save(fig, "v9_live34.png")
    def tot(o, sel=None):
        if sel is not None: o = o[o.m.isin(sel)]
        return 100 * o.actual.sum() / o.o1_floor1.sum()
    o6 = o6.assign(m=o6.key.str.split("/").str[-1])
    for n, o in (("v6", o6), ("run3", o3), ("run4", o4)):
        s1 = o[o.season == 1]
        print(n, "all %.1f" % tot(o), "s1 %.1f" % (100 * s1.actual.sum() / s1.o1_floor1.sum()),
              "cheap %.1f" % tot(o, CHEAP), "other %.1f" % tot(o[~o.m.isin(CHEAP)]), "late %.1f" % tot(o[o.season > 1]))


if __name__ == "__main__" and "live34" in sys.argv:
    live_run34()


def live_v10():
    """Dec 7: live run 3 (v7) and run 4 (v7 + lower floor), DeftDalmatian, own-account matches left out. Explicit legends."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    US, R4, GREY, ORG = "#00908A", "#3F6FB5", "#9AA2AB", "#C8703E"
    plt.rcParams.update({"grid.color": "#ECEEF0", "axes.edgecolor": "#C9CED4", "axes.titlesize": 17})
    def load(v, own):
        o = pd.read_csv(os.path.join(ROOT, "analytics", f"oracle_{v}.csv")); o["m"] = o.key.str.split("/").str[-1]
        return o[o.key.str.contains("DeftDalmatian") & ~o.m.isin(own)]
    o3 = load("v7.3", {"32QMQ4", "3KJYU8"}); o4 = load("v7.4", {"3uyjPe", "86BbMV"})
    o6 = _no_own(pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7_DeftDalmatian_2.csv")),
                            pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.1_DeftDalmatian_4.csv"))]))
    CHEAP = {"3DW6rt", "EJ6jeo", "494U5Y", "3p9F8x", "i6mPKf"}
    def per(o):
        m = o.groupby("m")[["actual", "o1_floor1"]].sum(); m["p"] = 100 * m.actual / m.o1_floor1; return m.sort_values("p")
    def bars(a, m, base, title):
        a.grid(axis="x", visible=False); x = np.arange(len(m))
        a.bar(x, m.p, 0.62, color=[(ORG if k in CHEAP else base) for k in m.index])
        for xi, v in zip(x, m.p): a.text(xi, max(v, 0) + 1.5, f"{v:.0f}%", ha="center", fontsize=12, color=INK)
        a.set_xticks(x); a.set_xticklabels(m.index, rotation=40, ha="right", fontsize=12.5); a.set_ylim(0, 128); a.set_yticks(range(0, 101, 20))
        a.set_ylabel("Our revenue ÷ oracle’s (%)"); a.set_title(title, loc="left")
        a.legend(handles=[Patch(color=base, label="rival at or above our $18 floor"), Patch(color=ORG, label="rival below our $18 floor")],
                 loc="upper left", ncol=2, fontsize=12.5, frameon=False, handlelength=1.2, columnspacing=1.2)
    def curve(o):
        e = o.groupby("season").apply(lambda g: g.actual.sum() / g.o1_floor1.sum()); return 100 * e.rolling(5, min_periods=1).mean()
    # run 3
    m3 = per(o3)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.1), gridspec_kw={"width_ratios": [1.15, 1]})
    bars(ax[0], m3, US, "Run 3, each match (100 seasons)")
    b = ax[1]; c6, c3 = curve(o6), curve(o3)
    b.plot(c6.index, c6.values, color=GREY, lw=2.6, label="runs 1–2 · v6 (other rivals)"); b.plot(c3.index, c3.values, color=US, lw=3, label="run 3 · v7")
    for o, c, ty in ((o6, "#7D8794", 66), (o3, US, 77)):
        s1 = o[o.season == 1]; e = 100 * s1.actual.sum() / s1.o1_floor1.sum(); b.plot([1], [e], "o", color=c, ms=8)
        b.annotate(f"season 1: {e:.0f}%", (1.5, e), xytext=(14, ty), color=c, fontsize=13, fontweight="bold", arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
    b.legend(loc="lower right", fontsize=13); b.set_ylim(60, 102); b.set_xlim(1, 100); b.set_xlabel("Season")
    b.set_ylabel("Our revenue ÷ oracle’s (%)"); b.set_title("Each season, all matches together (5-season average)", loc="left", fontsize=16)
    fig.tight_layout(); save(fig, "v10_live3.png")
    # run 4
    m4 = per(o4)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.1), gridspec_kw={"width_ratios": [1, 1]})
    bars(ax[0], m4, R4, "Run 4, each match (100 seasons)")
    def tot(o): return 100 * o.actual.sum() / o.o1_floor1.sum()
    g = {"rival below\nour $18 floor\n(3 vs 2 matches)": (tot(o3[o3.m.isin(CHEAP)]), tot(o4[o4.m.isin(CHEAP)]), 3, 2),
         "all other\nmatches\n(7 vs 5)": (tot(o3[~o3.m.isin(CHEAP)]), tot(o4[~o4.m.isin(CHEAP)]), 7, 5),
         "all\nmatches\n(10 vs 7)": (tot(o3), tot(o4), 10, 7)}
    b = ax[1]; b.grid(axis="x", visible=False); x = np.arange(len(g)); w = 0.36
    for i, (k, (v3, v4, n3, n4)) in enumerate(g.items()):
        b.bar(i - w / 2 - 0.01, v3, w, color=US); b.bar(i + w / 2 + 0.01, v4, w, color=R4)
        b.text(i - w / 2, v3 + 1.5, f"{v3:.1f}%", ha="center", fontsize=12, color=INK)
        b.text(i + w / 2, v4 + 1.5, f"{v4:.1f}%", ha="center", fontsize=12, color=INK)
    b.set_xticks(x); b.set_xticklabels(list(g), fontsize=13); b.set_ylim(0, 128); b.set_yticks(range(0, 101, 20)); b.set_ylabel("Our revenue ÷ oracle’s (%)")
    b.legend(handles=[Patch(color=US, label="run 3 · v7 ($18 floor)"), Patch(color=R4, label="run 4 · v7 + lower floor")], loc="upper left", fontsize=12.5,
             ncol=2, frameon=False, handlelength=1.2)
    b.set_title("Run 3 vs run 4, by type of rival", loc="left")
    fig.tight_layout(); save(fig, "v10_live4.png")
    print({k: v for k, v in g.items()})


if __name__ == "__main__" and "live10" in sys.argv:
    live_v10()


def deck19_figures():
    """Dec 7 (2): slide 3 left plot shows the rival's 5-day average and the $58 line; slide 4 left plot explains the average."""
    from scipy.stats import poisson
    US, ALT, BL, GREY, LIGHT = "#00908A", "#C8703E", "#3F6FB5", "#A7B0BA", "#EEF3F3"
    plt.rcParams.update({"grid.color": "#ECEEF0", "axes.edgecolor": "#C9CED4", "axes.titlesize": 17})
    d = pd.read_csv(os.path.join(PRES, "s1_UbkncK.csv")); s = d[d.season == 1]; f0 = int(s[s.fitted].day.min())
    z = s[s.day < f0].copy(); r = z.rival.where(z.rival < 200)
    z["avg5"] = r.shift(1).rolling(5, min_periods=1).mean()
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.0))
    a = ax[0]
    on = (z.avg5 >= 58).values; days = z.day.values
    for i, dday in enumerate(days):
        if on[i]: a.axvspan(dday - 0.5, dday + 0.5, color="#FBEBDD", zorder=0, lw=0)
    a.axhline(58, color=ALT, ls=":", lw=1.4); a.text(49.6, 58, "$58", color=ALT, fontsize=12.5, va="center")
    a.axhline(46, color=SOFT, ls=":", lw=1.0); a.text(49.6, 46, "$46", color=SOFT, fontsize=12.5, va="center")
    a.plot(z.day, r, color=GREY, lw=1.3, ls="--", label="rival’s price")
    a.plot(z.day, z.avg5, color=ALT, lw=2.2, label="rival’s 5-day average")
    a.plot(z.day, z.logged, color=US, lw=2.8, label="our price")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=12, frameon=False, handlelength=1.6, columnspacing=1.0)
    a.set_ylim(0, 108); a.set_xlim(1, 49); a.set_xlabel("Day  (shaded: 5-day average ≥ $58 → Rule 1)"); a.set_ylabel("Price ($)")
    a.set_title("Prices, days 1–49", loc="left")
    dd = s.day.values; tau = (dd - 1) / 99.0; plan = 80 * (0.85 * tau + 0.15 * tau ** 2); sold = 80 - s.left.values
    b = ax[1]; b.axvspan(1, f0 - 0.5, color=LIGHT, zorder=0); b.text(25, 74, "days 1–49", ha="center", fontsize=13, color=SOFT)
    b.plot(dd, plan, color=BL, lw=2.6, ls="--"); b.plot(dd, sold, color=US, lw=2.8)
    b.text(70, plan[69] + 3, "plan (target curve)", color=BL, fontsize=14, ha="right"); b.text(99, sold[-1] - 16, "seats sold", color=US, fontsize=14, ha="right", fontweight="bold")
    b.annotate(f"day 49: {int(sold[f0 - 2])} sold,\nplan {plan[f0 - 2]:.0f}", (f0 - 1, sold[f0 - 2]), xytext=(55, 8), fontsize=13, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    b.set_xlim(1, 100); b.set_ylim(0, 82); b.set_xlabel("Day"); b.set_ylabel("Seats sold so far"); b.set_title("Seats sold vs the plan, whole season 1", loc="left")
    fig.tight_layout(); save(fig, "v11_before50.png")
    above = z[(z.logged > 46.01)]
    print("days above $46:", len(above), "max avg5 then", above.avg5.max().round(1), "| rule-1 days:", on.sum(), "max price then", z.logged[on].max())
    # slide 4
    n, m, b_, k = np.exp(TH[0]), np.exp(TH[1]), np.exp(TH[2]), TH[3]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1, 1.25]})
    a = ax[0]; a.grid(axis="x", visible=False)
    cats = ["0", "1", "2", "3+"]; x = np.arange(4); w = 0.38
    for j, (lam_, col, lab) in enumerate(((n, "#9FD3CF", "day 1"), (n * np.exp(k), US, "day 100"))):
        pm = [poisson.pmf(0, lam_), poisson.pmf(1, lam_), poisson.pmf(2, lam_), 1 - poisson.cdf(2, lam_)]
        a.bar(x + (j - 0.5) * (w + 0.02), 100 * np.array(pm), w, color=col, label=f"{lab}: average {lam_:.1f} buyers")
        for xi, v in zip(x + (j - 0.5) * (w + 0.02), pm): a.text(xi, 100 * v + 1.2, f"{100 * v:.0f}%", ha="center", fontsize=12, color=INK)
    a.set_xticks(x); a.set_xticklabels(cats); a.set_xlabel("Buyers who come that day (whole number)"); a.set_ylabel("Share of days (%)")
    a.set_ylim(0, 52); a.legend(loc="upper right", fontsize=12.5, frameon=False)
    a.set_title("Buyers per day: random, around an average", loc="left")
    P = np.arange(10, 100.5, 0.5); wu = np.exp(b_ * (m - P)); wr = np.exp(b_ * (m - 51.0)); tot = 1 + wu + wr
    a = ax[1]; a.plot(P, 100 * wu / tot, color=US, lw=3); a.plot(P, 100 * wr / tot, color=ALT, lw=3); a.text(22, 92, "buy from us", color=US, fontsize=14, fontweight="bold"); a.text(70, 92, "buy from the rival", color=ALT, fontsize=14, fontweight="bold")
    a.axvline(51, color=SOFT, ls=":", lw=1.2); a.text(52, 50, "rival’s price $51", fontsize=13, color=SOFT)
    a.set_xlim(10, 100); a.set_ylim(0, 102); a.set_xlabel("Our price ($)"); a.set_ylabel("Share of buyers (%)"); a.set_title("What a buyer chooses, by our price", loc="left")
    fig.tight_layout(); save(fig, "v11_demand.png"); print("n", n, "day100", n * np.exp(k))


if __name__ == "__main__" and "deck19" in sys.argv:
    deck19_figures()


def live4_v11():
    """Dec 7 (2): run 4 per match + counterfactual replay (same buyers, rival's real prices): $18 floor vs lower floor."""
    from matplotlib.patches import Patch
    US, R4, GREY, ORG = "#00908A", "#3F6FB5", "#B5BCC4", "#C8703E"
    plt.rcParams.update({"grid.color": "#ECEEF0", "axes.edgecolor": "#C9CED4", "axes.titlesize": 17})
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.4.csv")); o["m"] = o.key.str.split("/").str[-1]
    o = o[o.key.str.contains("DeftDalmatian") & ~o.m.isin({"3uyjPe", "86BbMV"})]
    CHEAP = {"3p9F8x", "i6mPKf"}
    m = o.groupby("m")[["actual", "o1_floor1"]].sum(); m["p"] = 100 * m.actual / m.o1_floor1; m = m.sort_values("p")
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.1), gridspec_kw={"width_ratios": [1.15, 1]})
    a = ax[0]; a.grid(axis="x", visible=False); x = np.arange(len(m))
    a.bar(x, m.p, 0.62, color=[(ORG if k in CHEAP else R4) for k in m.index])
    for xi, v in zip(x, m.p): a.text(xi, v + 1.5, f"{v:.0f}%", ha="center", fontsize=12, color=INK)
    a.set_xticks(x); a.set_xticklabels(m.index, rotation=40, ha="right", fontsize=12.5); a.set_ylim(0, 128); a.set_yticks(range(0, 101, 20))
    a.set_ylabel("Our revenue ÷ oracle’s (%)"); a.set_title("Run 4 live, each match (100 seasons)", loc="left")
    a.legend(handles=[Patch(color=R4, label="rival at or above our $18 floor"), Patch(color=ORG, label="rival below our $18 floor")], loc="upper left", ncol=2, fontsize=12.5, frameon=False, handlelength=1.2)
    t = pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v7.4", "tb_v74_dd.csv")); t["m"] = t.key.str.split("/").str[-1]
    t = t.set_index("m").loc[["i6mPKf", "3p9F8x"]]
    b = ax[1]; b.grid(axis="x", visible=False); xx = np.arange(2); w = 0.36
    for i, (k, r) in enumerate(t.iterrows()):
        h, l = r["duopoly.py"] / 1000, r["v74.py"] / 1000
        b.bar(i - w / 2 - 0.01, h, w, color=GREY); b.bar(i + w / 2 + 0.01, l, w, color=R4)
        b.text(i - w / 2, h + 1.5, f"${h:.0f}k", ha="center", fontsize=13, color=INK); b.text(i + w / 2, l + 1.5, f"${l:.0f}k", ha="center", fontsize=13, color=INK, fontweight="bold")
        b.text(i, max(h, l) + 9, f"{100 * (l / h - 1):+.0f}%", ha="center", fontsize=14, color=R4, fontweight="bold")
    b.set_xticks(xx); b.set_xticklabels(["i6mPKf", "3p9F8x"]); b.set_ylim(0, 112); b.set_ylabel("Revenue, 100 seasons ($ thousand)")
    b.legend(handles=[Patch(color=GREY, label="held at $18 (v7)"), Patch(color=R4, label="lower floor (as played)")], loc="upper right", fontsize=12.5, frameon=False, handlelength=1.2)
    b.set_title("Same buyers, same rival prices: replayed", loc="left")
    fig.tight_layout(); save(fig, "v11_live4.png")


if __name__ == "__main__" and "live11" in sys.argv:
    live4_v11()
